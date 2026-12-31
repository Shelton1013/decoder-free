#!/usr/bin/env python3
"""P1 & P2 / Stage 3-4: Full-Duplex Three-Stream Joint Fine-Tuning, Echo Mixing & Real-Time Loop Check.

Demonstrates:
  1. Stage 3 joint 6-term training with Mixed-Input (User + Echo(System) + Noise)
     and Clean-User-Only EMA Target for anti-echo Causal JEPA learning.
  2. Automatic JEPA pruning after Stage 3 (`prune_jepa_for_inference()`).
  3. Stage 4 interaction policy fine-tuning (frozen acoustic path).
  4. Real-time 80 ms tick-by-tick full-duplex closed-loop inference benchmark
     with PlaybackController & actual-playback Mel feedback.

Usage:
  python3 scripts/train_full_duplex.py --synthetic --stage3-steps 20 --stage4-steps 10 --infer-ticks 15
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from jepa_duplex.config import ModelConfig
from jepa_duplex.model import JEPADuplexModel


def make_synthetic_duplex_echo_batch(
    bsz: int,
    seq_ticks: int,
    cfg: ModelConfig,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Simulate dual-track full-duplex audio with loudspeaker echo leakage:
       u_mic = u_clean + alpha * Echo(s_play_prev) + noise.
    """
    clean_user_mel = torch.randn(bsz, seq_ticks, cfg.audio.patch_frames, cfg.audio.n_mels, device=device) * 0.5
    target_sys_mel = torch.randn(bsz, seq_ticks, cfg.audio.patch_frames, cfg.audio.n_mels, device=device) * 0.5
    sys_prev_mel = torch.zeros_like(target_sys_mel)
    sys_prev_mel[:, 1:] = target_sys_mel[:, :-1]

    # Echo leakage from actually played system audio + ambient noise
    echo_gain = 0.25
    noise = torch.randn_like(clean_user_mel) * 0.1
    user_mic_mel = clean_user_mel + echo_gain * sys_prev_mel + noise

    target_text = torch.randint(0, cfg.vocab_size, (bsz, seq_ticks), device=device)
    text_prev = torch.full_like(target_text, cfg.eop_token_id)
    text_prev[:, 1:] = target_text[:, :-1]

    target_activity = (torch.rand(bsz, seq_ticks, device=device) > 0.35).float()
    target_turn = torch.randint(0, cfg.turn_num_classes, (bsz, seq_ticks), device=device)
    valid_mask = torch.ones(bsz, seq_ticks, device=device)

    return {
        "user_mel": user_mic_mel,
        "clean_user_mel": clean_user_mel,
        "sys_prev_mel": sys_prev_mel,
        "text_prev_ids": text_prev,
        "target_text_ids": target_text,
        "target_sys_mel": target_sys_mel,
        "target_activity": target_activity,
        "target_turn": target_turn,
        "valid_mask": valid_mask,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3-4 Full-Duplex Training & Streaming Loop Check")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--tiny", dest="tiny", action="store_true", default=True, help="Use compact 6L debug backbone")
    parser.add_argument("--full-scale", dest="tiny", action="store_false", help="Use full 32L 4B backbone config")
    parser.add_argument("--stage3-steps", type=int, default=20)
    parser.add_argument("--stage4-steps", type=int, default=10)
    parser.add_argument("--infer-ticks", type=int, default=15, help="Number of 80 ms ticks for streaming test")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-ticks", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    if not args.synthetic:
        raise NotImplementedError("Plug dual-track duplex + RIR echo DataLoader or pass --synthetic.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig.tiny_debug() if args.tiny else ModelConfig()
    model = JEPADuplexModel(cfg, enable_jepa=True).to(device)

    # ==================== STAGE 3: FULL-DUPLEX JOINT TRAINING ====================
    model.configure_trainable_stage(stage=3)
    trainable3 = [p for p in model.parameters() if p.requires_grad]
    opt3 = torch.optim.AdamW(trainable3, lr=args.lr, weight_decay=0.01)

    model.train()
    for step in range(1, args.stage3_steps + 1):
        batch = make_synthetic_duplex_echo_batch(args.batch_size, args.seq_ticks, cfg, device)
        losses = model.forward_train(**batch, sys_history_noise_std=0.05, use_jepa=True)
        opt3.zero_grad()
        losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(trainable3, 1.0)
        opt3.step()
        model.update_jepa_ema()

        if step == 1 or step == args.stage3_steps:
            print(
                f"[Stage 3] step={step:4d}/{args.stage3_steps} | total={losses['loss_total'].item():.4f} "
                f"| text={losses['loss_text'].item():.3f} | mf={losses['loss_mf'].item():.3f} "
                f"| jepa={losses['loss_jepa'].item():.3f} | act={losses['loss_activity'].item():.3f} "
                f"| turn={losses['loss_turn'].item():.3f}"
            )

    # Prune JEPA permanently after Stage 3
    model.prune_jepa_for_inference()
    print("[Stage 3 -> 4] Pruned JEPA Predictor & EMA Target cleanly.")

    # ==================== STAGE 4: POLICY OPTIMIZATION (FROZEN ACOUSTIC) ====================
    model.configure_trainable_stage(stage=4)
    trainable4 = [p for p in model.parameters() if p.requires_grad]
    opt4 = torch.optim.AdamW(trainable4, lr=args.lr * 0.5)
    loss4 = None
    for step in range(1, args.stage4_steps + 1):
        batch = make_synthetic_duplex_echo_batch(args.batch_size, args.seq_ticks, cfg, device)
        losses = model.forward_train(
            user_mel=batch["user_mel"],
            sys_prev_mel=batch["sys_prev_mel"],
            text_prev_ids=batch["text_prev_ids"],
            target_text_ids=batch["target_text_ids"],
            target_activity=batch["target_activity"],
            target_turn=batch["target_turn"],
            valid_mask=batch["valid_mask"],
            use_jepa=False,
        )
        loss4 = losses["loss_text"] + losses["loss_activity"] + losses["loss_turn"]
        opt4.zero_grad()
        loss4.backward()
        opt4.step()
    last_s4 = f"{loss4.item():.4f}" if loss4 is not None else "n/a"
    print(f"[Stage 4] Completed {args.stage4_steps} policy steps (last loss={last_s4}).")

    # ==================== REAL-TIME 80 MS STREAMING CLOSED-LOOP TEST ====================
    model.eval()
    state = model.init_streaming_state(device=device)
    tick_ms = []
    actions = []
    for k in range(args.infer_ticks):
        mic_pcm = torch.randn(1, cfg.audio.tick_samples, device=device) * 0.1
        t0 = time.perf_counter()
        played_pcm, z_k, action, state = model.infer_tick(mic_pcm, state, meanflow_steps=1)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tick_ms.append(dt_ms)
        actions.append(action)
        assert played_pcm.shape == (cfg.audio.tick_samples,)

    print(
        f"[Streaming] Ran {args.infer_ticks} ticks (80 ms budget each) | "
        f"median={sorted(tick_ms)[len(tick_ms)//2]:.2f} ms | actions={actions[:6]}..."
    )


if __name__ == "__main__":
    main()
