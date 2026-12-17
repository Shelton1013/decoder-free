#!/usr/bin/env python3
"""P0-2 / Stage 2: Standalone Mel-Space One-Step MeanFlow TTS Ablation.

Directly tests the highest-risk technical hypothesis of Track A:
  Can One-Step MeanFlow generate crisp, temporally coherent 640-dim (8x80) Mel?

Compare cleanly via CLI flags:
  - `--head-type mlp`        (4-layer flat 640-dim MLP MeanFlow)
  - `--head-type temporal`   (4-layer 8x80 Temporal MeanFlow)
  - `--no-lookback` vs default 2-frame lookback anchor
  - Sampling diagnostic: 1-step vs 2-step vs 8-step on the same checkpoint.

Usage:
  python3 scripts/train_p0_meanflow_tts.py --synthetic --head-type temporal --steps 30
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from jepa_duplex.config import ModelConfig
from jepa_duplex.model import JEPADuplexModel


def make_synthetic_tts_batch(
    bsz: int,
    seq_ticks: int,
    cfg: ModelConfig,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Synthetic aligned TTS batch (replace with LibriTTS-R forced-aligned manifest)."""
    # Silence user channel in single-duplex TTS pretraining
    user_mel = torch.zeros(bsz, seq_ticks, cfg.audio.patch_frames, cfg.audio.n_mels, device=device)
    target_sys_mel = torch.randn(bsz, seq_ticks, cfg.audio.patch_frames, cfg.audio.n_mels, device=device) * 0.5
    sys_prev_mel = torch.zeros_like(target_sys_mel)
    sys_prev_mel[:, 1:] = target_sys_mel[:, :-1]

    target_text = torch.randint(2, cfg.vocab_size, (bsz, seq_ticks), device=device)
    # Simulate sparse text (<text_pad> on sustained vowel ticks while activity == 1!)
    pad_mask = torch.rand(bsz, seq_ticks, device=device) < 0.55
    target_text = torch.where(pad_mask, torch.full_like(target_text, cfg.text_pad_id), target_text)
    text_prev = torch.full_like(target_text, cfg.eop_token_id)
    text_prev[:, 1:] = target_text[:, :-1]

    # Mark last 2 ticks silent so Speech Activity Head learns both active (incl. <text_pad>) & silence
    target_activity = torch.ones(bsz, seq_ticks, device=device)
    target_activity[:, -2:] = 0.0
    valid_mask = torch.ones(bsz, seq_ticks, device=device)

    return {
        "user_mel": user_mel,
        "sys_prev_mel": sys_prev_mel,
        "text_prev_ids": text_prev,
        "target_text_ids": target_text,
        "target_sys_mel": target_sys_mel,
        "target_activity": target_activity,
        "valid_mask": valid_mask,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-2: Mel-Space One-Step MeanFlow TTS Ablation")
    parser.add_argument("--synthetic", action="store_true", help="Run smoke test with synthetic aligned batches")
    parser.add_argument("--head-type", choices=["mlp", "temporal"], default="temporal")
    parser.add_argument("--no-lookback", action="store_true", help="Disable 2-frame lookback anchor")
    parser.add_argument("--tiny", dest="tiny", action="store_true", default=True, help="Use compact 6L debug backbone")
    parser.add_argument("--full-scale", dest="tiny", action="store_false", help="Use full 32L 4B backbone config")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-ticks", type=int, default=16, help="16 ticks = 1.28 s")
    parser.add_argument("--history-noise", type=float, default=0.05, help="Diffusion Forcing noise on sys_prev_mel")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--vocoder-ckpt", type=str, default=None, help="Optional Stage-0 frozen vocoder checkpoint")
    parser.add_argument("--out-dir", type=str, default="runs/p0_meanflow_tts")
    args = parser.parse_args()

    if not args.synthetic:
        raise NotImplementedError("Plug your LibriTTS-R forced-aligned Dataset into DataLoader or pass --synthetic.")

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = ModelConfig.tiny_debug() if args.tiny else ModelConfig()
    cfg.meanflow_head_type = args.head_type
    cfg.meanflow_use_lookback = not args.no_lookback

    model = JEPADuplexModel(cfg, enable_jepa=False).to(device)
    if args.vocoder_ckpt is not None:
        ckpt = torch.load(args.vocoder_ckpt, map_location=device)
        model.vocoder.load_state_dict(ckpt["state_dict"])
    model.configure_trainable_stage(stage=2)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[P0-2] head={args.head_type} lookback={cfg.meanflow_use_lookback} | trainable={n_train/1e6:.2f}M on {device}")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    model.train()
    for step in range(1, args.steps + 1):
        batch = make_synthetic_tts_batch(args.batch_size, args.seq_ticks, cfg, device)
        losses = model.forward_train(
            **batch,
            sys_history_noise_std=args.history_noise,
            use_jepa=False,
        )
        loss = losses["loss_mf"] + cfg.lambda_activity * losses["loss_activity"] + cfg.lambda_spectral * losses["loss_spectral"]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == 1 or step % max(1, args.steps // 5) == 0:
            print(
                f"step={step:5d}/{args.steps} | mf={losses['loss_mf'].item():.4f} "
                f"| act={losses['loss_activity'].item():.4f} | spec={losses['loss_spectral'].item():.4f}"
            )

    # Diagnostic sampling check: 1-step vs 2-step vs 8-step using identical initial noise
    model.eval()
    with torch.no_grad():
        h_k = torch.randn(1, cfg.hidden_dim, device=device)
        z_emb = torch.randn(1, cfg.hidden_dim, device=device)
        noise = torch.randn(1, cfg.audio.patch_frames, cfg.audio.n_mels, device=device)
        m1 = model.meanflow.sample(h_k, z_emb, n_steps=1, noise=noise)
        m2 = model.meanflow.sample(h_k, z_emb, n_steps=2, noise=noise)
        m8 = model.meanflow.sample(h_k, z_emb, n_steps=8, noise=noise)
        print(
            f"[P0-2] Sampling check shapes={tuple(m1.shape)} | "
            f"|m1-m8|_L1={(m1 - m8).abs().mean().item():.4f} | "
            f"|m2-m8|_L1={(m2 - m8).abs().mean().item():.4f}"
        )


if __name__ == "__main__":
    main()
