#!/usr/bin/env python3
"""P0-3 / Stage 1: Controlled Ablation of Encoder-free LLM +/- Causal JEPA.

Trains ONLY `Linear_user + L1-L20 Acoustic LoRA + Text Head (+ JEPA Predictor)`
while keeping `L21-L32` strictly frozen. After training, prunes JEPA so both
`--enable-jepa` and `--no-jepa` models have identical 0-overhead inference cost.

Usage:
  # With Causal JEPA (core innovation):
  python3 scripts/train_p0_jepa_asr.py --synthetic --enable-jepa --steps 30

  # Without JEPA (pure Encoder-free Mel-LLM baseline):
  python3 scripts/train_p0_jepa_asr.py --synthetic --no-jepa --steps 30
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


def make_synthetic_asr_batch(
    bsz: int,
    seq_ticks: int,
    cfg: ModelConfig,
    device: torch.device,
    add_noise_echo: bool = True,
) -> dict[str, torch.Tensor]:
    """Synthetic clean/noisy user Mel + aligned streaming ASR tokens."""
    clean_user_mel = torch.randn(bsz, seq_ticks, cfg.audio.patch_frames, cfg.audio.n_mels, device=device) * 0.6
    if add_noise_echo:
        user_mel = clean_user_mel + torch.randn_like(clean_user_mel) * 0.25
    else:
        user_mel = clean_user_mel

    target_text = torch.randint(2, cfg.vocab_size, (bsz, seq_ticks), device=device)
    text_prev = torch.full_like(target_text, cfg.text_pad_id)
    text_prev[:, 1:] = target_text[:, :-1]
    valid_mask = torch.ones(bsz, seq_ticks, device=device)

    return {
        "user_mel": user_mel,
        "clean_user_mel": clean_user_mel,
        "text_prev_ids": text_prev,
        "target_text_ids": target_text,
        "valid_mask": valid_mask,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-3: Encoder-free LLM +/- Causal JEPA Ablation")
    parser.add_argument("--synthetic", action="store_true", help="Run smoke test on synthetic batches")
    parser.add_argument("--enable-jepa", dest="enable_jepa", action="store_true", default=True)
    parser.add_argument("--no-jepa", dest="enable_jepa", action="store_false")
    parser.add_argument("--tiny", dest="tiny", action="store_true", default=True, help="Use compact 6L debug backbone")
    parser.add_argument("--full-scale", dest="tiny", action="store_false", help="Use full 32L 4B backbone config")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-ticks", type=int, default=20, help="20 ticks = 1.6 s")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-dir", type=str, default="runs/p0_jepa_asr")
    args = parser.parse_args()

    if not args.synthetic:
        raise NotImplementedError("Connect LibriSpeech / OpenASR + Spoken QA DataLoader or pass --synthetic.")

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = ModelConfig.tiny_debug() if args.tiny else ModelConfig()
    model = JEPADuplexModel(cfg, enable_jepa=args.enable_jepa).to(device)
    model.configure_trainable_stage(stage=1)

    # Sanity check: deep layers L21-L32 must remain 100% frozen
    assert all(not p.requires_grad for p in model.backbone.deep_layers.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[P0-3] enable_jepa={args.enable_jepa} | trainable={sum(p.numel() for p in trainable)/1e6:.2f}M on {device}")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    model.train()
    for step in range(1, args.steps + 1):
        batch = make_synthetic_asr_batch(args.batch_size, args.seq_ticks, cfg, device)
        losses = model.forward_train(**batch, use_jepa=args.enable_jepa)
        loss = cfg.lambda_text * losses["loss_text"] + cfg.lambda_jepa * losses["loss_jepa"]

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if args.enable_jepa:
            model.update_jepa_ema()

        if step == 1 or step % max(1, args.steps // 5) == 0:
            print(
                f"step={step:5d}/{args.steps} | text_ce={losses['loss_text'].item():.4f} "
                f"| jepa={losses['loss_jepa'].item():.4f} | tgt_std={losses['jepa_target_std'].item():.3f}"
            )

    # Prune JEPA before exporting inference checkpoint -> identical parameter count to baseline
    model.prune_jepa_for_inference()
    assert model.jepa is None
    export_params = sum(p.numel() for p in model.parameters())
    print(f"[P0-3] Post-pruning inference params: {export_params/1e6:.2f}M (JEPA deleted cleanly)")


if __name__ == "__main__":
    main()
