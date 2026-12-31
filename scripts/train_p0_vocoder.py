#!/usr/bin/env python3
"""P0-1 / Stage 0: Pretrain & Freeze Lightweight Causal Streaming Vocoder (2-5M).

Trains CausalVocoder on 24 kHz audio using Reconstruction L1 + MR-STFT +
Multi-Scale GAN Loss, computes & saves global Per-Bin MVN stats (`mvn.npz`),
and runs a streaming-vs-batch equivalence check before saving the frozen checkpoint.

Usage:
  # Quick smoke test on synthetic waveforms (no dataset needed):
  python3 scripts/train_p0_vocoder.py --synthetic --steps 20 --out-dir runs/stage0_debug

  # Real training on LibriTTS-R 24 kHz wav folder:
  python3 scripts/train_p0_vocoder.py --wav-dir /data/LibriTTS_R/train --steps 100000 --out-dir runs/stage0_vocoder
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from jepa_duplex.causal_mel import CausalMelExtractor, CausalMelExtractorNumPy
from jepa_duplex.causal_vocoder import (
    CausalVocoder,
    MultiResolutionSTFTLoss,
    MultiScaleWaveformDiscriminator,
)
from jepa_duplex.config import AudioConfig, VocoderConfig


class WavSegmentDataset(Dataset):
    """Loads fixed-length 24 kHz PCM segments (exact multiple of 80 ms = 1920 samples)."""

    def __init__(self, wav_dir: str | None, seg_ticks: int, audio_cfg: AudioConfig, synthetic: bool):
        self.audio_cfg = audio_cfg
        self.seg_samples = seg_ticks * audio_cfg.tick_samples
        self.synthetic = synthetic
        self.files = [] if (synthetic or wav_dir is None) else sorted(glob.glob(os.path.join(wav_dir, "**/*.wav"), recursive=True))
        if not synthetic and len(self.files) == 0:
            raise FileNotFoundError(f"No .wav files found under {wav_dir}. Pass --synthetic for a smoke test.")

    def __len__(self) -> int:
        return 256 if self.synthetic else len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.synthetic:
            t = np.linspace(0, self.seg_samples / self.audio_cfg.sample_rate, self.seg_samples, endpoint=False)
            f0 = 140.0 + 80.0 * ((idx % 7) / 6.0)
            wav = (0.4 * np.sin(2 * np.pi * f0 * t) + 0.2 * np.sin(2 * np.pi * 2 * f0 * t)).astype(np.float32)
            return torch.from_numpy(wav)

        import soundfile as sf

        wav, sr = sf.read(self.files[idx], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != self.audio_cfg.sample_rate:
            raise ValueError(f"Expected {self.audio_cfg.sample_rate} Hz audio, got {sr} Hz in {self.files[idx]}")
        if len(wav) < self.seg_samples:
            wav = np.pad(wav, (0, self.seg_samples - len(wav)))
        else:
            start = np.random.randint(0, len(wav) - self.seg_samples + 1)
            wav = wav[start : start + self.seg_samples]
        return torch.from_numpy(wav.astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 Causal Vocoder Training (P0-1)")
    parser.add_argument("--wav-dir", type=str, default=None, help="Directory of 24 kHz .wav files (e.g. LibriTTS-R)")
    parser.add_argument("--synthetic", action="store_true", help="Run smoke test on synthetic sine mixtures")
    parser.add_argument("--out-dir", type=str, default="runs/stage0_vocoder")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seg-ticks", type=int, default=10, help="Ticks per crop (10 ticks = 800 ms)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--initial-channels", type=int, default=384, help="384 -> ~4.1M params; 128 for tiny debug")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    audio_cfg = AudioConfig()
    voc_cfg = VocoderConfig(initial_channels=args.initial_channels)
    mel_ext = CausalMelExtractor(audio_cfg).to(device)
    gen = CausalVocoder(voc_cfg).to(device)
    disc = MultiScaleWaveformDiscriminator().to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)

    print(f"[Stage 0] CausalVocoder params: {gen.count_parameters() / 1e6:.2f}M on {device}")

    dataset = WavSegmentDataset(args.wav_dir, args.seg_ticks, audio_cfg, synthetic=args.synthetic)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    # Fit Per-Bin MVN stats on a sample subset and persist for Stage 1-4
    np_ext = CausalMelExtractorNumPy(audio_cfg)
    sample_mels = [np_ext.extract_batch(dataset[i].numpy()) for i in range(min(64, len(dataset)))]
    mvn = CausalMelExtractorNumPy.fit_mvn_from_mels(sample_mels)
    mvn_path = os.path.join(args.out_dir, "mvn.npz")
    mvn.save(mvn_path)
    print(f"[Stage 0] Saved global Per-Bin MVN stats -> {mvn_path}")

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.8, 0.99))

    step = 0
    while step < args.steps:
        for pcm in loader:
            if step >= args.steps:
                break
            pcm = pcm.to(device)  # [B, seg_ticks * 1920]
            with torch.no_grad():
                mel_patches = mel_ext(pcm, normalize=False)  # [B, K, 8, 80]
                mel_seq = mel_patches.reshape(pcm.size(0), -1, audio_cfg.n_mels)  # [B, 8*K, 80]

            # 1. Update Discriminator
            fake_pcm = gen(mel_seq)
            d_reals, d_fakes, _, _ = disc(pcm, fake_pcm.detach())
            loss_d = sum(F.mse_loss(dr, torch.ones_like(dr)) + F.mse_loss(df, torch.zeros_like(df)) for dr, df in zip(d_reals, d_fakes))
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            # 2. Update Generator (Recon L1 + MR-STFT + GAN + Feature Matching)
            _, d_fakes_g, f_reals, f_fakes = disc(pcm, fake_pcm)
            loss_adv = sum(F.mse_loss(df, torch.ones_like(df)) for df in d_fakes_g)
            loss_fm = sum(
                F.l1_loss(ff, fr.detach())
                for fr_list, ff_list in zip(f_reals, f_fakes)
                for fr, ff in zip(fr_list, ff_list)
            )
            loss_stft = mr_stft(fake_pcm, pcm)
            loss_l1 = F.l1_loss(fake_pcm, pcm)
            loss_g = 45.0 * loss_l1 + 10.0 * loss_stft + 2.0 * loss_fm + loss_adv

            opt_g.zero_grad()
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            opt_g.step()

            step += 1
            if step % max(1, args.steps // 10) == 0 or step == 1:
                print(
                    f"step={step:6d}/{args.steps} | loss_g={loss_g.item():.4f} "
                    f"(l1={loss_l1.item():.4f}, stft={loss_stft.item():.4f}) | loss_d={loss_d.item():.4f}"
                )

    # Verify streaming tick-by-tick equivalence before exporting frozen checkpoint
    gen.eval()
    with torch.no_grad():
        test_pcm = dataset[0].unsqueeze(0).to(device)
        mel_patches = mel_ext(test_pcm, normalize=False)  # [1, K, 8, 80]
        offline_out = gen(mel_patches.reshape(1, -1, audio_cfg.n_mels))
        stream_chunks, vstate = [], None
        for k in range(mel_patches.size(1)):
            chunk, vstate = gen.step_tick(mel_patches[:, k], state=vstate)
            stream_chunks.append(chunk)
        stream_out = torch.cat(stream_chunks, dim=1)
        max_diff = (offline_out - stream_out).abs().max().item()
        print(f"[Stage 0] Streaming-vs-Batch max absolute diff: {max_diff:.2e}")

    ckpt_path = os.path.join(args.out_dir, "causal_vocoder_frozen.pt")
    torch.save({"vocoder_config": voc_cfg.__dict__, "state_dict": gen.state_dict()}, ckpt_path)
    print(f"[Stage 0] Saved frozen CausalVocoder checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    main()
