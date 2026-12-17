"""Step 0: Strict zero-lookahead Causal Mel Extractor & Per-Bin MVN normalizer.

Guarantees:
  - Sample rate: 24,000 Hz
  - FFT: 512, Window: 480 (20 ms Hann), Hop: 240 (10 ms -> 100 Hz)
  - Patch: 8 frames = 80 ms per tick (12.5 Hz) = 1920 new PCM samples -> [8, 80]
  - Zero future lookahead: left-pads `history_samples = win_length - hop_length = 240`
    samples from the previous tick (or zeros at tick 0), so frame 8 ends exactly
    at sample 1920 (80.0 ms).
  - Streaming tick-by-tick output matches offline batch output to < 1e-6.

Provides both a pure-NumPy reference (`CausalMelExtractorNumPy`, runnable without
PyTorch for fast causality verification & dataset stats) and an identical
PyTorch `nn.Module` (`CausalMelExtractor`) for GPU training & inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .config import AudioConfig

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - local CPU env without torch
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    """HTK Hz -> Mel conversion."""
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    """HTK Mel -> Hz conversion."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(cfg: AudioConfig) -> np.ndarray:
    """Construct triangular Mel filterbank of shape [n_fft // 2 + 1, n_mels]."""
    n_freqs = cfg.n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, cfg.sample_rate / 2.0, n_freqs, dtype=np.float64)

    mel_min = hz_to_mel(np.array([cfg.f_min], dtype=np.float64))[0]
    mel_max = hz_to_mel(np.array([cfg.f_max], dtype=np.float64))[0]
    mel_points = np.linspace(mel_min, mel_max, cfg.n_mels + 2, dtype=np.float64)
    hz_points = mel_to_hz(mel_points)

    fb = np.zeros((n_freqs, cfg.n_mels), dtype=np.float64)
    for m in range(cfg.n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        lower = (fft_freqs - f_left) / max(f_center - f_left, 1e-12)
        upper = (f_right - fft_freqs) / max(f_right - f_center, 1e-12)
        fb[:, m] = np.maximum(0.0, np.minimum(lower, upper))
        # Slaney-style area normalization for balanced bin energy across frequencies
        enorm = 2.0 / max(f_right - f_left, 1e-12)
        fb[:, m] *= enorm

    return fb.astype(np.float32)


def build_hann_window(win_length: int) -> np.ndarray:
    """Periodic Hann window matching torch.hann_window(win_length, periodic=True)."""
    n = np.arange(win_length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / win_length)).astype(np.float32)


@dataclass
class PerBinMVN:
    """Global per-frequency-bin Mean-Variance Normalization stats (80 bins)."""

    mean: np.ndarray  # [80]
    std: np.ndarray   # [80]

    @classmethod
    def identity(cls, n_mels: int = 80) -> "PerBinMVN":
        return cls(
            mean=np.zeros(n_mels, dtype=np.float32),
            std=np.ones(n_mels, dtype=np.float32),
        )

    def normalize(self, mel: np.ndarray) -> np.ndarray:
        return (mel - self.mean) / np.maximum(self.std, 1e-5)

    def denormalize(self, mel_norm: np.ndarray) -> np.ndarray:
        return mel_norm * np.maximum(self.std, 1e-5) + self.mean

    def save(self, path: str) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: str) -> "PerBinMVN":
        data = np.load(path)
        return cls(mean=data["mean"].astype(np.float32), std=data["std"].astype(np.float32))


class CausalMelExtractorNumPy:
    """Pure-NumPy zero-lookahead Causal Mel extractor (exact reference)."""

    def __init__(self, cfg: AudioConfig = AudioConfig(), mvn: Optional[PerBinMVN] = None):
        self.cfg = cfg
        self.window = build_hann_window(cfg.win_length)       # [480]
        self.mel_fb = build_mel_filterbank(cfg)               # [257, 80]
        self.mvn = mvn if mvn is not None else PerBinMVN.identity(cfg.n_mels)

    def init_cache(self) -> np.ndarray:
        """Initial left-history PCM tail [240] filled with zeros."""
        return np.zeros(self.cfg.history_samples, dtype=np.float32)

    def _frames_to_logmel(self, frames: np.ndarray, normalize: bool = False) -> np.ndarray:
        """Convert windowed PCM frames [N, win_length] -> Log-Mel [N, n_mels]."""
        windowed = frames * self.window[None, :]
        spec = np.fft.rfft(windowed, n=self.cfg.n_fft, axis=-1)
        mag = np.abs(spec).astype(np.float32)
        mel = mag @ self.mel_fb
        log_mel = np.log(np.maximum(mel, self.cfg.log_eps)).astype(np.float32)
        if normalize:
            log_mel = self.mvn.normalize(log_mel)
        return log_mel

    def extract_batch(self, pcm: np.ndarray, normalize: bool = False) -> np.ndarray:
        """Offline causal extraction for 1D waveform [T].

        If T is a multiple of tick_samples (1920), returns patches [K, 8, 80].
        Specifically, trims trailing partial hop if T is not a multiple of hop_length,
        left-pads `history_samples` (240) zeros, and slices causal windows strictly
        ending at t = hop, 2*hop, ..., N*hop (zero future lookahead).
        """
        pcm = np.asarray(pcm, dtype=np.float32)
        assert pcm.ndim == 1, f"Expected 1D PCM, got shape {pcm.shape}"
        n_frames = pcm.shape[0] // self.cfg.hop_length
        if n_frames == 0:
            return np.zeros((0, self.cfg.n_mels), dtype=np.float32)

        padded = np.concatenate([self.init_cache(), pcm[: n_frames * self.cfg.hop_length]])
        # Frame i spans [i * hop : i * hop + win_length] -> ends at (i + 1) * hop in pcm
        idx = (
            np.arange(n_frames)[:, None] * self.cfg.hop_length
            + np.arange(self.cfg.win_length)[None, :]
        )
        frames = padded[idx]  # [n_frames, 480]
        return self._frames_to_logmel(frames, normalize=normalize)

    def extract_patches(self, pcm: np.ndarray, normalize: bool = False) -> np.ndarray:
        """Offline causal extraction grouped into 80 ms ticks [K, 8, 80]."""
        mel = self.extract_batch(pcm, normalize=normalize)
        n_ticks = mel.shape[0] // self.cfg.patch_frames
        mel = mel[: n_ticks * self.cfg.patch_frames]
        return mel.reshape(n_ticks, self.cfg.patch_frames, self.cfg.n_mels)

    def step_tick(
        self,
        pcm_tick: np.ndarray,
        cache: Optional[np.ndarray] = None,
        normalize: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Streaming single-tick causal Mel: [1920] + cache[240] -> ([8, 80], new_cache[240])."""
        pcm_tick = np.asarray(pcm_tick, dtype=np.float32)
        assert pcm_tick.shape == (self.cfg.tick_samples,), (
            f"Expected single-tick PCM of shape ({self.cfg.tick_samples},), got {pcm_tick.shape}"
        )
        if cache is None:
            cache = self.init_cache()
        assert cache.shape == (self.cfg.history_samples,)

        buf = np.concatenate([cache, pcm_tick])  # [2160]
        idx = (
            np.arange(self.cfg.patch_frames)[:, None] * self.cfg.hop_length
            + np.arange(self.cfg.win_length)[None, :]
        )
        frames = buf[idx]  # [8, 480]
        mel_patch = self._frames_to_logmel(frames, normalize=normalize)  # [8, 80]
        new_cache = buf[-self.cfg.history_samples :].copy()
        return mel_patch, new_cache

    @staticmethod
    def fit_mvn_from_mels(mel_list: list[np.ndarray], active_masks: Optional[list[np.ndarray]] = None) -> PerBinMVN:
        """Compute global Per-Bin MVN stats over active speech frames."""
        selected = []
        for i, mel in enumerate(mel_list):
            flat = mel.reshape(-1, mel.shape[-1])
            if active_masks is not None:
                m = active_masks[i].reshape(-1).astype(bool)
                flat = flat[m]
            if flat.shape[0] > 0:
                selected.append(flat.astype(np.float64))
        stacked = np.concatenate(selected, axis=0)
        mean = stacked.mean(axis=0).astype(np.float32)
        std = np.maximum(stacked.std(axis=0), 1e-4).astype(np.float32)
        return PerBinMVN(mean=mean, std=std)


if HAS_TORCH:

    class CausalMelExtractor(nn.Module):
        """Zero-parameter PyTorch Causal Mel Extractor matching CausalMelExtractorNumPy."""

        def __init__(self, cfg: AudioConfig = AudioConfig(), mvn: Optional[PerBinMVN] = None):
            super().__init__()
            self.cfg = cfg
            self.register_buffer("window", torch.from_numpy(build_hann_window(cfg.win_length)))
            self.register_buffer("mel_fb", torch.from_numpy(build_mel_filterbank(cfg)))

            mvn_stats = mvn if mvn is not None else PerBinMVN.identity(cfg.n_mels)
            self.register_buffer("mvn_mean", torch.from_numpy(mvn_stats.mean))
            self.register_buffer("mvn_std", torch.from_numpy(mvn_stats.std))

        def load_mvn(self, mvn: PerBinMVN) -> None:
            self.mvn_mean.copy_(torch.from_numpy(mvn.mean).to(self.mvn_mean.device))
            self.mvn_std.copy_(torch.from_numpy(mvn.std).to(self.mvn_std.device))

        def normalize(self, mel: torch.Tensor) -> torch.Tensor:
            return (mel - self.mvn_mean) / self.mvn_std.clamp_min(1e-5)

        def denormalize(self, mel_norm: torch.Tensor) -> torch.Tensor:
            return mel_norm * self.mvn_std.clamp_min(1e-5) + self.mvn_mean

        def init_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros(batch_size, self.cfg.history_samples, device=device, dtype=dtype)

        def _frames_to_logmel(self, frames: torch.Tensor, normalize: bool = False) -> torch.Tensor:
            # frames: [B, N, win_length]
            windowed = frames * self.window
            spec = torch.fft.rfft(windowed, n=self.cfg.n_fft, dim=-1)
            mag = spec.abs()
            mel = torch.matmul(mag, self.mel_fb)
            log_mel = torch.log(mel.clamp_min(self.cfg.log_eps))
            if normalize:
                log_mel = self.normalize(log_mel)
            return log_mel

        def forward(self, pcm: torch.Tensor, normalize: bool = False) -> torch.Tensor:
            """Offline batch causal extraction: [B, T] -> [B, K, 8, 80]."""
            assert pcm.ndim == 2, f"Expected [B, T], got {tuple(pcm.shape)}"
            bsz, total = pcm.shape
            n_ticks = total // self.cfg.tick_samples
            usable = n_ticks * self.cfg.tick_samples
            if n_ticks == 0:
                return pcm.new_zeros((bsz, 0, self.cfg.patch_frames, self.cfg.n_mels))

            padded = F.pad(pcm[:, :usable], (self.cfg.history_samples, 0))  # [B, 240 + usable]
            frames = padded.unfold(dimension=1, size=self.cfg.win_length, step=self.cfg.hop_length)  # [B, 8*K, 480]
            log_mel = self._frames_to_logmel(frames, normalize=normalize)  # [B, 8*K, 80]
            return log_mel.view(bsz, n_ticks, self.cfg.patch_frames, self.cfg.n_mels)

        def step_tick(
            self,
            pcm_tick: torch.Tensor,
            cache: Optional[torch.Tensor] = None,
            normalize: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Streaming single-tick causal extraction: [B, 1920] + cache[B, 240] -> ([B, 8, 80], cache[B, 240])."""
            assert pcm_tick.ndim == 2 and pcm_tick.shape[1] == self.cfg.tick_samples
            bsz = pcm_tick.shape[0]
            if cache is None:
                cache = self.init_cache(bsz, pcm_tick.device, pcm_tick.dtype)
            buf = torch.cat([cache, pcm_tick], dim=1)  # [B, 2160]
            frames = buf.unfold(dimension=1, size=self.cfg.win_length, step=self.cfg.hop_length)  # [B, 8, 480]
            mel_patch = self._frames_to_logmel(frames, normalize=normalize)  # [B, 8, 80]
            new_cache = buf[:, -self.cfg.history_samples :].clone()
            return mel_patch, new_cache
