"""Global configuration dataclasses for JEPA-Duplex.

All modules (Step 0 Causal Mel, Stage 0 Vocoder, P0-P2 experiments, and full
Stage 0-4 duplex training) share these exact audio & architectural constants so
training and streaming inference never drift out of sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple


@dataclass
class AudioConfig:
    """Unified 24 kHz / 12.5 Hz (80 ms tick) causal Mel configuration."""

    sample_rate: int = 24_000
    n_fft: int = 512
    win_length: int = 480          # 20 ms
    hop_length: int = 240          # 10 ms -> 100 Hz Mel frame rate
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 12_000.0
    patch_frames: int = 8          # 8 frames * 10 ms = 80 ms per tick (12.5 Hz)
    log_eps: float = 1e-5

    @property
    def tick_samples(self) -> int:
        """New PCM samples per 80 ms tick: 8 * 240 = 1920."""
        return self.patch_frames * self.hop_length

    @property
    def history_samples(self) -> int:
        """Left-context PCM tail needed for zero-lookahead causal STFT: 480 - 240 = 240."""
        return self.win_length - self.hop_length

    @property
    def patch_dim(self) -> int:
        """Flattened acoustic feature dimension per tick: 8 * 80 = 640."""
        return self.patch_frames * self.n_mels

    @property
    def tick_hz(self) -> float:
        return self.sample_rate / float(self.tick_samples)


@dataclass
class VocoderConfig:
    """Stage 0 lightweight causal streaming Vocoder (2-5M parameter budget)."""

    n_mels: int = 80
    upsample_rates: Tuple[int, ...] = (5, 4, 4, 3)   # Product = 240 == hop_length
    upsample_kernel_sizes: Tuple[int, ...] = (10, 8, 8, 6)
    resblock_kernel_sizes: Tuple[int, ...] = (3, 5, 7)
    resblock_dilations: Tuple[Tuple[int, ...], ...] = ((1, 3), (1, 3), (1, 3))
    initial_channels: int = 384                      # ~4.1M params total (within 2-5M budget)


@dataclass
class ModelConfig:
    """JEPA-Duplex Track-A architecture hyperparameters."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    vocoder: VocoderConfig = field(default_factory=VocoderConfig)

    # Backbone (defaults match 32-layer 4B scale; override for P0 0.5B/tiny smoke tests)
    vocab_size: int = 32_000
    text_pad_id: int = 0
    eop_token_id: int = 1
    hidden_dim: int = 2560
    num_layers: int = 32
    lora_end_layer: int = 20       # L1-L20: Frozen Base + Acoustic LoRA; L21-L32: Pure Frozen
    num_heads: int = 20
    num_kv_heads: int = 4
    mlp_ratio: float = 2.75
    lora_rank: int = 64
    lora_alpha: float = 128.0
    lora_dropout: float = 0.05

    # Training-only Causal JEPA (L1-L20 h_mid -> predict clean user EMA future 1-4 ticks)
    jepa_horizons: Tuple[int, ...] = (1, 2, 3, 4)   # 80, 160, 240, 320 ms ahead
    jepa_predictor_layers: int = 2
    jepa_predictor_dim: int = 1024
    jepa_ema_decay: float = 0.996

    # Decoupled M3 heads
    turn_num_classes: int = 3      # 0=HOLD/CONTINUE, 1=BACKCHANNEL_IGNORE, 2=YIELD_INTERRUPT

    # M4 One-Step MeanFlow Speech Head
    meanflow_head_type: Literal["mlp", "temporal"] = "temporal"
    meanflow_layers: int = 4
    meanflow_hidden_dim: int = 512
    meanflow_temporal_heads: int = 8
    meanflow_use_lookback: bool = True
    meanflow_lookback_frames: int = 2
    meanflow_flow_ratio: float = 0.75   # 75% r==t (standard FM) + 25% r<t (JVP MeanFlow)
    meanflow_adaptive_p: float = 0.5
    meanflow_adaptive_c: float = 1e-3

    # Loss weights (Stage 3 combined objective)
    lambda_text: float = 1.0
    lambda_mf: float = 1.0
    lambda_jepa: float = 0.5
    lambda_activity: float = 0.5
    lambda_turn: float = 0.5
    lambda_spectral: float = 0.1

    @classmethod
    def tiny_debug(cls) -> "ModelConfig":
        """Compact 6-layer config for fast CPU/single-GPU smoke testing and P0 prototyping."""
        return cls(
            vocab_size=1024,
            hidden_dim=256,
            num_layers=6,
            lora_end_layer=4,
            num_heads=4,
            num_kv_heads=2,
            lora_rank=16,
            lora_alpha=32.0,
            jepa_predictor_layers=2,
            jepa_predictor_dim=128,
            meanflow_hidden_dim=256,
            meanflow_temporal_heads=4,
            vocoder=VocoderConfig(initial_channels=128),
        )
