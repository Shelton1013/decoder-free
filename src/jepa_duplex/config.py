"""Global configuration dataclasses for JEPA-Duplex.

All modules (Step 0 Causal Mel, Stage 0 Vocoder, P0-P2 experiments, and full
Stage 0-4 duplex training) share these exact audio & architectural constants so
training and streaming inference never drift out of sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple


AUDIO_PRESETS = ("24k_80ms", "16k_40ms", "16k_20ms", "vocos24k_43ms", "vocos24k_21ms")


@dataclass
class AudioConfig:
    """Unified causal/streaming Mel configuration supporting multi-scale presets.

    Presets:
      - `24k_80ms` (default): 24 kHz, 80-bin (0-12 kHz), 10 ms hop, pf=8 -> 80.0 ms (12.5 Hz)
      - `16k_40ms` (scaled ASR): 16 kHz native, 80-bin (0-8 kHz full speech band), 10 ms hop, pf=4 -> 40.0 ms (25.0 Hz)
      - `16k_20ms` (high-res ASR): 16 kHz native, 80-bin (0-8 kHz), 10 ms hop, pf=2 -> 20.0 ms (50.0 Hz)
      - `vocos24k_43ms` (unified ASR<->TTS): 24 kHz Vocos 100-bin, hop=256 (10.67 ms), pf=4 -> 42.67 ms (23.44 Hz)
      - `vocos24k_21ms` (MELLE-rate unified): 24 kHz Vocos 100-bin, hop=256 (10.67 ms), pf=2 -> 21.33 ms (46.88 Hz)
    """

    sample_rate: int = 24_000
    n_fft: int = 512
    win_length: int = 480          # 20 ms
    hop_length: int = 240          # 10 ms -> 100 Hz Mel frame rate
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 12_000.0
    patch_frames: int = 8          # 8 frames * 10 ms = 80 ms per tick (12.5 Hz)
    log_eps: float = 1e-5
    preset_name: str = "24k_80ms"
    use_vocos_extractor: bool = False

    @classmethod
    def from_preset(cls, preset: str) -> "AudioConfig":
        if preset == "24k_80ms":
            return cls(preset_name="24k_80ms")
        if preset == "16k_40ms":
            return cls(
                sample_rate=16_000,
                n_fft=400,
                win_length=320,    # 20 ms at 16 kHz
                hop_length=160,    # 10 ms at 16 kHz -> 100 Hz
                n_mels=80,
                f_min=0.0,
                f_max=8_000.0,
                patch_frames=4,    # 40 ms per tick (25.0 Hz)
                preset_name="16k_40ms",
            )
        if preset == "16k_20ms":
            return cls(
                sample_rate=16_000,
                n_fft=400,
                win_length=320,
                hop_length=160,
                n_mels=80,
                f_min=0.0,
                f_max=8_000.0,
                patch_frames=2,    # 20 ms per tick (50.0 Hz)
                preset_name="16k_20ms",
            )
        if preset in ("vocos24k_43ms", "vocos24k_21ms"):
            pf = 4 if preset == "vocos24k_43ms" else 2
            return cls(
                sample_rate=24_000,
                n_fft=1024,
                win_length=1024,
                hop_length=256,
                n_mels=100,
                f_min=0.0,
                f_max=12_000.0,
                patch_frames=pf,
                log_eps=1e-7,
                preset_name=preset,
                use_vocos_extractor=True,
            )
        raise ValueError(f"Unknown audio preset '{preset}'. Choices: {AUDIO_PRESETS}")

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
