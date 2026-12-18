"""Lightweight Pure-Conv/Transformer Mel-to-Character Perceptual CTC Ear (Frozen during TTS).

Used strictly during TTS training (`--mel-ctc-ear-ckpt`) on top of MeanFlow's 1-step
synthesized Mel spectrogram `M_hat = eps - u_theta(eps, r=0, tau=1; h_k)` so that
intelligibility gradients flow end-to-end THROUGH MeanFlow -> AdaLN(h_k) -> LLM L0..L23,
eliminating the 896-dim orthogonal subspace decoupling loophole with zero RNN/cuDNN
eval-backward restrictions and zero inference overhead (deleted at export).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvResBlock1D(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.norm = nn.LayerNorm(dim)
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        h = self.norm(x).transpose(1, 2)
        h = F.gelu(self.conv1(h))
        h = self.drop(self.conv2(h)).transpose(1, 2)
        return x + h


class MelCTCEar(nn.Module):
    """Maps MVN-normalized [B, K, 8, 100] Mel patches -> [B, 4*K, num_classes] CTC logits (46.88 Hz)."""

    def __init__(
        self,
        n_mels: int = 100,
        hidden_dim: int = 256,
        num_classes: int = 29,
        num_conv_blocks: int = 4,
        num_attn_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        # Downsample 8*K (93.75 Hz) by 2x -> 4*K (46.88 Hz = 4 CTC steps per 85.33 ms tick)
        self.stem = nn.Conv1d(n_mels, hidden_dim, kernel_size=5, stride=2, padding=2)
        dilations = [1, 2, 1, 2][:num_conv_blocks]
        self.conv_blocks = nn.ModuleList(
            [_ConvResBlock1D(hidden_dim, kernel_size=5, dilation=d, dropout=dropout) for d in dilations]
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_attn_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, mel_patches: torch.Tensor, sub_valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """mel_patches: [B, K, 8, 100] -> logits: [B, 4*K, num_classes]."""
        bsz, k_ticks, pf, nm = mel_patches.shape
        x = mel_patches.reshape(bsz, k_ticks * pf, nm).transpose(1, 2)  # [B, 100, 8*K]
        x = F.gelu(self.stem(x)).transpose(1, 2)                         # [B, 4*K, D]
        for blk in self.conv_blocks:
            x = blk(x)
        pad_mask = (~sub_valid_mask) if sub_valid_mask is not None else None
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.head(self.out_norm(x))
