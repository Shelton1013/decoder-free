"""Module 1: Encoder-free Three-Stream Frontend with Single-Position Summing.

Takes three parallel inputs at every 80 ms (12.5 Hz) tick k:
  1. User microphone Causal Mel patch:   M_k^user  [B, K, 8, 80] -> flat [B, K, 640]
  2. System actual-playback Mel ref:     M_{k-1}^play [B, K, 8, 80] -> flat [B, K, 640]
  3. Previous committed text token ID:   z_{k-1}   [B, K]

Projects each stream independently into R^d and sums them into a single LLM
sequence position: e_k = W_user(u_k) + W_sys(s_{k-1}) + E_text(z_{k-1}).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .config import ModelConfig


class ThreeStreamFrontend(nn.Module):
    """M1: Encoder-free 12.5 Hz three-stream single-position fusion."""

    def __init__(self, cfg: ModelConfig, shared_text_embed: Optional[nn.Embedding] = None):
        super().__init__()
        self.cfg = cfg
        patch_dim = cfg.audio.patch_dim  # 8 * 80 = 640

        # Strictly independent projection matrices for user mic vs. system playback ref
        self.linear_user = nn.Linear(patch_dim, cfg.hidden_dim)
        self.linear_sys = nn.Linear(patch_dim, cfg.hidden_dim)
        self.text_embed = (
            shared_text_embed
            if shared_text_embed is not None
            else nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        )
        self.input_norm = nn.LayerNorm(cfg.hidden_dim)

    def encode_user_only(self, mel_user: torch.Tensor) -> torch.Tensor:
        """Project clean user Mel [B, K, 8, 80] (or [B, K, 640]) -> [B, K, d]."""
        if mel_user.ndim == 4:
            mel_user = mel_user.reshape(mel_user.size(0), mel_user.size(1), -1)
        return self.input_norm(self.linear_user(mel_user))

    def forward(
        self,
        mel_user: torch.Tensor,
        mel_sys: Optional[torch.Tensor] = None,
        text_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse up to three streams into single-position embeddings [B, K, d].

        Args:
            mel_user: [B, K, 8, 80] or [B, K, 640] (required in Stage 1/3).
            mel_sys:  [B, K, 8, 80] or [B, K, 640] (optional; None in Stage 1 ASR).
            text_ids: [B, K] long tensor (optional; None if audio-only step).
        """
        if mel_user.ndim == 4:
            mel_user = mel_user.reshape(mel_user.size(0), mel_user.size(1), -1)
        e = self.linear_user(mel_user)

        if mel_sys is not None:
            if mel_sys.ndim == 4:
                mel_sys = mel_sys.reshape(mel_sys.size(0), mel_sys.size(1), -1)
            e = e + self.linear_sys(mel_sys)

        if text_ids is not None:
            e = e + self.text_embed(text_ids)

        return self.input_norm(e)
