"""Module 3: Decoupled Decision Heads (Text + Speech Activity + Turn-taking).

Separating `Speech Activity Head` from `Text Head` prevents text `<text_pad>`
tokens during sustained vowels (e.g., 240 ms syllable across 3 ticks), laughter,
or breathing from prematurely muting the acoustic stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


@dataclass
class DecisionOutputs:
    text_logits: torch.Tensor       # [B, K, V]
    activity_logits: torch.Tensor   # [B, K, 1] -> sigmoid = P(system speaking)
    turn_logits: torch.Tensor       # [B, K, C_turn] (0=HOLD, 1=BACKCHANNEL, 2=YIELD_INTERRUPT)


class DecoupledDecisionHeads(nn.Module):
    """M3: Three independent lightweight output heads conditioned on top hidden state h_k."""

    def __init__(self, cfg: ModelConfig, tied_text_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.cfg = cfg

        # 3A. Text Head: decides what token z_k to commit (word / <text_pad> / <EOP>)
        self.text_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        if tied_text_weight is not None:
            self.text_head.weight = nn.Parameter(tied_text_weight)

        # 3B. Speech Activity Head: decides whether system speech is active on tick k
        self.activity_head = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim // 4, 1),
        )

        # 3C. Turn-taking Head: decides HOLD / BACKCHANNEL_IGNORE / YIELD_INTERRUPT
        self.turn_head = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim // 4, cfg.turn_num_classes),
        )

    def forward(self, h_top: torch.Tensor) -> DecisionOutputs:
        """h_top: [B, K, d] -> DecisionOutputs."""
        return DecisionOutputs(
            text_logits=self.text_head(h_top),
            activity_logits=self.activity_head(h_top),
            turn_logits=self.turn_head(h_top),
        )

    @staticmethod
    def compute_losses(
        outputs: DecisionOutputs,
        target_text: Optional[torch.Tensor] = None,       # [B, K] long, -100 ignored
        target_activity: Optional[torch.Tensor] = None,   # [B, K] float {0, 1}
        target_turn: Optional[torch.Tensor] = None,       # [B, K] long {0,1,2}, -100 ignored
        valid_mask: Optional[torch.Tensor] = None,        # [B, K] bool/float
    ) -> dict[str, torch.Tensor]:
        zero = outputs.text_logits.new_tensor(0.0)
        losses = {"loss_text": zero, "loss_activity": zero, "loss_turn": zero}

        if target_text is not None:
            losses["loss_text"] = F.cross_entropy(
                outputs.text_logits.reshape(-1, outputs.text_logits.size(-1)),
                target_text.reshape(-1),
                ignore_index=-100,
            )

        if target_activity is not None:
            bce = F.binary_cross_entropy_with_logits(
                outputs.activity_logits.squeeze(-1),
                target_activity.float(),
                reduction="none",
            )
            if valid_mask is not None:
                m = valid_mask.float()
                losses["loss_activity"] = (bce * m).sum() / m.sum().clamp_min(1.0)
            else:
                losses["loss_activity"] = bce.mean()

        if target_turn is not None:
            losses["loss_turn"] = F.cross_entropy(
                outputs.turn_logits.reshape(-1, outputs.turn_logits.size(-1)),
                target_turn.reshape(-1),
                ignore_index=-100,
            )

        return losses
