"""Module 2: Unified Causal LLM Backbone (L1-20 Frozen+LoRA, L21-32 Frozen)
+ Training-Only Clean-User Causal JEPA Auxiliary Module.

Key invariants:
  - Unified KV Cache across all 32 layers (no MoT routing / mixed-KV split conflicts).
  - Layers 1..lora_end_layer (L1-L20): base weights frozen + trainable Acoustic LoRA.
  - Layers lora_end_layer+1..num_layers (L21-L32): purely frozen base weights.
  - Causal JEPA runs ONLY during training:
      * EMA Target is a stop-gradient shadow copy of (Linear_user + L1..L20)
        and receives ONLY clean user-track Mel (no self-voice, no echo).
      * JEPA Predictor predicts future clean user hidden representations at
        horizons Delta in {1, 2, 3, 4} (80-320 ms ahead) from online h_k^mid.
      * Entire JEPA module is pruned/deleted for zero-overhead inference.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class LoRALinear(nn.Module):
    """Frozen base nn.Linear + optional trainable low-rank LoRA bypass."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 0,
        alpha: float = 1.0,
        dropout: float = 0.0,
        bias: bool = False,
        freeze_base: bool = True,
    ):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False

        self.rank = rank
        if rank > 0:
            self.scale = alpha / float(rank)
            self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.lora_a = nn.Parameter(torch.empty(rank, in_features))
            self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.scale = 0.0
            self.dropout = nn.Identity()
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.rank > 0:
            lora_out = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b)
            out = out + lora_out * self.scale
        return out


def apply_rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10_000.0) -> torch.Tensor:
    """Rotary positional embedding on tensor x of shape [B, H, T, D_head]."""
    d_head = x.size(-1)
    half = d_head // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    freqs = torch.outer(positions.float(), inv_freq)  # [T, half]
    cos = freqs.cos().to(x.dtype)[None, None, :, :]
    sin = freqs.sin().to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalGQAAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with Unified KV Cache."""

    def __init__(self, cfg: ModelConfig, use_lora: bool):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        assert self.hidden_dim % self.num_heads == 0
        assert self.num_heads % self.num_kv_heads == 0
        self.head_dim = self.hidden_dim // self.num_heads
        self.kv_repeat = self.num_heads // self.num_kv_heads

        r = cfg.lora_rank if use_lora else 0
        self.q_proj = LoRALinear(cfg.hidden_dim, self.num_heads * self.head_dim, r, cfg.lora_alpha, cfg.lora_dropout)
        self.k_proj = LoRALinear(cfg.hidden_dim, self.num_kv_heads * self.head_dim, r, cfg.lora_alpha, cfg.lora_dropout)
        self.v_proj = LoRALinear(cfg.hidden_dim, self.num_kv_heads * self.head_dim, r, cfg.lora_alpha, cfg.lora_dropout)
        self.o_proj = LoRALinear(self.num_heads * self.head_dim, cfg.hidden_dim, r, cfg.lora_alpha, cfg.lora_dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        past_len = 0 if past_kv is None else past_kv[0].size(2)
        positions = torch.arange(past_len, past_len + seq_len, device=x.device)

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, positions)
        k = apply_rope(k, positions)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v)

        if self.kv_repeat > 1:
            k_attn = k.repeat_interleave(self.kv_repeat, dim=1)
            v_attn = v.repeat_interleave(self.kv_repeat, dim=1)
        else:
            k_attn, v_attn = k, v

        # Use causal mask for multi-token chunks (training/prefill); single-step decode sees all past KV
        is_causal = seq_len > 1 and past_len == 0
        if seq_len > 1 and past_len > 0:
            total_k = past_len + seq_len
            mask = torch.ones((seq_len, total_k), device=x.device, dtype=torch.bool).tril(diagonal=past_len)
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)
        return self.o_proj(out), new_kv


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig, use_lora: bool):
        super().__init__()
        inter = int(cfg.hidden_dim * cfg.mlp_ratio)
        r = cfg.lora_rank if use_lora else 0
        self.gate_proj = LoRALinear(cfg.hidden_dim, inter, r, cfg.lora_alpha, cfg.lora_dropout)
        self.up_proj = LoRALinear(cfg.hidden_dim, inter, r, cfg.lora_alpha, cfg.lora_dropout)
        self.down_proj = LoRALinear(inter, cfg.hidden_dim, r, cfg.lora_alpha, cfg.lora_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CausalTransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, use_lora: bool):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_dim)
        self.attn = CausalGQAAttention(cfg, use_lora=use_lora)
        self.mlp_norm = RMSNorm(cfg.hidden_dim)
        self.mlp = SwiGLUMLP(cfg, use_lora=use_lora)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_kv = self.attn(self.attn_norm(x), past_kv=past_kv)
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, new_kv


class UnifiedCausalBackbone(nn.Module):
    """M2 Backbone: L1..L20 (Frozen + Acoustic LoRA) -> h_mid; L21..L32 (Frozen) -> h_k."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        assert 1 <= cfg.lora_end_layer <= cfg.num_layers
        self.shallow_layers = nn.ModuleList(
            [CausalTransformerBlock(cfg, use_lora=True) for _ in range(cfg.lora_end_layer)]
        )
        self.deep_layers = nn.ModuleList(
            [CausalTransformerBlock(cfg, use_lora=False) for _ in range(cfg.num_layers - cfg.lora_end_layer)]
        )
        self.mid_norm = RMSNorm(cfg.hidden_dim)
        self.final_norm = RMSNorm(cfg.hidden_dim)

    def forward_shallow(
        self,
        x: torch.Tensor,
        past_kvs: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run only L1..L20 (used by both online model and EMA target branch)."""
        new_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.shallow_layers):
            pkv = None if past_kvs is None else past_kvs[idx]
            x, nkv = layer(x, past_kv=pkv)
            new_kvs.append(nkv)
        return self.mid_norm(x), new_kvs

    def forward(
        self,
        x: torch.Tensor,
        past_kvs: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run full L1..L32 -> (h_mid [B, K, d], h_top [B, K, d], unified_kv_cache)."""
        n_shallow = len(self.shallow_layers)
        shallow_past = None if past_kvs is None else past_kvs[:n_shallow]
        deep_past = None if past_kvs is None else past_kvs[n_shallow:]

        h_mid, shallow_kvs = self.forward_shallow(x, past_kvs=shallow_past)

        h = h_mid
        deep_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.deep_layers):
            pkv = None if deep_past is None else deep_past[idx]
            h, nkv = layer(h, past_kv=pkv)
            deep_kvs.append(nkv)

        h_top = self.final_norm(h)
        return h_mid, h_top, shallow_kvs + deep_kvs


class CausalJEPAPredictor(nn.Module):
    """Lightweight predictor P_theta(h_k^mid, Delta) -> predicted future clean user latent [B, K, H, d]."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.horizons = cfg.jepa_horizons
        self.num_horizons = len(cfg.jepa_horizons)
        self.horizon_embed = nn.Embedding(self.num_horizons, cfg.hidden_dim)

        layers: List[nn.Module] = [nn.Linear(cfg.hidden_dim, cfg.jepa_predictor_dim), nn.GELU()]
        for _ in range(max(0, cfg.jepa_predictor_layers - 1)):
            layers.extend(
                [
                    nn.LayerNorm(cfg.jepa_predictor_dim),
                    nn.Linear(cfg.jepa_predictor_dim, cfg.jepa_predictor_dim),
                    nn.GELU(),
                ]
            )
        layers.append(nn.Linear(cfg.jepa_predictor_dim, cfg.hidden_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, h_mid: torch.Tensor) -> torch.Tensor:
        """h_mid: [B, K, d] -> preds: [B, K, num_horizons, d]."""
        h_idx = torch.arange(self.num_horizons, device=h_mid.device)
        delta_emb = self.horizon_embed(h_idx)[None, None, :, :]  # [1, 1, H, d]
        inp = h_mid.unsqueeze(2) + delta_emb                     # [B, K, H, d]
        return self.net(inp)


class CausalJEPAModule(nn.Module):
    """Training-only Clean-User Causal JEPA branch (pruned completely at inference).

    Online branch receives mixed microphone input (+ echo + system ref + text).
    EMA Target branch is a stop-gradient shadow copy of (Linear_user + input_norm + L1..L20)
    and receives ONLY clean user-track Mel, blocking self-voice/echo shortcuts.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        online_linear_user: nn.Linear,
        online_input_norm: nn.LayerNorm,
        online_shallow_layers: nn.ModuleList,
        online_mid_norm: RMSNorm,
    ):
        super().__init__()
        self.cfg = cfg
        self.horizons = cfg.jepa_horizons
        self.ema_decay = cfg.jepa_ema_decay

        self.predictor = CausalJEPAPredictor(cfg)

        # Deep-copy target modules and disable gradients permanently (stop-gradient)
        self.ema_linear_user = copy.deepcopy(online_linear_user)
        self.ema_input_norm = copy.deepcopy(online_input_norm)
        self.ema_shallow_layers = copy.deepcopy(online_shallow_layers)
        self.ema_mid_norm = copy.deepcopy(online_mid_norm)
        for mod in (self.ema_linear_user, self.ema_input_norm, self.ema_shallow_layers, self.ema_mid_norm):
            for p in mod.parameters():
                p.requires_grad = False

    @torch.no_grad()
    def update_ema(
        self,
        online_linear_user: nn.Linear,
        online_input_norm: nn.LayerNorm,
        online_shallow_layers: nn.ModuleList,
        online_mid_norm: RMSNorm,
        decay: Optional[float] = None,
    ) -> None:
        """Exponential moving average update: theta_bar <- tau * theta_bar + (1 - tau) * theta."""
        tau = self.ema_decay if decay is None else decay
        pairs = [
            (self.ema_linear_user, online_linear_user),
            (self.ema_input_norm, online_input_norm),
            (self.ema_shallow_layers, online_shallow_layers),
            (self.ema_mid_norm, online_mid_norm),
        ]
        for ema_mod, onl_mod in pairs:
            for p_ema, p_onl in zip(ema_mod.parameters(), onl_mod.parameters()):
                p_ema.data.mul_(tau).add_(p_onl.data, alpha=1.0 - tau)

    @torch.no_grad()
    def encode_clean_target(self, clean_user_mel: torch.Tensor) -> torch.Tensor:
        """Run stop-gradient EMA target strictly on clean user Mel [B, K, 8, 80] -> [B, K, d]."""
        if clean_user_mel.ndim == 4:
            clean_user_mel = clean_user_mel.reshape(clean_user_mel.size(0), clean_user_mel.size(1), -1)
        x = self.ema_input_norm(self.ema_linear_user(clean_user_mel))
        for layer in self.ema_shallow_layers:
            x, _ = layer(x, past_kv=None)
        return self.ema_mid_norm(x)

    def compute_loss(
        self,
        h_mid_online: torch.Tensor,
        clean_user_mel: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute multi-horizon causal JEPA loss across Delta in {1, 2, 3, 4}.

        Args:
            h_mid_online:   [B, K, d] online shallow-mid hidden states.
            clean_user_mel: [B, K, 8, 80] clean user-only Mel (no echo / no system voice).
            valid_mask:     Optional [B, K] bool/float mask for non-padded ticks.
        """
        bsz, seq_len, _ = h_mid_online.shape
        preds = self.predictor(h_mid_online)                     # [B, K, H, d]
        targets = self.encode_clean_target(clean_user_mel)       # [B, K, d], stop-grad
        # Normalize targets along feature dim for collapse-resistant scale stability
        targets_norm = F.layer_norm(targets, (targets.size(-1),))

        total_loss = h_mid_online.new_tensor(0.0)
        horizon_count = 0
        for h_idx, delta in enumerate(self.horizons):
            if seq_len <= delta:
                continue
            p_slice = preds[:, :-delta, h_idx, :]                # [B, K-delta, d]
            t_slice = targets_norm[:, delta:, :].detach()        # [B, K-delta, d]
            sq_err = (p_slice - t_slice).pow(2).mean(dim=-1)     # [B, K-delta]
            if valid_mask is not None:
                m = valid_mask[:, delta:].float() * valid_mask[:, :-delta].float()
                denom = m.sum().clamp_min(1.0)
                h_loss = (sq_err * m).sum() / denom
            else:
                h_loss = sq_err.mean()
            total_loss = total_loss + h_loss
            horizon_count += 1

        if horizon_count > 0:
            total_loss = total_loss / float(horizon_count)

        # Representation variance diagnostic (helps monitor against collapse during training)
        target_std = targets.detach().float().std(dim=(0, 1)).mean()
        return {"loss_jepa": total_loss, "jepa_target_std": target_std}
