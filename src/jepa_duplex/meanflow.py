"""Module 4: One-Step MeanFlow Speech Head directly in 8x80 (640-dim) Mel Space.

Supports both P0-2 ablation head architectures under one clean API:
  1. `mlp`:      4-Layer AdaLN MLP directly mapping flat 640 -> 640.
  2. `temporal`: 4-Layer Lightweight Temporal MeanFlow operating on [8, 80]
                 (or [(2 + 8), 80] with optional 2-frame lookback anchor from
                 the previous tick M_{k-1, -2:} to prevent 80 ms seam jumps).

Uses explicit math attention (no fused FlashAttention kernel) so PyTorch
forward-mode AD (`torch.func.jvp`) works reliably on every CPU/GPU build.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class SinusoidalTimeEmbed(nn.Module):
    """Fourier sinusoidal embedding for scalar flow time r or tau in [0, 1]."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [N] -> [N, dim]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000.0) * torch.arange(0, half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * 2.0 * math.pi
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self.mlp(emb)


class AdaLNResBlock(nn.Module):
    """Residual MLP block modulated by AdaLN-Zero conditioning."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.ada = nn.Linear(dim, dim * 3)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [N, ..., dim], cond: [N, dim]
        shift, scale, gate = self.ada(cond).chunk(3, dim=-1)
        while shift.ndim < x.ndim:
            shift = shift.unsqueeze(1)
            scale = scale.unsqueeze(1)
            gate = gate.unsqueeze(1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(F.silu(self.fc1(h)))
        return x + gate * h


class JVPCompatibleSelfAttention(nn.Module):
    """Explicit matmul multi-head self-attention (100% compatible with torch.func.jvp)."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, L, dim] where L is 8 (or 10 with 2-frame lookback)
        n, l, d = x.shape
        qkv = self.qkv(x).view(n, l, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [N, H, L, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n, l, d)
        return self.proj(out)


class TemporalAdaLNBlock(nn.Module):
    """Lightweight temporal block over the 8 (or 2+8) sub-frames inside an 80 ms tick."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = JVPCompatibleSelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=4)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )
        self.ada = nn.Linear(dim, dim * 6)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [N, L, dim], cond: [N, dim]
        s1, sc1, g1, s2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        x = x + g1.unsqueeze(1) * self.attn(h1)

        h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        conv_out = self.conv(h2.transpose(1, 2)).transpose(1, 2)
        x = x + g2.unsqueeze(1) * self.ffn(h2 + conv_out)
        return x


class MeanFlowSpeechHead(nn.Module):
    """M4: One-Step MeanFlow Speech Head predicting average velocity u_theta(M_tau, r, tau; cond)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.head_type = cfg.meanflow_head_type
        self.patch_frames = cfg.audio.patch_frames    # 8
        self.n_mels = cfg.audio.n_mels                # 80
        self.patch_dim = cfg.audio.patch_dim          # 640
        self.hid = cfg.meanflow_hidden_dim
        self.use_lookback = cfg.meanflow_use_lookback and self.head_type == "temporal"
        self.lookback_frames = cfg.meanflow_lookback_frames if self.use_lookback else 0

        # Conditioning encoder: fuses (h_k, E(z_k), r_emb, tau_emb) -> [N, hid]
        self.cond_proj = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, self.hid),
            nn.SiLU(),
            nn.Linear(self.hid, self.hid),
        )
        self.r_embed = SinusoidalTimeEmbed(self.hid)
        self.tau_embed = SinusoidalTimeEmbed(self.hid)
        self.time_fuse = nn.Sequential(
            nn.Linear(self.hid * 3, self.hid),
            nn.SiLU(),
            nn.Linear(self.hid, self.hid),
        )

        if self.head_type == "mlp":
            self.in_proj = nn.Linear(self.patch_dim, self.hid)
            self.blocks = nn.ModuleList([AdaLNResBlock(self.hid) for _ in range(cfg.meanflow_layers)])
            self.out_norm = nn.LayerNorm(self.hid)
            self.out_proj = nn.Linear(self.hid, self.patch_dim)
        elif self.head_type == "temporal":
            total_frames = self.lookback_frames + self.patch_frames
            self.in_proj = nn.Linear(self.n_mels, self.hid)
            self.pos_embed = nn.Parameter(torch.randn(1, total_frames, self.hid) * 0.02)
            # Distinguish clean lookback frames (0) vs noisy target frames (1)
            self.role_embed = nn.Embedding(2, self.hid)
            self.blocks = nn.ModuleList(
                [TemporalAdaLNBlock(self.hid, cfg.meanflow_temporal_heads) for _ in range(cfg.meanflow_layers)]
            )
            self.out_norm = nn.LayerNorm(self.hid)
            self.out_proj = nn.Linear(self.hid, self.n_mels)
        else:
            raise ValueError(f"Unsupported meanflow_head_type: {self.head_type}")

        # Zero-init final projection for stable early training
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _build_cond(
        self,
        h_k: torch.Tensor,
        z_emb: torch.Tensor,
        r: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        base_c = self.cond_proj(torch.cat([h_k, z_emb], dim=-1))
        r_e = self.r_embed(r)
        tau_e = self.tau_embed(tau)
        return self.time_fuse(torch.cat([base_c, r_e, tau_e], dim=-1))

    def predict_velocity(
        self,
        m_tau: torch.Tensor,
        r: torch.Tensor,
        tau: torch.Tensor,
        h_k: torch.Tensor,
        z_emb: torch.Tensor,
        lookback_mel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict average velocity u_theta(m_tau, r, tau; h_k, z_emb) -> [N, 8, 80]."""
        n = m_tau.size(0)
        cond = self._build_cond(h_k, z_emb, r, tau)  # [N, hid]

        if self.head_type == "mlp":
            x = self.in_proj(m_tau.reshape(n, self.patch_dim))
            for blk in self.blocks:
                x = blk(x, cond)
            u = self.out_proj(self.out_norm(x))
            return u.view(n, self.patch_frames, self.n_mels)

        # Temporal MeanFlow on [N, (lookback + 8), 80]
        if self.use_lookback:
            if lookback_mel is None:
                lookback_mel = m_tau.new_zeros((n, self.lookback_frames, self.n_mels))
            seq = torch.cat([lookback_mel, m_tau], dim=1)  # [N, lb+8, 80]
            roles = torch.cat(
                [
                    torch.zeros(self.lookback_frames, device=m_tau.device, dtype=torch.long),
                    torch.ones(self.patch_frames, device=m_tau.device, dtype=torch.long),
                ]
            )
            x = self.in_proj(seq) + self.pos_embed + self.role_embed(roles)[None, :, :]
        else:
            x = self.in_proj(m_tau) + self.pos_embed

        for blk in self.blocks:
            x = blk(x, cond)

        x_cur = x[:, -self.patch_frames :, :]  # Take only the 8 predicted sub-frames
        return self.out_proj(self.out_norm(x_cur))

    def compute_loss(
        self,
        h_k: torch.Tensor,
        z_emb: torch.Tensor,
        target_mel: torch.Tensor,
        activity_mask: Optional[torch.Tensor] = None,
        prev_mel: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute exact MeanFlow JVP loss (75% FM r==tau + 25% MeanFlow r<tau)
        plus optional low-noise spectral continuity loss, masked to active ticks.

        Args:
            h_k:           [B, K, d]
            z_emb:         [B, K, d]
            target_mel:    [B, K, 8, 80] (normalized ground-truth Mel patches)
            activity_mask: [B, K] bool/float (1 = speaking/active, 0 = silence)
            prev_mel:      [B, K, 8, 80] previous-tick Mel for lookback anchoring
        """
        bsz, seq_len = h_k.shape[:2]
        flat_n = bsz * seq_len

        h_flat = h_k.reshape(flat_n, -1)
        z_flat = z_emb.reshape(flat_n, -1)
        m0 = target_mel.reshape(flat_n, self.patch_frames, self.n_mels)

        if self.use_lookback:
            if prev_mel is not None:
                lb = prev_mel[:, :, -self.lookback_frames :, :].reshape(flat_n, self.lookback_frames, self.n_mels)
            else:
                shifted = torch.zeros_like(target_mel)
                if seq_len > 1:
                    shifted[:, 1:] = target_mel[:, :-1]
                lb = shifted[:, :, -self.lookback_frames :, :].reshape(flat_n, self.lookback_frames, self.n_mels)
        else:
            lb = None

        # Filter to active ticks so silent frames do not dominate MeanFlow capacity
        if activity_mask is not None:
            active_idx = activity_mask.reshape(flat_n) > 0.5
            if active_idx.sum() == 0:
                zero = h_k.new_tensor(0.0)
                return {"loss_mf": zero, "loss_spectral": zero}
            h_flat = h_flat[active_idx]
            z_flat = z_flat[active_idx]
            m0 = m0[active_idx]
            if lb is not None:
                lb = lb[active_idx]

        n_act = m0.size(0)
        device, dtype = m0.device, m0.dtype

        # Sample (r, tau) with logit-normal / uniform schedule: 75% r==tau, 25% r<tau
        t1 = torch.rand(n_act, device=device, dtype=dtype)
        t2 = torch.rand(n_act, device=device, dtype=dtype)
        r = torch.minimum(t1, t2)
        tau = torch.maximum(t1, t2)
        fm_mask = torch.rand(n_act, device=device) < self.cfg.meanflow_flow_ratio
        r = torch.where(fm_mask, tau, r)

        eps = torch.randn_like(m0)
        tau_view = tau[:, None, None]
        m_tau = (1.0 - tau_view) * m0 + tau_view * eps
        v = eps - m0  # Exact conditional instantaneous velocity d(m_tau)/d(tau)

        # Standard forward pass for u_pred (clean reverse-mode autograd graph)
        u_pred = self.predict_velocity(m_tau, r, tau, h_flat, z_flat, lookback_mel=lb)

        # Exact MeanFlow target u_tgt = sg(v - (tau - r) * du/dtau):
        # For r == tau (75% FM samples), (tau - r) == 0 so u_tgt == v without needing JVP.
        # For r < tau (25% MeanFlow samples), compute stop-grad JVP under torch.no_grad().
        u_tgt = v.detach().clone()
        mf_mask = ~fm_mask
        if mf_mask.any():
            m_mf = m_tau[mf_mask].detach()
            r_mf = r[mf_mask].detach()
            tau_mf = tau[mf_mask].detach()
            v_mf = v[mf_mask].detach()
            h_mf = h_flat[mf_mask].detach()
            z_mf = z_flat[mf_mask].detach()
            lb_mf = lb[mf_mask].detach() if lb is not None else None

            def fn(x_in: torch.Tensor, r_in: torch.Tensor, tau_in: torch.Tensor) -> torch.Tensor:
                return self.predict_velocity(x_in, r_in, tau_in, h_mf, z_mf, lookback_mel=lb_mf)

            with torch.no_grad():
                _, dudt = torch.func.jvp(
                    fn,
                    (m_mf, r_mf, tau_mf),
                    (v_mf, torch.zeros_like(r_mf), torch.ones_like(tau_mf)),
                )
            u_tgt[mf_mask] = (v_mf - (tau_mf - r_mf)[:, None, None] * dudt).detach()

        # Adaptive inverse-power weighting (stabilizes JVP gradient spikes)
        sq_err = (u_pred - u_tgt).pow(2).flatten(1).mean(dim=-1)
        weight = 1.0 / (sq_err.detach() + self.cfg.meanflow_adaptive_c).pow(self.cfg.meanflow_adaptive_p)
        loss_mf = (weight * sq_err).mean()

        # Low-noise spectral frame-delta continuity loss (strictly restricted to tau < 0.25)
        low_noise = tau < 0.25
        if low_noise.any():
            m_hat = m_tau[low_noise] - tau[low_noise, None, None] * u_pred[low_noise]
            m_ref = m0[low_noise]
            delta_hat = m_hat[:, 1:] - m_hat[:, :-1]
            delta_ref = m_ref[:, 1:] - m_ref[:, :-1]
            loss_spectral = F.l1_loss(delta_hat, delta_ref)
        else:
            loss_spectral = h_k.new_tensor(0.0)

        return {"loss_mf": loss_mf, "loss_spectral": loss_spectral}

    @torch.no_grad()
    def sample(
        self,
        h_k: torch.Tensor,
        z_emb: torch.Tensor,
        lookback_mel: Optional[torch.Tensor] = None,
        n_steps: int = 1,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One-step (default) or N-step MeanFlow sampling -> predicted Mel [B, 8, 80].

        For n_steps == 1: M_hat = eps - u_theta(eps, r=0, tau=1; h_k, E(z_k)).
        """
        assert h_k.ndim == 2 and z_emb.ndim == 2, f"Expected [B, d], got {tuple(h_k.shape)}"
        bsz = h_k.size(0)
        x = (
            noise
            if noise is not None
            else torch.randn(bsz, self.patch_frames, self.n_mels, device=h_k.device, dtype=h_k.dtype)
        )
        t_grid = torch.linspace(1.0, 0.0, n_steps + 1, device=h_k.device, dtype=h_k.dtype)
        for i in range(n_steps):
            tau_val = t_grid[i].expand(bsz)
            r_val = t_grid[i + 1].expand(bsz)
            u = self.predict_velocity(x, r_val, tau_val, h_k, z_emb, lookback_mel=lookback_mel)
            x = x - (tau_val - r_val)[:, None, None] * u
        return x
