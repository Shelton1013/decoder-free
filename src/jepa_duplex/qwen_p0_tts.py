"""P0-2 Codec-Free Streaming TTS on real Qwen2.5 / Qwen3 with 3 controlled generation heads:
  1. `vae`:         Single-Step Mel VAE + PostNet + Flux Loss (MELLE / Mel-LLM baseline)
  2. `mlp_mf`:      4-Layer Flat MLP One-Step MeanFlow directly on 800-dim (8x100) Mel
  3. `temporal_mf`: 4-Layer Temporal MeanFlow + 2-Frame Lookback Anchor + Seam Loss (main proposal)

All three share the exact same Qwen2.5 backbone (all-layer LoRA), 85.3 ms (8x100) Vocos-24kHz
Mel interface, Diffusion-Forcing history noise injection, and streaming KV-Cache synthesis loop.
"""

from __future__ import annotations

import copy
import math
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data_p0 import normalize_english_text
from .meanflow import AdaLNResBlock, SinusoidalTimeEmbed, TemporalAdaLNBlock
from .mel_ctc_ear import MelCTCEar
from .qwen_p0_asr import ASR_PROMPT, build_jepa_probe, resolve_lora_target_modules

_CTC_ALPHABET = " abcdefghijklmnopqrstuvwxyz'"
_CTC_CHAR2IDX = {c: idx + 1 for idx, c in enumerate(_CTC_ALPHABET)}
CTC_NUM_CLASSES = len(_CTC_ALPHABET) + 1  # 0 = <blank>, 1..28 = chars


def encode_ctc_chars(text: str) -> List[int]:
    norm = normalize_english_text(text)
    return [_CTC_CHAR2IDX[c] for c in norm if c in _CTC_CHAR2IDX]


def haar_coarse_mel(mel: torch.Tensor, kt: int = 2, kf: int = 4) -> torch.Tensor:
    """Zero-parameter 2D Haar wavelet LL-subband projection on [..., pf, 100] Mel patches.

    Strips high-frequency & fine-temporal detail coefficients from autoregressive
    history feedback (VoxMel principle) while preserving coarse prosody/formant envelope.
    """
    orig_shape = mel.shape
    pf, nm = orig_shape[-2], orig_shape[-1]
    kt_eff = kt if (pf >= kt and pf % kt == 0) else 1
    kf_eff = kf if (nm >= kf and nm % kf == 0) else 1
    if kt_eff == 1 and kf_eff == 1:
        return mel
    x = mel.reshape(-1, 1, pf, nm)
    coarse = F.avg_pool2d(x, kernel_size=(kt_eff, kf_eff), stride=(kt_eff, kf_eff))
    recon = coarse.repeat_interleave(kt_eff, dim=-2).repeat_interleave(kf_eff, dim=-1)
    return recon.reshape(orig_shape)


_G2P_WORD_RE = re.compile(r"[a-zA-Z']+|[.,!?;:-]")


class EnglishG2PConverter:
    """Cached English grapheme-to-phoneme front-end (`g2p_en` or `nltk` CMUdict fallback).

    Eliminates English spelling-to-pronunciation ambiguity (matching MELLE Sec 4.1) with
    O(1) dictionary lookup after first-seen word conversion.
    """

    def __init__(self) -> None:
        self._cache: Dict[str, str] = {}
        self._backend = "none"
        self._g2p_obj = None
        self._cmudict: Optional[Dict[str, List[List[str]]]] = None
        try:
            from g2p_en import G2p  # type: ignore[import-not-found]

            self._g2p_obj = G2p()
            self._backend = "g2p_en"
        except Exception:
            try:
                from nltk.corpus import cmudict  # type: ignore[import-not-found]

                self._cmudict = cmudict.dict()
                self._backend = "cmudict"
            except Exception:
                self._backend = "char_fallback"

    @property
    def backend(self) -> str:
        return self._backend

    def _word_to_arpabet(self, tok: str) -> str:
        if not tok or not tok[0].isalpha():
            return tok
        key = tok.lower()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if self._backend == "g2p_en" and self._g2p_obj is not None:
            phs = [p for p in self._g2p_obj(key) if p.strip()]
            out = " ".join(phs) if phs else key
        elif self._backend == "cmudict" and self._cmudict is not None:
            cand = self._cmudict.get(key)
            if cand:
                out = " ".join(cand[0])
            else:
                out = " ".join(list(key.upper()))
        else:
            out = " ".join(list(key.upper()))
        if len(self._cache) < 200_000:
            self._cache[key] = out
        return out

    def __call__(self, text: str) -> str:
        if not text.strip():
            return ""
        tokens = _G2P_WORD_RE.findall(text.strip())
        if not tokens:
            return text.strip()
        return " | ".join(self._word_to_arpabet(tok) for tok in tokens)


@dataclass
class QwenTTSConfig:
    model_path: str
    n_mels: int = 100
    patch_frames: int = 8  # r=8 (85.33ms, 11.72Hz) or r=2 (21.33ms, 46.88Hz exact Mel-LLM/MELLE)
    head_type: Literal["vae", "melle", "mlp_mf", "temporal_mf"] = "temporal_mf"
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    head_layers: int = 4
    head_hidden_dim: int = 512
    temporal_heads: int = 8
    lookback_frames: int = 2
    # MeanFlow training hyperparameters
    meanflow_flow_ratio: float = 0.75
    meanflow_adaptive_p: float = 0.5
    meanflow_adaptive_c: float = 1e-3
    # VAE baseline hyperparameters (legacy CVAE)
    vae_latent_dim: int = 128
    vae_kl_beta: float = 0.05
    # True MELLE / Mel-LLM Latent Sampling hyperparameters (arXiv:2407.08551 & 2606.10231)
    prenet_layers: int = 2
    prenet_dim: int = 512
    prenet_dropout: float = 0.0      # 0.5 for MELLE/Mel-LLM (active in BOTH train & AR inference)
    melle_mlp_dim: int = 256         # 3-layer tanh residual MLP dim 256 (Mel-LLM Sec 4.1)
    melle_postnet_layers: int = 5    # 5-layer Conv1D Post-Net kernel=5, ch=256 (MELLE Sec 4.2)
    melle_postnet_dim: int = 256
    melle_dropout: float = 0.5       # 0.5 output head dropout (Mel-LLM Sec 4.2)
    melle_kl_weight: float = 0.05    # lambda_KL = 0.05 (Mel-LLM Sec 4.2)
    melle_kl_warmup_steps: int = 400
    melle_flux_weight: float = 0.5   # lambda_flux = 0.5 (MELLE & Mel-LLM Sec 4.2)
    melle_stop_pos_weight: float = 50.0
    melle_icl_prob: float = 0.75     # 75% cross-sentence [Ref_Text+Text, Ref_Mel+Mel] + 25% single-utt
    lambda_asr: float = 0.0          # Joint Speech->Text alignment weight (replaces Phi-4-MM pre-init)
    # Autoregressive exposure-bias & anti-shortcut regularization
    prompt_order: Literal["text_first", "ref_first", "melle_icl"] = "text_first"
    sys_proj_type: Literal["auto", "mlp2", "prenet"] = "auto"
    use_g2p: bool = False
    stop_tail_ticks: int = 1
    sched_samp_prob: float = 0.0
    grad_checkpointing: bool = False
    ema_zero_base_copy: Optional[bool] = None
    ar_input_mode: Literal["full", "haar_coarse"] = "full"
    history_noise_std: float = 0.08
    history_span_mask_prob: float = 0.0
    history_span_min: int = 4
    history_span_max: int = 12
    history_full_mask_prob: float = 0.0
    text_drop_prob: float = 0.0
    spectral_tau_max: float = 0.25
    lambda_stop: float = 1.0
    lambda_spectral: float = 0.2
    # Optional training-only 46.88 Hz Character-CTC monotonic alignment head (deleted at inference)
    enable_ctc: bool = False
    ctc_upsample: int = 4
    lambda_ctc: float = 0.5
    # Round-3: Serial Frozen Mel-CTC Perceptual Ear on MeanFlow 1-step output (deleted at inference)
    mel_ctc_ear_ckpt: str = ""
    lambda_mel_ctc: float = 0.5
    use_learnable_mask_embed: bool = False
    lookback_drop_prob: float = 0.0
    # Optional training-only System-Side Clean-Target Causal JEPA (deleted at inference)
    enable_jepa: bool = False
    jepa_predictor_mode: Literal["mlp", "upper_llm", "mid_linear", "upper_mlp"] = "mlp"
    jepa_layer: int = 16
    jepa_horizons: Tuple[int, ...] = (0, 1, 2, 3)  # Clean k, k+1, k+2, k+3 (+85..+341 ms ahead of input k-1)
    jepa_predictor_dim: int = 512
    jepa_predictor_layers: int = 2
    jepa_ema_decay: float = 0.996
    lambda_jepa: float = 0.2
    jepa_warmup_steps: int = 200
    # Unified Single-Checkpoint Dual-Task (Mode 2: Merge Stage-A ASR LoRA -> Base + Fresh Shared LoRA_2)
    init_asr_lora_ckpt: str = ""
    merge_asr_lora_init: bool = False
    merge_asr_lora_alpha: int = 0
    asr_loss_verbatim: bool = False
    dtype: str = "bfloat16"

    @property
    def patch_dim(self) -> int:
        return self.patch_frames * self.n_mels


class SingleStepMelVAEHead(nn.Module):
    """MELLE / Mel-LLM style Single-Step Mel VAE + 1D Conv PostNet + SpecFlux baseline."""

    def __init__(self, llm_dim: int, cfg: QwenTTSConfig):
        super().__init__()
        self.cfg = cfg
        pdim = cfg.patch_dim
        hdim = cfg.head_hidden_dim
        zdim = cfg.vae_latent_dim

        self.prior_net = nn.Sequential(
            nn.LayerNorm(llm_dim),
            nn.Linear(llm_dim, hdim),
            nn.SiLU(),
            nn.Linear(hdim, zdim * 2),
        )
        self.post_net_enc = nn.Sequential(
            nn.Linear(llm_dim + pdim, hdim),
            nn.SiLU(),
            nn.LayerNorm(hdim),
            nn.Linear(hdim, zdim * 2),
        )
        self.decoder = nn.Sequential(
            nn.Linear(llm_dim + zdim, hdim),
            nn.SiLU(),
            nn.LayerNorm(hdim),
            nn.Linear(hdim, hdim),
            nn.SiLU(),
            nn.Linear(hdim, pdim),
        )
        # PostNet refines intra-tick Mel sharpness across the 8 sub-frames
        self.postnet = nn.Sequential(
            nn.Conv1d(cfg.n_mels, 256, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(256, cfg.n_mels, kernel_size=3, padding=1),
        )

    def _decode(self, h: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = h.size(0)
        coarse = self.decoder(torch.cat([h, z], dim=-1)).view(n, self.cfg.patch_frames, self.cfg.n_mels)
        res = self.postnet(coarse.transpose(1, 2)).transpose(1, 2)
        return coarse, coarse + res

    def compute_loss(
        self,
        h_flat: torch.Tensor,       # [N, d]
        m_target: torch.Tensor,     # [N, 8, 100]
        lookback_has_prev: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        n = m_target.size(0)
        m_flat = m_target.reshape(n, -1)

        mu_p, lv_p = self.prior_net(h_flat).chunk(2, dim=-1)
        lv_p = lv_p.clamp(-6.0, 4.0)
        mu_q, lv_q = self.post_net_enc(torch.cat([h_flat, m_flat], dim=-1)).chunk(2, dim=-1)
        lv_q = lv_q.clamp(-6.0, 4.0)

        std_q = torch.exp(0.5 * lv_q)
        z = mu_q + std_q * torch.randn_like(std_q)
        coarse, refined = self._decode(h_flat, z)

        loss_recon = F.l1_loss(coarse, m_target) + F.l1_loss(refined, m_target) + 0.5 * F.mse_loss(refined, m_target)
        # Analytic KL(N(mu_q, var_q) || N(mu_p, var_p))
        var_q, var_p = torch.exp(lv_q), torch.exp(lv_p)
        kl = 0.5 * (lv_p - lv_q + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0).mean()

        # Intra-tick frame-delta spectral flux + true cross-tick predicted seam continuity
        d_hat = refined[:, 1:] - refined[:, :-1]
        d_ref = m_target[:, 1:] - m_target[:, :-1]
        loss_spec = F.l1_loss(d_hat, d_ref)
        if lookback_has_prev is not None and n > 1:
            pair_mask = lookback_has_prev[1:]
            if pair_mask.any():
                delta_pred = refined[1:][pair_mask, 0] - refined[:-1][pair_mask, -1].detach()
                delta_true = m_target[1:][pair_mask, 0] - m_target[:-1][pair_mask, -1]
                loss_spec = loss_spec + F.l1_loss(delta_pred, delta_true)

        loss_main = loss_recon + self.cfg.vae_kl_beta * kl
        return {"loss_speech": loss_main, "loss_spectral": loss_spec, "loss_kl": kl.detach()}

    @torch.no_grad()
    def sample(
        self,
        h_k: torch.Tensor,
        lookback_mel: Optional[torch.Tensor] = None,
        n_steps: int = 1,
        temp: float = 0.8,
    ) -> torch.Tensor:
        del lookback_mel, n_steps
        mu_p, lv_p = self.prior_net(h_k).chunk(2, dim=-1)
        std_p = torch.exp(0.5 * lv_p.clamp(-6.0, 4.0))
        z = mu_p + temp * std_p * torch.randn_like(std_p)
        _, refined = self._decode(h_k, z)
        return refined


class MelPreNet(nn.Module):
    """MELLE / Tacotron-2 style 3-layer MLP Pre-Net with optional inference-active 0.5 dropout."""

    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, num_layers: int = 3, dropout: float = 0.5):
        super().__init__()
        self.dropout = float(dropout)
        layers: List[nn.Module] = []
        d_prev = in_dim
        for _ in range(max(1, num_layers - 1)):
            layers.append(nn.Linear(d_prev, hid_dim))
            d_prev = hid_dim
        self.hidden_fcs = nn.ModuleList(layers)
        self.out_fc = nn.Linear(d_prev, out_dim)

    def forward(self, x: torch.Tensor, apply_dropout: bool = True) -> torch.Tensor:
        h = x
        use_drop = apply_dropout and self.dropout > 0.0
        for fc in self.hidden_fcs:
            h = F.relu(fc(h))
            if use_drop:
                # Verbatim MELLE Sec 4.2 & Mel-LLM Sec 5.3: 0.5 dropout enabled in BOTH train & AR inference
                h = F.dropout(h, p=self.dropout, training=True)
        return self.out_fc(h)


class TrueMELLEHead(nn.Module):
    """Exact MELLE (arXiv:2407.08551) & Mel-LLM (arXiv:2606.10231 Sec 3.3) Latent Sampling Head.

    Key differences vs CVAE:
      1. NO target-leaking posterior network q(z | M_k): (mu, log_var) come 100% from LLM hidden h_k!
      2. Mel-dimensional latent z = mu + sigma * eps, followed by 3-layer tanh Residual MLP:
           m_coarse = z + MLP_res(z)   (dim 256, dropout 0.5)
      3. Whole-sequence 5-layer Conv1D Post-Net (kernel_size=5, channels=256) across full utterance:
           m_final = m_coarse + PostNet(m_coarse)
      4. 4-term MELLE objective: L_reg(L1+L2 on coarse & final) + lambda_KL * KL(N(mu,sigma^2)||N(y,I))
         + lambda_flux * (-||mu_t - y_{t-1}||_1) + L_stop.
    """

    def __init__(self, llm_dim: int, cfg: QwenTTSConfig):
        super().__init__()
        self.cfg = cfg
        pdim = cfg.patch_dim
        mdim = cfg.melle_mlp_dim

        self.in_norm = nn.LayerNorm(llm_dim)
        self.latent_proj = nn.Linear(llm_dim, pdim * 2)
        with torch.no_grad():
            self.latent_proj.bias[pdim:].fill_(-2.0)

        self.res_fc1 = nn.Linear(pdim, mdim)
        self.res_fc2 = nn.Linear(mdim, mdim)
        self.res_fc3 = nn.Linear(mdim, pdim)
        self.res_drop = nn.Dropout(cfg.melle_dropout)
        nn.init.normal_(self.res_fc3.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.res_fc3.bias)

        p_ch = cfg.melle_postnet_dim
        n_post = max(2, cfg.melle_postnet_layers)
        convs: List[nn.Module] = []
        norms: List[nn.Module] = []
        for idx in range(n_post - 1):
            c_in = cfg.n_mels if idx == 0 else p_ch
            convs.append(nn.Conv1d(c_in, p_ch, kernel_size=5, padding=2))
            norms.append(nn.LayerNorm(p_ch))
        self.post_convs = nn.ModuleList(convs)
        self.post_norms = nn.ModuleList(norms)
        self.post_drop = nn.Dropout(cfg.melle_dropout)
        self.post_out = nn.Conv1d(p_ch, cfg.n_mels, kernel_size=5, padding=2)
        nn.init.zeros_(self.post_out.weight)
        nn.init.zeros_(self.post_out.bias)

    def _mlp_res(self, z: torch.Tensor) -> torch.Tensor:
        h = self.res_drop(torch.tanh(self.res_fc1(z)))
        h = self.res_drop(torch.tanh(self.res_fc2(h)))
        return self.res_fc3(h)

    def apply_postnet_padded(self, m_coarse: torch.Tensor, tick_lens: List[int]) -> torch.Tensor:
        """Apply 5-layer Conv1D Post-Net across full utterance frames [B, max_K, pf, n_mels] with mask."""
        bsz, max_k, pf, nm = m_coarse.shape
        t_frames = max_k * pf
        x_in = m_coarse.reshape(bsz, t_frames, nm).transpose(1, 2)  # [B, nm, T]
        fmask = torch.zeros((bsz, 1, t_frames), device=m_coarse.device, dtype=m_coarse.dtype)
        for i, kl in enumerate(tick_lens):
            fmask[i, :, : kl * pf] = 1.0

        h = x_in * fmask
        for conv, ln in zip(self.post_convs, self.post_norms):
            c_out = conv(h)
            c_norm = ln(c_out.transpose(1, 2)).transpose(1, 2)
            h = self.post_drop(torch.tanh(c_norm)) * fmask
        res = (self.post_out(h) * fmask).transpose(1, 2).reshape(bsz, max_k, pf, nm)
        return m_coarse + res

    @torch.no_grad()
    def apply_postnet_single(self, m_coarse_1d: torch.Tensor) -> torch.Tensor:
        """Apply Post-Net after AR loop finishes on [K, pf, n_mels] -> [K, pf, n_mels]."""
        if m_coarse_1d.size(0) == 0:
            return m_coarse_1d
        return self.apply_postnet_padded(m_coarse_1d.unsqueeze(0), [int(m_coarse_1d.size(0))])[0]

    def compute_utterance_loss(
        self,
        h_list: List[torch.Tensor],
        m_list: List[torch.Tensor],
        kl_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Exact MELLE / Mel-LLM loss over a batch of variable-length utterances."""
        bsz = len(h_list)
        klens = [int(h.size(0)) for h in h_list]
        max_k = max(klens)
        pf, nm, pdim = self.cfg.patch_frames, self.cfg.n_mels, self.cfg.patch_dim

        h_flat = torch.cat(h_list, dim=0)            # [N_act, d]
        y_flat_3d = torch.cat(m_list, dim=0)         # [N_act, pf, nm]
        y_flat = y_flat_3d.reshape(-1, pdim)         # [N_act, pdim]

        mu, log_var = self.latent_proj(self.in_norm(h_flat)).chunk(2, dim=-1)
        log_var = log_var.clamp(-7.0, 2.0)
        sigma = torch.exp(0.5 * log_var)
        z = mu + sigma * torch.randn_like(sigma)
        coarse_flat = (z + self._mlp_res(z)).view(-1, pf, nm)
        mu_3d_flat = mu.view(-1, pf, nm)

        coarse_pad = coarse_flat.new_zeros((bsz, max_k, pf, nm))
        cur = 0
        for i, kl in enumerate(klens):
            coarse_pad[i, :kl] = coarse_flat[cur : cur + kl]
            cur += kl
        final_pad = self.apply_postnet_padded(coarse_pad, klens)
        final_flat = torch.cat([final_pad[i, :kl] for i, kl in enumerate(klens)], dim=0)

        loss_reg = (
            F.l1_loss(coarse_flat, y_flat_3d)
            + F.mse_loss(coarse_flat, y_flat_3d)
            + F.l1_loss(final_flat, y_flat_3d)
            + F.mse_loss(final_flat, y_flat_3d)
            + 0.5 * F.l1_loss(mu_3d_flat, y_flat_3d)
        )

        kl_raw = 0.5 * (sigma.pow(2) + (mu - y_flat).pow(2) - 1.0 - log_var).mean()

        flux_terms: List[torch.Tensor] = []
        cur = 0
        for i, kl in enumerate(klens):
            if kl > 1:
                mu_i = mu_3d_flat[cur + 1 : cur + kl]
                y_prev = y_flat_3d[cur : cur + kl - 1]
                y_cur = y_flat_3d[cur + 1 : cur + kl]
                f_pred = (mu_i - y_prev).abs().mean(dim=(-1, -2))
                f_true = (y_cur - y_prev).abs().mean(dim=(-1, -2))
                f_cap = torch.minimum(f_pred, (1.25 * f_true + 0.15).detach())
                flux_terms.append(f_cap)
            cur += kl
        if flux_terms:
            loss_flux = -torch.cat(flux_terms, dim=0).mean()
        else:
            loss_flux = loss_reg.new_tensor(0.0)

        eff_kl = self.cfg.melle_kl_weight * kl_scale
        loss_main = loss_reg + eff_kl * kl_raw + self.cfg.melle_flux_weight * loss_flux
        return {
            "loss_speech": loss_main,
            "loss_reg": loss_reg.detach(),
            "loss_flux": loss_flux.detach(),
            "loss_spectral": loss_flux.detach(),
            "loss_kl": kl_raw.detach(),
        }

    @torch.no_grad()
    def sample_step(self, h_k: torch.Tensor, temp: float = 0.8) -> torch.Tensor:
        """Single AR step [B, d] -> coarse Mel [B, pf, n_mels] (Post-Net runs after AR finishes)."""
        mu, log_var = self.latent_proj(self.in_norm(h_k)).chunk(2, dim=-1)
        sigma = torch.exp(0.5 * log_var.clamp(-7.0, 2.0))
        z = mu if temp <= 0.0 else (mu + temp * sigma * torch.randn_like(sigma))
        return (z + self._mlp_res(z)).view(h_k.size(0), self.cfg.patch_frames, self.cfg.n_mels)

    @torch.no_grad()
    def sample(
        self,
        h_k: torch.Tensor,
        lookback_mel: Optional[torch.Tensor] = None,
        n_steps: int = 1,
        temp: float = 0.8,
        apply_postnet: Optional[bool] = None,
    ) -> torch.Tensor:
        del lookback_mel, n_steps
        coarse = self.sample_step(h_k, temp=temp)
        do_post = (h_k.size(0) > 1) if apply_postnet is None else apply_postnet
        if do_post:
            return self.apply_postnet_single(coarse)
        return coarse


class TTSMeanFlowHead(nn.Module):
    """One-Step MeanFlow head in 8x100 Mel space supporting both `mlp_mf` and `temporal_mf`."""

    def __init__(self, llm_dim: int, cfg: QwenTTSConfig):
        super().__init__()
        self.cfg = cfg
        self.is_temporal = cfg.head_type == "temporal_mf"
        self.patch_frames = cfg.patch_frames
        self.n_mels = cfg.n_mels
        self.patch_dim = cfg.patch_dim
        self.hid = cfg.head_hidden_dim
        self.lookback_frames = cfg.lookback_frames if self.is_temporal else 0

        self.cond_proj = nn.Sequential(
            nn.LayerNorm(llm_dim),
            nn.Linear(llm_dim, self.hid),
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

        if not self.is_temporal:
            self.in_proj = nn.Linear(self.patch_dim, self.hid)
            self.blocks = nn.ModuleList([AdaLNResBlock(self.hid) for _ in range(cfg.head_layers)])
            self.out_norm = nn.LayerNorm(self.hid)
            self.out_proj = nn.Linear(self.hid, self.patch_dim)
        else:
            total_frames = self.lookback_frames + self.patch_frames
            self.in_proj = nn.Linear(self.n_mels, self.hid)
            self.pos_embed = nn.Parameter(torch.randn(1, total_frames, self.hid) * 0.02)
            self.role_embed = nn.Embedding(2, self.hid)
            self.blocks = nn.ModuleList(
                [TemporalAdaLNBlock(self.hid, cfg.temporal_heads) for _ in range(cfg.head_layers)]
            )
            self.out_norm = nn.LayerNorm(self.hid)
            self.out_proj = nn.Linear(self.hid, self.n_mels)

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def predict_velocity(
        self,
        m_tau: torch.Tensor,
        r: torch.Tensor,
        tau: torch.Tensor,
        h_k: torch.Tensor,
        lookback_mel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n = m_tau.size(0)
        base_c = self.cond_proj(h_k)
        cond = self.time_fuse(torch.cat([base_c, self.r_embed(r), self.tau_embed(tau)], dim=-1))

        if not self.is_temporal:
            x = self.in_proj(m_tau.reshape(n, self.patch_dim))
            for blk in self.blocks:
                x = blk(x, cond)
            return self.out_proj(self.out_norm(x)).view(n, self.patch_frames, self.n_mels)

        if lookback_mel is None:
            lookback_mel = m_tau.new_zeros((n, self.lookback_frames, self.n_mels))
        seq = torch.cat([lookback_mel, m_tau], dim=1)
        roles = torch.cat(
            [
                torch.zeros(self.lookback_frames, device=m_tau.device, dtype=torch.long),
                torch.ones(self.patch_frames, device=m_tau.device, dtype=torch.long),
            ]
        )
        x = self.in_proj(seq) + self.pos_embed + self.role_embed(roles)[None, :, :]
        for blk in self.blocks:
            x = blk(x, cond)
        return self.out_proj(self.out_norm(x[:, -self.patch_frames :, :]))

    def compute_loss(
        self,
        h_flat: torch.Tensor,
        m_target: torch.Tensor,
        lookback_mel: Optional[torch.Tensor] = None,
        lookback_has_prev: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        n = m_target.size(0)
        device, dtype = m_target.device, m_target.dtype

        t1 = torch.rand(n, device=device, dtype=dtype)
        t2 = torch.rand(n, device=device, dtype=dtype)
        r = torch.minimum(t1, t2)
        tau = torch.maximum(t1, t2)
        fm_mask = torch.rand(n, device=device) < self.cfg.meanflow_flow_ratio
        r = torch.where(fm_mask, tau, r)

        eps = torch.randn_like(m_target)
        m_tau = (1.0 - tau[:, None, None]) * m_target + tau[:, None, None] * eps
        v = eps - m_target

        u_pred = self.predict_velocity(m_tau, r, tau, h_flat, lookback_mel=lookback_mel)

        u_tgt = v.detach().clone()
        mf_mask = ~fm_mask
        if mf_mask.any():
            m_mf = m_tau[mf_mask].detach()
            r_mf = r[mf_mask].detach()
            tau_mf = tau[mf_mask].detach()
            v_mf = v[mf_mask].detach()
            h_mf = h_flat[mf_mask].detach()
            lb_mf = lookback_mel[mf_mask].detach() if lookback_mel is not None else None

            def fn(x_in: torch.Tensor, r_in: torch.Tensor, tau_in: torch.Tensor) -> torch.Tensor:
                return self.predict_velocity(x_in, r_in, tau_in, h_mf, lookback_mel=lb_mf)

            with torch.no_grad():
                _, dudt = torch.func.jvp(
                    fn,
                    (m_mf, r_mf, tau_mf),
                    (v_mf, torch.zeros_like(r_mf), torch.ones_like(tau_mf)),
                )
            u_tgt[mf_mask] = (v_mf - (tau_mf - r_mf)[:, None, None] * dudt).detach()

        sq_err = (u_pred - u_tgt).pow(2).flatten(1).mean(dim=-1)
        weight = 1.0 / (sq_err.detach() + self.cfg.meanflow_adaptive_c).pow(self.cfg.meanflow_adaptive_p)
        loss_mf = (weight * sq_err).mean()

        # Low-noise FM-only (r == tau & tau < spectral_tau_max) clean Mel estimate:
        # Avoids applying x_0 = x_tau - tau * u to off-diagonal MeanFlow intervals (0 < r < tau).
        spec_mask = (tau < self.cfg.spectral_tau_max) & fm_mask
        m_hat_all = m_tau - tau[:, None, None] * u_pred
        if spec_mask.any():
            m_hat_low = m_hat_all[spec_mask]
            m_ref_low = m_target[spec_mask]
            loss_spec = F.l1_loss(m_hat_low[:, 1:] - m_hat_low[:, :-1], m_ref_low[:, 1:] - m_ref_low[:, :-1])
            if self.is_temporal and lookback_has_prev is not None and n > 1:
                # Strictly same-utterance adjacent ticks (k-1, k) where BOTH ticks are valid low-noise FM predictions
                pair_mask = lookback_has_prev[1:] & spec_mask[1:] & spec_mask[:-1]
                if pair_mask.any():
                    delta_pred = m_hat_all[1:][pair_mask, 0] - m_hat_all[:-1][pair_mask, -1].detach()
                    delta_true = m_target[1:][pair_mask, 0] - m_target[:-1][pair_mask, -1]
                    loss_spec = loss_spec + F.l1_loss(delta_pred, delta_true)
        else:
            loss_spec = m_target.new_tensor(0.0)

        return {"loss_speech": loss_mf, "loss_spectral": loss_spec, "loss_kl": m_target.new_tensor(0.0)}

    @torch.no_grad()
    def sample(
        self,
        h_k: torch.Tensor,
        lookback_mel: Optional[torch.Tensor] = None,
        n_steps: int = 1,
        temp: float = 1.0,
        h_uncond: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        bsz = h_k.size(0)
        x = torch.randn(bsz, self.patch_frames, self.n_mels, device=h_k.device, dtype=h_k.dtype) * temp
        t_grid = torch.linspace(1.0, 0.0, n_steps + 1, device=h_k.device, dtype=h_k.dtype)
        use_cfg = h_uncond is not None and abs(cfg_scale - 1.0) > 1e-4
        for i in range(n_steps):
            tau_v = t_grid[i].expand(bsz)
            r_v = t_grid[i + 1].expand(bsz)
            u_c = self.predict_velocity(x, r_v, tau_v, h_k, lookback_mel=lookback_mel)
            if use_cfg and h_uncond is not None:
                u_u = self.predict_velocity(x, r_v, tau_v, h_uncond, lookback_mel=lookback_mel)
                u = u_u + cfg_scale * (u_c - u_u)
            else:
                u = u_c
            x = x - (tau_v - r_v)[:, None, None] * u
        return x


class QwenCodecFreeTTSModel(nn.Module):
    """Streaming Autoregressive Codec-Free TTS built on Qwen2.5 + 8x100 Mel Head."""

    def __init__(self, cfg: QwenTTSConfig):
        super().__init__()
        self.cfg = cfg
        torch_dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        base_llm = AutoModelForCausalLM.from_pretrained(
            cfg.model_path,
            dtype=torch_dtype,
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
        base_llm.config.use_cache = False
        self.hidden_dim = int(base_llm.config.hidden_size)

        total_base_params = sum(p.numel() for p in base_llm.parameters())
        for p in base_llm.parameters():
            p.requires_grad = False

        self._lora_targets = resolve_lora_target_modules(base_llm)
        mtype = str(getattr(base_llm.config, "model_type", "")).lower()
        is_moe_backbone = int(getattr(base_llm.config, "num_experts", 0) or 0) > 1 or "moe" in mtype
        self._use_peft_ema_adapter = (
            bool(cfg.ema_zero_base_copy)
            if cfg.ema_zero_base_copy is not None
            else (is_moe_backbone or total_base_params >= 2_500_000_000)
        )

        # Mode-2 Unified Dual-Task Init: Permanently fuse Stage-A ASR LoRA into frozen base_llm
        # (`W_1 = W_0 + B_asr @ A_asr`) BEFORE attaching fresh zero-initialized Stage-B shared LoRA_2!
        self._asr_lora_already_merged: bool = False
        self._merged_asr_lora_tensors: int = 0
        self._last_asr_init_proj_tensors: int = 0
        pending_asr_state: Optional[Dict[str, torch.Tensor]] = None
        if cfg.merge_asr_lora_init and cfg.init_asr_lora_ckpt:
            raw_asr = torch.load(cfg.init_asr_lora_ckpt, map_location="cpu")
            st_asr = raw_asr["weights"] if isinstance(raw_asr, dict) and "weights" in raw_asr else raw_asr
            stage_a_lora: Dict[str, torch.Tensor] = {}
            r_stage_a = 0
            for k, v in st_asr.items():
                if ("lora_" in k) and (not k.startswith("ema_")) and (".ema." not in k):
                    sub_k = k[len("llm.") :] if k.startswith("llm.") else k
                    stage_a_lora[sub_k] = v
                    if r_stage_a == 0 and "lora_A" in sub_k and v.ndim == 2:
                        r_stage_a = int(v.shape[0])
            if not stage_a_lora or r_stage_a <= 0:
                raise RuntimeError(f"No valid Stage-A LoRA tensors found in {cfg.init_asr_lora_ckpt}")
            alpha_stage_a = cfg.merge_asr_lora_alpha if cfg.merge_asr_lora_alpha > 0 else (2 * r_stage_a)
            stage_a_cfg = LoraConfig(
                r=r_stage_a,
                lora_alpha=alpha_stage_a,
                lora_dropout=0.0,
                bias="none",
                target_modules=self._lora_targets,
            )
            peft_stage_a = get_peft_model(base_llm, stage_a_cfg)
            peft_sd_keys = set(peft_stage_a.state_dict().keys())
            missing_stage_a = [k for k in stage_a_lora if k not in peft_sd_keys]
            if missing_stage_a:
                raise RuntimeError(f"Stage-A LoRA key mismatch during merge: {missing_stage_a[:5]}")
            _, unexp_a = peft_stage_a.load_state_dict(stage_a_lora, strict=False)
            if unexp_a:
                raise RuntimeError(f"Unexpected Stage-A LoRA keys during merge: {unexp_a[:5]}")
            base_llm = peft_stage_a.merge_and_unload()
            for p in base_llm.parameters():
                p.requires_grad = False
            self._asr_lora_already_merged = True
            self._merged_asr_lora_tensors = len(stage_a_lora)
            pending_asr_state = st_asr

        lora_cfg = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            target_modules=self._lora_targets,
        )
        self.llm = get_peft_model(base_llm, lora_cfg)
        if cfg.grad_checkpointing:
            self.llm.enable_input_require_grads()
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self._g2p: Optional[EnglishG2PConverter] = EnglishG2PConverter() if cfg.use_g2p else None

        inner = self._inner_transformer()
        embed_rms = float(inner.embed_tokens.weight.detach().float().pow(2).mean().sqrt().item())
        self.min_audio_scale = max(embed_rms, 0.03)

        # Strictly frame-wise MLP acoustic input Pre-Net:
        # `mlp2` matches `QwenEncoderFreeModel.audio_proj` 1:1 for zero-mismatch unified ASR->TTS transfer!
        use_prenet = (
            cfg.sys_proj_type == "prenet"
            or (
                cfg.sys_proj_type == "auto"
                and (cfg.head_type == "melle" or cfg.prenet_dropout > 0.0 or cfg.prenet_layers > 2)
            )
        )
        if use_prenet:
            self.sys_proj: nn.Module = MelPreNet(
                in_dim=cfg.patch_dim,
                hid_dim=cfg.prenet_dim,
                out_dim=self.hidden_dim,
                num_layers=max(3 if cfg.head_type == "melle" else 2, cfg.prenet_layers),
                dropout=cfg.prenet_dropout,
            )
        else:
            self.sys_proj = nn.Sequential(
                nn.Linear(cfg.patch_dim, self.hidden_dim * 2),
                nn.GELU(),
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            )
        self.sys_norm = nn.LayerNorm(self.hidden_dim)
        self.sys_scale = nn.Parameter(torch.tensor(self.min_audio_scale * 1.5, dtype=torch.float32))
        if pending_asr_state is not None:
            own_sd = self.state_dict()
            proj_load: Dict[str, torch.Tensor] = {}
            for k, v in pending_asr_state.items():
                if k.startswith("audio_proj."):
                    dst = "sys_proj." + k[len("audio_proj.") :]
                elif k.startswith("audio_norm."):
                    dst = "sys_norm." + k[len("audio_norm.") :]
                elif k == "audio_scale":
                    dst = "sys_scale"
                else:
                    continue
                if dst in own_sd and own_sd[dst].shape == v.shape:
                    proj_load[dst] = v
            if proj_load:
                self.load_state_dict(proj_load, strict=False)
                self._last_asr_init_proj_tensors = len(proj_load)
            pending_asr_state = None
        self.bos_audio_embed = nn.Parameter(torch.randn(1, self.hidden_dim) * self.min_audio_scale)
        self.mask_audio_embed: Optional[nn.Parameter] = (
            nn.Parameter(torch.randn(1, self.hidden_dim) * self.min_audio_scale)
            if cfg.use_learnable_mask_embed
            else None
        )

        # Stop / Speech Activity end-of-utterance head
        self.stop_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

        # M4 Generation Head (always kept in float32 for clean JVP / VAE / MELLE stability)
        if cfg.head_type == "vae":
            self.speech_head: nn.Module = SingleStepMelVAEHead(self.hidden_dim, cfg)
        elif cfg.head_type == "melle":
            self.speech_head = TrueMELLEHead(self.hidden_dim, cfg)
        elif cfg.head_type in ("mlp_mf", "temporal_mf"):
            self.speech_head = TTSMeanFlowHead(self.hidden_dim, cfg)
        else:
            raise ValueError(f"Unsupported head_type: {cfg.head_type}")

        # Optional Training-Only Character-CTC Monotonic Alignment Head (0 overhead at inference)
        self.ctc_head: Optional[nn.Module] = None
        if cfg.enable_ctc:
            self.ctc_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, 512),
                nn.GELU(),
                nn.Linear(512, cfg.ctc_upsample * CTC_NUM_CLASSES),
            )

        # Optional Frozen Serial Mel-CTC Perceptual Ear on MeanFlow 1-step Mel (0 overhead at inference)
        self.mel_ctc_ear: Optional[MelCTCEar] = None
        if cfg.mel_ctc_ear_ckpt:
            self.mel_ctc_ear = MelCTCEar(n_mels=cfg.n_mels, hidden_dim=256, num_classes=CTC_NUM_CLASSES, dropout=0.0)
            self.mel_ctc_ear.load_state_dict(torch.load(cfg.mel_ctc_ear_ckpt, map_location="cpu"))
            self.mel_ctc_ear.eval()
            for p in self.mel_ctc_ear.parameters():
                p.requires_grad = False

        # Optional Training-Only System-Side Clean-Target Causal JEPA (0 overhead at inference)
        self.num_layers = int(base_llm.config.num_hidden_layers)
        self.jepa_layer = cfg.jepa_layer if cfg.jepa_layer > 0 else max(1, round(self.num_layers * 2 / 3))
        self._captured_h_mid: Optional[torch.Tensor] = None
        self._capture_mid: bool = False
        self.jepa_predictor: Optional[nn.Module] = None
        self.ema_sys_proj: Optional[nn.Module] = None
        self.ema_sys_norm: Optional[nn.LayerNorm] = None
        self.ema_sys_scale: Optional[nn.Parameter] = None
        self.ema_shallow_layers: Optional[nn.ModuleList] = None
        self._online_lora_params: List[nn.Parameter] = []
        self._ema_lora_params: List[nn.Parameter] = []
        self._ema_pairs: List[Tuple[nn.Parameter, nn.Parameter]] = []

        self._jepa_from_top = False
        if cfg.enable_jepa:
            if not cfg.jepa_horizons or any(d < 0 for d in cfg.jepa_horizons):
                raise ValueError("TTS JEPA requires nonnegative horizons on shifted inputs")
            self._jepa_from_top, self.jepa_predictor = build_jepa_probe(
                cfg, self.hidden_dim, self.jepa_layer, self.num_layers
            )
            # IMPORTANT (P0-1): Deepcopy shallow layers BEFORE registering forward hook so
            # copy.deepcopy(inner.layers[jepa_layer-1]) never clones `self` via bound hook!
            self._init_jepa_ema_teacher()
            if not self._jepa_from_top:
                inner.layers[self.jepa_layer - 1].register_forward_hook(self._hook_h_mid)

    def _hook_h_mid(self, _module: nn.Module, _inp: tuple, out: object) -> None:
        if self._capture_mid:
            self._captured_h_mid = out[0] if isinstance(out, tuple) else out  # type: ignore[assignment]

    def _init_jepa_ema_teacher(self) -> None:
        """Stop-gradient shadow copy of (sys_proj, sys_norm, sys_scale, L0..L_{jepa_layer-1})."""
        inner = self._inner_transformer()
        self.ema_sys_proj = copy.deepcopy(self.sys_proj)
        self.ema_sys_norm = copy.deepcopy(self.sys_norm)
        self.ema_sys_scale = nn.Parameter(self.sys_scale.detach().clone(), requires_grad=False)
        for mod in (self.ema_sys_proj, self.ema_sys_norm):
            for p in mod.parameters():
                p.requires_grad = False

        self._ema_pairs = [(self.ema_sys_scale, self.sys_scale)]
        for ema_mod, onl_mod in ((self.ema_sys_proj, self.sys_proj), (self.ema_sys_norm, self.sys_norm)):
            for pe, po in zip(ema_mod.parameters(), onl_mod.parameters()):
                self._ema_pairs.append((pe, po))

        if self._use_peft_ema_adapter:
            ema_lora_cfg = LoraConfig(
                r=self.cfg.lora_rank,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=self._lora_targets,
                layers_to_transform=list(range(self.jepa_layer)),
            )
            self.llm.add_adapter("ema", ema_lora_cfg)
            self.llm.set_adapter("default")
            param_dict = dict(self.llm.named_parameters())
            self._online_lora_params = []
            self._ema_lora_params = []
            for name, p in param_dict.items():
                if ".ema." in name:
                    p.requires_grad = False
                    self._ema_lora_params.append(p)
                    onl_name = name.replace(".ema.", ".default.")
                    if onl_name in param_dict:
                        po = param_dict[onl_name]
                        p.data.copy_(po.data)
                        self._ema_pairs.append((p, po))
                elif ".default." in name:
                    p.requires_grad = True
                    self._online_lora_params.append(p)
            self.ema_shallow_layers = None
            return

        self.ema_shallow_layers = nn.ModuleList(
            [copy.deepcopy(inner.layers[i]) for i in range(self.jepa_layer)]
        )
        for p in self.ema_shallow_layers.parameters():
            p.requires_grad = False
        for i in range(self.jepa_layer):
            for (_, pe), (_, po) in zip(
                self.ema_shallow_layers[i].named_parameters(),
                inner.layers[i].named_parameters(),
            ):
                if po.requires_grad:
                    self._ema_pairs.append((pe, po))

    @torch.no_grad()
    def update_jepa_ema(self, decay: Optional[float] = None) -> None:
        if not self.cfg.enable_jepa or not self._ema_pairs:
            return
        tau = self.cfg.jepa_ema_decay if decay is None else decay
        for pe, po in self._ema_pairs:
            pe.data.mul_(tau).add_(po.data.to(pe.dtype), alpha=1.0 - tau)

    @torch.no_grad()
    def encode_clean_ema_target(self, clean_mel: torch.Tensor) -> torch.Tensor:
        """Run stop-grad EMA teacher strictly on 100% clean, 0-dropout target Mel [B, max_K, pf, 100] -> [B, max_K, d]."""
        assert self.ema_sys_proj is not None and self.ema_sys_norm is not None and self.ema_sys_scale is not None
        inner = self._inner_transformer()
        llm_dtype = inner.embed_tokens.weight.dtype
        proj_dtype = next(self.ema_sys_proj.parameters()).dtype
        flat = clean_mel.reshape(clean_mel.size(0), clean_mel.size(1), -1).to(proj_dtype)
        scale = self.ema_sys_scale.clamp_min(self.min_audio_scale)
        raw_p = (
            self.ema_sys_proj(flat, apply_dropout=False)
            if isinstance(self.ema_sys_proj, MelPreNet)
            else self.ema_sys_proj(flat)
        )
        x = (self.ema_sys_norm(raw_p) * scale).to(llm_dtype)

        bsz, seq_len, _ = x.shape
        pos_ids = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, -1)
        pos_emb = inner.rotary_emb(x, pos_ids)
        if self._use_peft_ema_adapter:
            saved_rg = [(p, p.requires_grad) for p in self._online_lora_params]
            prev_cap = self._capture_mid
            self._capture_mid = False
            self.llm.set_adapter("ema")
            try:
                for idx in range(self.jepa_layer):
                    out = inner.layers[idx](x, attention_mask=None, position_ids=pos_ids, position_embeddings=pos_emb)
                    x = out[0] if isinstance(out, tuple) else out
            finally:
                self.llm.set_adapter("default")
                self._capture_mid = prev_cap
                for p, rg in saved_rg:
                    p.requires_grad = rg
                for p in self._ema_lora_params:
                    p.requires_grad = False
        else:
            assert self.ema_shallow_layers is not None
            self.ema_shallow_layers.eval()
            for layer in self.ema_shallow_layers:
                out = layer(x, attention_mask=None, position_ids=pos_ids, position_embeddings=pos_emb)
                x = out[0] if isinstance(out, tuple) else out
        return x

    def _inner_transformer(self) -> nn.Module:
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        return base.model

    def project_mel(self, mel: torch.Tensor, apply_dropout: bool = True) -> torch.Tensor:
        """[B, K, pf, 100] -> [B, K, d] matched to LLM embedding dtype & scale."""
        proj_dtype = next(self.sys_proj.parameters()).dtype
        flat = mel.reshape(mel.size(0), mel.size(1), -1).to(proj_dtype)
        scale = self.sys_scale.clamp_min(self.min_audio_scale)
        raw_p = (
            self.sys_proj(flat, apply_dropout=apply_dropout)
            if isinstance(self.sys_proj, MelPreNet)
            else self.sys_proj(flat)
        )
        x = self.sys_norm(raw_p) * scale
        return x.to(self._inner_transformer().embed_tokens.weight.dtype)

    def _embed_str(self, s: str, device: torch.device) -> torch.Tensor:
        ids = torch.tensor(self.tokenizer.encode(s, add_special_tokens=False), device=device, dtype=torch.long)
        return self._inner_transformer().embed_tokens(ids)

    def _format_tts_text(self, text: str) -> str:
        if self._g2p is not None and text.strip():
            return self._g2p(text)
        return text

    def _encode_text_prompt(self, text: str, device: torch.device) -> torch.Tensor:
        body = self._format_tts_text(text)
        label = "Speak the following phoneme sequence clearly:" if self._g2p is not None else "Speak the following text clearly:"
        s = f"<|im_start|>user\n{label}\n{body}<|im_end|>\n<|im_start|>assistant\n"
        return self._embed_str(s, device)

    def _build_prefix_with_bos(
        self,
        text: str,
        ref_emb_1d: torch.Tensor,  # [R, d]
        bos_emb: torch.Tensor,     # [1, d]
        device: torch.device,
        ref_text: str = "",
    ) -> torch.Tensor:
        """Unified prefix builder shared identically by training and KV-cache inference.

        In `melle_icl` mode, builds `[Text(ref_text + " " + text), <BOS_AUDIO>, ref_emb_1d]`,
        whose final position (`size - 1`) is `ref_emb_1d[-1]` (or `<BOS_AUDIO>` when R=0),
        predicting `target_mel[0]` identically in teacher-forced training and zero-shot inference.
        """
        if self.cfg.prompt_order == "melle_icl":
            if ref_emb_1d.size(0) > 0 and ref_text.strip():
                comb = f"{ref_text.strip()} {text.strip()}".strip()
            else:
                comb = text.strip()
            t_emb = self._encode_text_prompt(comb, device)
            return torch.cat([t_emb, bos_emb, ref_emb_1d], dim=0)
        if self.cfg.prompt_order == "ref_first":
            body = self._format_tts_text(text)
            label = "Speak the following phoneme sequence clearly:" if self._g2p is not None else "Speak the following text clearly:"
            p1 = self._embed_str("<|im_start|>user\nVoice reference: ", device)
            p2 = self._embed_str(
                f"\n{label}\n{body}<|im_end|>\n<|im_start|>assistant\n",
                device,
            )
            return torch.cat([p1, ref_emb_1d, p2, bos_emb], dim=0)
        t_emb = self._encode_text_prompt(text, device)
        return torch.cat([t_emb, ref_emb_1d, bos_emb], dim=0)

    def _prepare_ar_feedback_mel(self, mel: torch.Tensor) -> torch.Tensor:
        if self.cfg.ar_input_mode == "haar_coarse":
            return haar_coarse_mel(mel)
        return mel

    def _sample_span_history_mask(self, bsz: int, target_lens: torch.Tensor, max_k: int, device: torch.device) -> torch.Tensor:
        """Sample contiguous span masks [B, max_K] to prevent local acoustic shortcutting."""
        mask = torch.zeros((bsz, max_k), device=device, dtype=torch.bool)
        if not self.training:
            return mask
        p_full = self.cfg.history_full_mask_prob
        p_span = self.cfg.history_span_mask_prob
        if p_full <= 0.0 and p_span <= 0.0:
            return mask
        s_min = max(1, self.cfg.history_span_min)
        s_max = max(s_min, self.cfg.history_span_max)
        for i in range(bsz):
            k_len = int(target_lens[i].item())
            if k_len <= 1:
                continue
            if p_full > 0.0 and random.random() < p_full:
                mask[i, :k_len] = True
                continue
            if p_span <= 0.0:
                continue
            goal = int(round(p_span * k_len))
            masked = 0
            tries = 0
            lo = min(s_min, k_len)
            hi = max(lo, min(s_max, k_len))
            while masked < goal and tries < 32:
                tries += 1
                span = random.randint(lo, hi)
                st = random.randint(0, max(0, k_len - span))
                new_cnt = int((~mask[i, st : st + span]).sum().item())
                mask[i, st : st + span] = True
                masked += new_cnt
        return mask

    def forward_train(
        self,
        texts: List[str],
        ref_mel: torch.Tensor,            # [B, max_R, pf, 100]
        ref_lens: torch.Tensor,           # [B]
        target_mel: torch.Tensor,         # [B, max_K, pf, 100]
        target_lens: torch.Tensor,        # [B]
        target_valid_mask: torch.Tensor,  # [B, max_K] bool
        target_truncated: Optional[torch.Tensor] = None,  # [B] bool
        ref_texts: Optional[List[str]] = None,
        ref_truncated: Optional[torch.Tensor] = None,
        jepa_weight_scale: float = 1.0,
        kl_scale: float = 1.0,
        sched_samp_prob_eff: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        device = target_mel.device
        inner = self._inner_transformer()
        llm_dtype = inner.embed_tokens.weight.dtype
        bsz, max_k = target_mel.size(0), target_mel.size(1)

        # 1. Prepare autoregressive history input (Coarse-Mel filter + Gaussian noise + Span Masking)
        ar_mel_in = self._prepare_ar_feedback_mel(target_mel)
        if self.training and self.cfg.history_noise_std > 0.0:
            ar_mel_in = ar_mel_in + torch.randn_like(ar_mel_in) * self.cfg.history_noise_std
        hist_mask = self._sample_span_history_mask(bsz, target_lens, max_k, device)

        # 2. Optional Classifier-Free Guidance text dropout during training
        active_texts: List[str] = []
        is_text_dropped: List[bool] = []
        for t in texts:
            if self.training and self.cfg.text_drop_prob > 0.0 and random.random() < self.cfg.text_drop_prob:
                active_texts.append("")
                is_text_dropped.append(True)
            else:
                active_texts.append(t)
                is_text_dropped.append(False)

        use_ref_flags: List[bool] = []
        for i in range(bsz):
            r_txt_i = ref_texts[i] if (ref_texts is not None and i < len(ref_texts)) else ""
            r_trunc_i = bool(ref_truncated[i].item()) if ref_truncated is not None else False
            if self.cfg.prompt_order == "melle_icl":
                u_flag = (not r_trunc_i) and bool(r_txt_i.strip()) and (
                    (not self.training) or (random.random() < self.cfg.melle_icl_prob)
                )
            else:
                u_flag = True
            use_ref_flags.append(u_flag)

        bos_emb = self.bos_audio_embed.to(llm_dtype)  # [1, d]
        pad_emb = inner.embed_tokens(
            torch.tensor([self.tokenizer.pad_token_id], device=device, dtype=torch.long)
        )[0]

        # Optional 1-pass detached Scheduled Sampling: mix model's own predicted Mel into AR history
        # so the LLM learns to stay aligned to text & trigger stop_head despite continuous Mel drift!
        if self.training and sched_samp_prob_eff > 0.0 and max_k > 1:
            with torch.no_grad():
                ref_emb_ss = self.project_mel(ref_mel)
                ar_emb_ss = self.project_mel(ar_mel_in)
                ss_seqs: List[torch.Tensor] = []
                ss_starts: List[int] = []
                for i in range(bsz):
                    r_len = int(ref_lens[i].item())
                    k_len = int(target_lens[i].item())
                    r_txt_i = ref_texts[i] if (ref_texts is not None and i < len(ref_texts)) else ""
                    if self.cfg.prompt_order == "melle_icl":
                        ref_sl = ref_emb_ss[i, :r_len] if use_ref_flags[i] else ref_emb_ss[i, :0]
                        pref_ss = self._build_prefix_with_bos(
                            active_texts[i], ref_sl, bos_emb, device, ref_text=r_txt_i if use_ref_flags[i] else ""
                        )
                    else:
                        pref_ss = self._build_prefix_with_bos(active_texts[i], ref_emb_ss[i, :r_len], bos_emb, device)
                    s_i = torch.cat([pref_ss, ar_emb_ss[i, : max(k_len - 1, 0)]], dim=0)
                    ss_starts.append(pref_ss.size(0) - 1)
                    ss_seqs.append(s_i)
                max_ss = max(s.size(0) for s in ss_seqs)
                inp_ss = pad_emb[None, None, :].expand(bsz, max_ss, -1).clone().to(llm_dtype)
                mask_ss = torch.zeros((bsz, max_ss), device=device, dtype=torch.long)
                for i, s in enumerate(ss_seqs):
                    L = s.size(0)
                    inp_ss[i, :L] = s
                    mask_ss[i, :L] = 1
                prev_cap = self._capture_mid
                self._capture_mid = False
                try:
                    out_ss = inner(inputs_embeds=inp_ss, attention_mask=mask_ss, use_cache=False)
                finally:
                    self._capture_mid = prev_cap
                hid_ss = out_ss.last_hidden_state
                ar_mel_mixed = ar_mel_in.clone()
                for i in range(bsz):
                    k_len = int(target_lens[i].item())
                    if k_len <= 1:
                        continue
                    h_i = hid_ss[i, ss_starts[i] : ss_starts[i] + k_len - 1].float()
                    if self.cfg.head_type == "melle":
                        assert isinstance(self.speech_head, TrueMELLEHead)
                        m_self = self.speech_head.sample_step(h_i, temp=0.8)
                    else:
                        lb_ss = torch.zeros((k_len - 1, self.cfg.lookback_frames, self.cfg.n_mels), device=device)
                        if k_len > 2:
                            lb_ss[1:] = ar_mel_in[i, : k_len - 2, -self.cfg.lookback_frames :, :].float()
                        m_self = self.speech_head.sample(h_i, lookback_mel=lb_ss, n_steps=1, temp=0.8)
                    m_self = self._prepare_ar_feedback_mel(m_self.clamp(-5.0, 5.0)).to(ar_mel_in.dtype)
                    ss_sel = torch.rand((k_len - 1, 1, 1), device=device) < sched_samp_prob_eff
                    ar_mel_mixed[i, : k_len - 1] = torch.where(ss_sel, m_self, ar_mel_in[i, : k_len - 1])
                ar_mel_in = ar_mel_mixed

        ref_emb = self.project_mel(ref_mel)        # [B, max_R, d]
        if hist_mask.any() and self.mask_audio_embed is None:
            ar_mel_in = ar_mel_in.masked_fill(hist_mask[:, :, None, None], 0.0)
        ar_emb = self.project_mel(ar_mel_in)       # [B, max_K, d]
        if hist_mask.any() and self.mask_audio_embed is not None:
            m_tok = self.mask_audio_embed.to(llm_dtype)[None, :, :]
            ar_emb = torch.where(hist_mask.unsqueeze(-1), m_tok, ar_emb)
            # Still zero ar_mel_in after projection so lookback_mel never leaks masked spans!
            ar_mel_in = ar_mel_in.masked_fill(hist_mask[:, :, None, None], 0.0)

        seqs: List[torch.Tensor] = []
        audio_starts: List[int] = []
        seq_lens: List[int] = []
        for i in range(bsz):
            r_len = int(ref_lens[i].item())
            k_len = int(target_lens[i].item())
            r_txt_i = ref_texts[i] if (ref_texts is not None and i < len(ref_texts)) else ""
            if self.cfg.prompt_order == "melle_icl":
                use_ref = use_ref_flags[i]
                ref_slice = ref_emb[i, :r_len] if use_ref else ref_emb[i, :0]
                prefix_i = self._build_prefix_with_bos(
                    active_texts[i], ref_slice, bos_emb, device, ref_text=r_txt_i if use_ref else ""
                )
            else:
                prefix_i = self._build_prefix_with_bos(active_texts[i], ref_emb[i, :r_len], bos_emb, device)
            # Position `start + k` holds <BOS>/ref_end (k=0) or M_{k-1} (k>=1), predicting target M_k & stop_k!
            prev_embs = ar_emb[i, : max(k_len - 1, 0)]
            seq_i = torch.cat([prefix_i, prev_embs], dim=0)
            audio_starts.append(prefix_i.size(0) - 1)
            seqs.append(seq_i)
            seq_lens.append(seq_i.size(0))

        max_seq = max(seq_lens)
        inputs_embeds = pad_emb[None, None, :].expand(bsz, max_seq, -1).clone().to(llm_dtype)
        attention_mask = torch.zeros((bsz, max_seq), device=device, dtype=torch.long)
        for i, s in enumerate(seqs):
            L = s.size(0)
            inputs_embeds[i, :L] = s
            attention_mask[i, :L] = 1

        self._captured_h_mid = None
        self._capture_mid = bool(self.cfg.enable_jepa and jepa_weight_scale > 0.0 and not self._jepa_from_top)
        try:
            out = inner(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
        finally:
            self._capture_mid = False
        hidden = out.last_hidden_state  # [B, max_seq, d]

        # Gather active target ticks across the batch for parallel speech head & stop loss
        h_list: List[torch.Tensor] = []
        m_list: List[torch.Tensor] = []
        lb_list: List[torch.Tensor] = []
        has_prev_list: List[torch.Tensor] = []
        stop_targets: List[torch.Tensor] = []

        lb_n = self.cfg.lookback_frames
        for i in range(bsz):
            st = audio_starts[i]
            k_len = int(target_lens[i].item())
            h_list.append(hidden[i, st : st + k_len].float())
            m_list.append(target_mel[i, :k_len].float())

            # Build per-tick 2-frame lookback anchor from lightly noised previous tick (zeros at k=0)
            lb_i = torch.zeros((k_len, lb_n, self.cfg.n_mels), device=device, dtype=torch.float32)
            if k_len > 1:
                lb_i[1:] = ar_mel_in[i, : k_len - 1, -lb_n :, :].float()
                if self.training and self.cfg.lookback_drop_prob > 0.0:
                    drop_lb = torch.rand((k_len - 1, 1, 1), device=device) < self.cfg.lookback_drop_prob
                    lb_i[1:] = lb_i[1:].masked_fill(drop_lb, 0.0)
            lb_list.append(lb_i)

            hp_i = torch.ones((k_len,), device=device, dtype=torch.bool)
            hp_i[0] = False
            has_prev_list.append(hp_i)

            stop_i = torch.zeros((k_len,), device=device, dtype=torch.float32)
            is_trunc_i = bool(target_truncated[i].item()) if target_truncated is not None else False
            if not is_trunc_i and k_len > 0:
                n_tail = max(1, min(k_len, int(self.cfg.stop_tail_ticks)))
                stop_i[-n_tail:] = 1.0
            stop_targets.append(stop_i)

        h_flat = torch.cat(h_list, dim=0)            # [N_act, d]
        m_flat = torch.cat(m_list, dim=0)            # [N_act, 8, 100]
        lb_flat = torch.cat(lb_list, dim=0)          # [N_act, 2, 100]
        hp_flat = torch.cat(has_prev_list, dim=0)    # [N_act]
        stop_tgt = torch.cat(stop_targets, dim=0)    # [N_act]

        # Stop Head BCE (weighted positive class for balanced end-of-utterance detection)
        stop_logits = self.stop_head(h_flat).squeeze(-1)
        pos_w_val = self.cfg.melle_stop_pos_weight if self.cfg.head_type == "melle" else 10.0
        pos_w = stop_logits.new_tensor(pos_w_val)
        loss_stop = F.binary_cross_entropy_with_logits(stop_logits, stop_tgt, pos_weight=pos_w)

        if self.cfg.head_type == "melle":
            assert isinstance(self.speech_head, TrueMELLEHead)
            sp_out = self.speech_head.compute_utterance_loss(h_list, m_list, kl_scale=kl_scale)
        elif self.cfg.head_type == "temporal_mf":
            sp_out = self.speech_head.compute_loss(h_flat, m_flat, lookback_mel=lb_flat, lookback_has_prev=hp_flat)
        elif self.cfg.head_type == "vae":
            sp_out = self.speech_head.compute_loss(h_flat, m_flat, lookback_has_prev=hp_flat)
        else:
            sp_out = self.speech_head.compute_loss(h_flat, m_flat)

        # Optional Training-Only Character-CTC Monotonic Text Alignment Loss (deleted at inference)
        zero = loss_stop.new_tensor(0.0)
        loss_ctc = zero
        ctc_nonblank = zero
        if self.cfg.enable_ctc and self.ctc_head is not None:
            ctc_h_valid: List[torch.Tensor] = []
            ctc_klens: List[int] = []
            ctc_clens: List[int] = []
            ctc_flat_targets: List[int] = []
            up = self.cfg.ctc_upsample
            for i in range(bsz):
                is_trunc_i = bool(target_truncated[i].item()) if target_truncated is not None else False
                if is_trunc_i or is_text_dropped[i]:
                    continue
                c_ids = encode_ctc_chars(texts[i])
                k_len = int(target_lens[i].item())
                if len(c_ids) == 0 or (k_len * up) < (len(c_ids) + 4):
                    continue
                ctc_h_valid.append(h_list[i])
                ctc_klens.append(k_len)
                ctc_clens.append(len(c_ids))
                ctc_flat_targets.extend(c_ids)

            if ctc_h_valid:
                bv = len(ctc_h_valid)
                max_kv = max(ctc_klens)
                h_pad = h_flat.new_zeros((bv, max_kv, self.hidden_dim))
                sub_mask = torch.zeros((bv, max_kv * up), device=device, dtype=torch.bool)
                for j, h_item in enumerate(ctc_h_valid):
                    kv = ctc_klens[j]
                    h_pad[j, :kv] = h_item
                    sub_mask[j, : kv * up] = True
                raw_logits = self.ctc_head(h_pad).view(bv, max_kv * up, CTC_NUM_CLASSES)
                log_probs = F.log_softmax(raw_logits.float(), dim=-1).transpose(0, 1).contiguous()
                in_lens = torch.tensor([kv * up for kv in ctc_klens], device=device, dtype=torch.long)
                tgt_lens_t = torch.tensor(ctc_clens, device=device, dtype=torch.long)
                targets_1d = torch.tensor(ctc_flat_targets, device=device, dtype=torch.long)
                cand_ctc = F.ctc_loss(
                    log_probs,
                    targets_1d,
                    in_lens,
                    tgt_lens_t,
                    blank=0,
                    reduction="mean",
                    zero_infinity=True,
                )
                if torch.isfinite(cand_ctc):
                    loss_ctc = cand_ctc
                with torch.no_grad():
                    preds_cls = raw_logits.argmax(dim=-1)
                    ctc_nonblank = (preds_cls[sub_mask] != 0).float().mean()

        # Optional Serial Perceptual Mel-CTC Loss on MeanFlow's 1-Step Synthesized Mel (0 subspace loophole!)
        loss_mel_ctc = zero
        mel_ctc_nonblank = zero
        if (
            self.mel_ctc_ear is not None
            and self.cfg.lambda_mel_ctc > 0.0
            and self.cfg.head_type in ("mlp_mf", "temporal_mf")
        ):
            self.mel_ctc_ear.eval()
            ear_h_list: List[torch.Tensor] = []
            ear_lb_list: List[torch.Tensor] = []
            ear_klens: List[int] = []
            ear_clens: List[int] = []
            ear_flat_targets: List[int] = []
            for i in range(bsz):
                is_trunc_i = bool(target_truncated[i].item()) if target_truncated is not None else False
                if is_trunc_i or is_text_dropped[i]:
                    continue
                c_ids = encode_ctc_chars(texts[i])
                k_len = int(target_lens[i].item())
                if len(c_ids) == 0 or (k_len * 4) < (len(c_ids) + 4):
                    continue
                ear_h_list.append(h_list[i])
                ear_lb_list.append(lb_list[i])
                ear_klens.append(k_len)
                ear_clens.append(len(c_ids))
                ear_flat_targets.extend(c_ids)

            if ear_h_list:
                h_v = torch.cat(ear_h_list, dim=0)
                lb_v = torch.cat(ear_lb_list, dim=0)
                nv = h_v.size(0)
                eps_1s = torch.randn((nv, self.cfg.patch_frames, self.cfg.n_mels), device=device, dtype=torch.float32)
                r_zero = torch.zeros((nv,), device=device, dtype=torch.float32)
                tau_one = torch.ones((nv,), device=device, dtype=torch.float32)
                u_1s = self.speech_head.predict_velocity(
                    eps_1s,
                    r_zero,
                    tau_one,
                    h_v,
                    lookback_mel=lb_v if self.cfg.head_type == "temporal_mf" else None,
                )
                m_raw = eps_1s - u_1s
                # Straight-through clamp so extreme early predictions never zero out gradients
                m_1s = m_raw + (m_raw.clamp(-5.5, 5.5) - m_raw).detach()

                bv = len(ear_klens)
                max_kv = max(ear_klens)
                m_pad = m_1s.new_zeros((bv, max_kv, self.cfg.patch_frames, self.cfg.n_mels))
                sub_mask_ear = torch.zeros((bv, max_kv * 4), device=device, dtype=torch.bool)
                cur = 0
                for j, kv in enumerate(ear_klens):
                    m_pad[j, :kv] = m_1s[cur : cur + kv]
                    sub_mask_ear[j, : kv * 4] = True
                    cur += kv

                ear_logits = self.mel_ctc_ear(m_pad, sub_mask_ear)
                ear_log_probs = F.log_softmax(ear_logits.float(), dim=-1).transpose(0, 1).contiguous()
                ear_in_lens = torch.tensor([kv * 4 for kv in ear_klens], device=device, dtype=torch.long)
                ear_tgt_lens = torch.tensor(ear_clens, device=device, dtype=torch.long)
                ear_targets_1d = torch.tensor(ear_flat_targets, device=device, dtype=torch.long)
                cand_mel_ctc = F.ctc_loss(
                    ear_log_probs,
                    ear_targets_1d,
                    ear_in_lens,
                    ear_tgt_lens,
                    blank=0,
                    reduction="mean",
                    zero_infinity=True,
                )
                if torch.isfinite(cand_mel_ctc):
                    loss_mel_ctc = cand_mel_ctc
                with torch.no_grad():
                    ear_preds = ear_logits.argmax(dim=-1)
                    mel_ctc_nonblank = (ear_preds[sub_mask_ear] != 0).float().mean()

        # System-side JEPA: mid/top tap crossed with linear/MLP readout
        loss_jepa = zero
        jepa_cos = zero
        jepa_std = zero
        if self.cfg.enable_jepa and jepa_weight_scale > 0.0 and self.jepa_predictor is not None:
            max_k = target_mel.size(1)
            if self._jepa_from_top:
                h_src_audio = hidden.new_zeros((bsz, max_k, self.hidden_dim), dtype=torch.float32)
                for i in range(bsz):
                    k_len = int(target_lens[i].item())
                    h_src_audio[i, :k_len] = h_list[i]
            else:
                assert self._captured_h_mid is not None
                h_mid_full = self._captured_h_mid
                self._captured_h_mid = None
                h_src_audio = h_mid_full.new_zeros((bsz, max_k, self.hidden_dim))
                for i in range(bsz):
                    st = audio_starts[i]
                    k_len = int(target_lens[i].item())
                    h_src_audio[i, :k_len] = h_mid_full[i, st : st + k_len]

            preds = self.jepa_predictor(h_src_audio.float())  # [B, max_K, H, d]
            targets = self.encode_clean_ema_target(target_mel).float()  # [B, max_K, d]
            targets_norm = F.layer_norm(targets, (self.hidden_dim,))

            h_sum, c_sum, n_h = zero, zero, 0
            for h_idx, delta in enumerate(self.cfg.jepa_horizons):
                if max_k <= delta:
                    continue
                if delta == 0:
                    valid_pair = target_valid_mask
                    p_slice = preds[:, :, h_idx, :]
                    t_slice = targets_norm.detach()
                else:
                    valid_pair = target_valid_mask[:, :-delta] & target_valid_mask[:, delta:]
                    p_slice = preds[:, :-delta, h_idx, :]
                    t_slice = targets_norm[:, delta:, :].detach()
                if not valid_pair.any():
                    continue
                sq_err = (p_slice - t_slice).pow(2).mean(dim=-1)
                m = valid_pair.float()
                h_sum = h_sum + (sq_err * m).sum() / m.sum().clamp_min(1.0)
                with torch.no_grad():
                    cos = F.cosine_similarity(p_slice, t_slice, dim=-1)
                    c_sum = c_sum + (cos * m).sum() / m.sum().clamp_min(1.0)
                n_h += 1
            if n_h > 0:
                loss_jepa = h_sum / float(n_h)
                jepa_cos = c_sum / float(n_h)
            with torch.no_grad():
                valid_t = targets[target_valid_mask]
                if valid_t.size(0) > 1:
                    jepa_std = valid_t.std(dim=0).mean()

        eff_jepa = self.cfg.lambda_jepa * jepa_weight_scale if self.cfg.enable_jepa else 0.0
        eff_ctc = self.cfg.lambda_ctc if self.cfg.enable_ctc else 0.0
        eff_mel_ctc = self.cfg.lambda_mel_ctc if self.mel_ctc_ear is not None else 0.0
        eff_spec = 0.0 if self.cfg.head_type == "melle" else self.cfg.lambda_spectral
        loss_total = (
            sp_out["loss_speech"]
            + eff_spec * sp_out["loss_spectral"]
            + self.cfg.lambda_stop * loss_stop
            + eff_ctc * loss_ctc
            + eff_mel_ctc * loss_mel_ctc
            + eff_jepa * loss_jepa
        )
        return {
            "loss_total": loss_total,
            "loss_speech": sp_out["loss_speech"].detach(),
            "loss_spectral": sp_out["loss_spectral"].detach(),
            "loss_stop": loss_stop.detach(),
            "loss_kl": sp_out["loss_kl"].detach(),
            "loss_ctc": loss_ctc.detach(),
            "ctc_nonblank": ctc_nonblank.detach(),
            "loss_mel_ctc": loss_mel_ctc.detach(),
            "mel_ctc_nonblank": mel_ctc_nonblank.detach(),
            "loss_jepa": loss_jepa.detach(),
            "jepa_cos": jepa_cos.detach(),
            "jepa_std": jepa_std.detach(),
        }

    def compute_asr_loss(
        self,
        target_mel: torch.Tensor,
        target_lens: torch.Tensor,
        texts: List[str],
        target_truncated: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Shared-backbone Encoder-Free Mel->Text alignment loss (Mel-LLM Fig. 1a + 1b unified training).

        Uses zero extra parameters: shares `sys_proj` (with apply_dropout=False), all LLM LoRA layers,
        and the frozen `lm_head`, providing the multimodal speech-text BPE alignment that Mel-LLM Table 5
        identifies as essential for encoder-free TTS.
        """
        device = target_mel.device
        inner = self._inner_transformer()
        embed_fn = inner.embed_tokens
        llm_dtype = embed_fn.weight.dtype

        valid_indices = [
            i
            for i in range(target_mel.size(0))
            if texts[i].strip()
            and not (bool(target_truncated[i].item()) if target_truncated is not None else False)
        ]
        if not valid_indices:
            return None

        audio_emb = self.project_mel(target_mel, apply_dropout=False)  # [B, max_K, d]
        if self.cfg.asr_loss_verbatim:
            p_emb = self._embed_str(f"<|im_start|>user\n{ASR_PROMPT}\n", device)
        else:
            asr_label = (
                "Transcribe the following speech into phonemes:\n"
                if self._g2p is not None
                else "Transcribe the following speech verbatim:\n"
            )
            p_emb = self._embed_str(f"<|im_start|>user\n{asr_label}", device)
        s_emb = self._embed_str("<|im_end|>\n<|im_start|>assistant\n", device)
        p_len, s_len = p_emb.size(0), s_emb.size(0)
        eos_id = self.tokenizer.eos_token_id
        pad_emb = embed_fn(torch.tensor([self.tokenizer.pad_token_id], device=device, dtype=torch.long))[0]

        seqs: List[torch.Tensor] = []
        labs: List[torch.Tensor] = []
        lens: List[int] = []
        for i in valid_indices:
            k_len = int(target_lens[i].item())
            if self.cfg.asr_loss_verbatim:
                target_str = normalize_english_text(texts[i].strip())
            else:
                target_str = self._format_tts_text(texts[i].strip())
            if not target_str:
                continue
            t_ids = self.tokenizer.encode(target_str, add_special_tokens=False) + [eos_id]
            t_t = torch.tensor(t_ids, device=device, dtype=torch.long)
            seq_i = torch.cat([p_emb, audio_emb[i, :k_len], s_emb, embed_fn(t_t)], dim=0)
            ign = torch.full((p_len + k_len + s_len,), -100, device=device, dtype=torch.long)
            lab_i = torch.cat([ign, t_t], dim=0)
            seqs.append(seq_i)
            labs.append(lab_i)
            lens.append(seq_i.size(0))

        if not seqs:
            return None

        bv = len(seqs)
        max_l = max(lens)
        inp = pad_emb[None, None, :].expand(bv, max_l, -1).clone().to(llm_dtype)
        amask = torch.zeros((bv, max_l), device=device, dtype=torch.long)
        labels = torch.full((bv, max_l), -100, device=device, dtype=torch.long)
        for j, L in enumerate(lens):
            inp[j, :L] = seqs[j]
            amask[j, :L] = 1
            labels[j, :L] = labs[j]

        prev_cap = self._capture_mid
        self._capture_mid = False
        try:
            out = self.llm(inputs_embeds=inp, attention_mask=amask, labels=labels, use_cache=False)
        finally:
            self._capture_mid = prev_cap
        return out.loss

    @torch.no_grad()
    def generate_asr_text(
        self,
        user_mel: torch.Tensor,
        audio_lens: torch.Tensor,
        prompt_text: str = ASR_PROMPT,
        max_new_tokens: int = 96,
    ) -> List[str]:
        """Single-checkpoint greedy KV-cache ASR decoding via Shared `sys_proj` + Shared LLM + Frozen `lm_head`."""
        device = user_mel.device
        inner = self._inner_transformer()
        embed_fn = inner.embed_tokens
        llm_dtype = embed_fn.weight.dtype
        bsz = user_mel.size(0)

        p_emb = self._embed_str(f"<|im_start|>user\n{prompt_text}\n", device)
        s_emb = self._embed_str("<|im_end|>\n<|im_start|>assistant\n", device)
        pad_emb = embed_fn(torch.tensor([self.tokenizer.pad_token_id], device=device, dtype=torch.long))[0]
        audio_emb = self.project_mel(user_mel, apply_dropout=False)

        seqs: List[torch.Tensor] = []
        for i in range(bsz):
            a_len = int(audio_lens[i].item())
            seqs.append(torch.cat([p_emb, audio_emb[i, :a_len], s_emb], dim=0))

        max_len = max(s.size(0) for s in seqs)
        inputs_embeds = pad_emb[None, None, :].expand(bsz, max_len, -1).clone().to(llm_dtype)
        attention_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.long)
        for i, s in enumerate(seqs):
            L = s.size(0)
            inputs_embeds[i, max_len - L :] = s
            attention_mask[i, max_len - L :] = 1

        prev_cap = self._capture_mid
        self._capture_mid = False
        self.llm.config.use_cache = True
        inner.config.use_cache = True
        try:
            gen_ids = self.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        finally:
            self._capture_mid = prev_cap
            self.llm.config.use_cache = False
            inner.config.use_cache = False
        return [self.tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in gen_ids]

    @torch.no_grad()
    def merge_for_single_weight_inference(self) -> None:
        """Fuse Stage-B LoRA_2 into base_llm (`W_final = W_0 + LoRA_ASR + LoRA_2`) and delete all training-only heads."""
        if hasattr(self.llm, "set_adapter"):
            self.llm.set_adapter("default")
        if hasattr(self.llm, "delete_adapter") and hasattr(self.llm, "peft_config") and "ema" in self.llm.peft_config:
            self.llm.delete_adapter("ema")
        if hasattr(self.llm, "merge_and_unload"):
            self.llm = self.llm.merge_and_unload()
        self.jepa_predictor = None
        self.ema_sys_proj = None
        self.ema_sys_norm = None
        self.ema_sys_scale = None
        self.ema_shallow_layers = None
        self.ctc_head = None
        self.mel_ctc_ear = None

    @torch.no_grad()
    def synthesize_mel(
        self,
        text: str,
        ref_mel: torch.Tensor,          # [R, pf, 100] normalized
        n_steps: int = 1,
        max_ticks: int = 240,
        min_ticks: int = 5,
        stop_threshold: float = 0.5,
        temp: float = 1.0,
        cfg_scale: float = 1.0,
        ref_text: str = "",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Streaming tick-by-tick autoregressive Mel synthesis with KV Cache (and Post-Net for MELLE)."""
        import time

        device = ref_mel.device
        inner = self._inner_transformer()
        llm_dtype = inner.embed_tokens.weight.dtype

        r_emb_1d = self.project_mel(ref_mel.unsqueeze(0))[0]               # [R, d]
        bos_emb = self.bos_audio_embed.to(llm_dtype)                       # [1, d]
        prefill_cond = self._build_prefix_with_bos(text, r_emb_1d, bos_emb, device, ref_text=ref_text).unsqueeze(0)

        out_c = inner(inputs_embeds=prefill_cond, use_cache=True)
        past_kv_c = out_c.past_key_values
        h_k = out_c.last_hidden_state[:, -1, :].float()                    # [1, d]

        use_cfg = abs(cfg_scale - 1.0) > 1e-4 and self.cfg.head_type in ("mlp_mf", "temporal_mf")
        past_kv_u = None
        h_u: Optional[torch.Tensor] = None
        if use_cfg:
            prefill_uncond = self._build_prefix_with_bos("", r_emb_1d, bos_emb, device, ref_text=ref_text).unsqueeze(0)
            out_u = inner(inputs_embeds=prefill_uncond, use_cache=True)
            past_kv_u = out_u.past_key_values
            h_u = out_u.last_hidden_state[:, -1, :].float()

        generated: List[torch.Tensor] = []
        tick_times_ms: List[float] = []
        lb_n = self.cfg.lookback_frames
        prev_lb = torch.zeros((1, lb_n, self.cfg.n_mels), device=device, dtype=torch.float32)

        for k in range(max_ticks):
            t0 = time.perf_counter()
            if self.cfg.head_type == "melle":
                assert isinstance(self.speech_head, TrueMELLEHead)
                m_k = self.speech_head.sample_step(h_k, temp=temp)
            elif self.cfg.head_type == "temporal_mf":
                m_k = self.speech_head.sample(
                    h_k, lookback_mel=prev_lb, n_steps=n_steps, temp=temp, h_uncond=h_u, cfg_scale=cfg_scale
                )
            elif self.cfg.head_type == "mlp_mf":
                m_k = self.speech_head.sample(
                    h_k, n_steps=n_steps, temp=temp, h_uncond=h_u, cfg_scale=cfg_scale
                )
            else:
                m_k = self.speech_head.sample(h_k, n_steps=n_steps, temp=temp)
            m_k = m_k.clamp(-5.0, 5.0)
            generated.append(m_k[0])

            p_stop = float(torch.sigmoid(self.stop_head(h_k)[0, 0]).item())
            if k + 1 >= min_ticks and p_stop >= stop_threshold:
                tick_times_ms.append((time.perf_counter() - t0) * 1000.0)
                break

            m_k_ar = self._prepare_ar_feedback_mel(m_k)
            prev_lb = m_k_ar[:, -lb_n :, :]
            next_in = self.project_mel(m_k_ar.unsqueeze(1))                # [1, 1, d]
            out_c = inner(inputs_embeds=next_in, past_key_values=past_kv_c, use_cache=True)
            past_kv_c = out_c.past_key_values
            h_k = out_c.last_hidden_state[:, -1, :].float()
            if use_cfg and past_kv_u is not None:
                out_u = inner(inputs_embeds=next_in, past_key_values=past_kv_u, use_cache=True)
                past_kv_u = out_u.past_key_values
                h_u = out_u.last_hidden_state[:, -1, :].float()
            tick_times_ms.append((time.perf_counter() - t0) * 1000.0)

        mel_seq = torch.stack(generated, dim=0)  # [K_gen, pf, 100]
        if self.cfg.head_type == "melle":
            assert isinstance(self.speech_head, TrueMELLEHead)
            mel_seq = self.speech_head.apply_postnet_single(mel_seq).clamp(-5.0, 5.0)
        # Compute 85 ms seam boundary jump ratio vs intra-tick frame jump
        flat_frames = mel_seq.reshape(-1, self.cfg.n_mels)  # [8*K_gen, 100]
        if flat_frames.size(0) > self.cfg.patch_frames:
            diffs = (flat_frames[1:] - flat_frames[:-1]).abs().mean(dim=-1)
            seam_idx = torch.arange(self.cfg.patch_frames - 1, diffs.size(0), self.cfg.patch_frames, device=device)
            mask_seam = torch.zeros_like(diffs, dtype=torch.bool)
            mask_seam[seam_idx] = True
            seam_jump = float(diffs[mask_seam].mean().item())
            intra_jump = float(diffs[~mask_seam].mean().item())
            jump_ratio = seam_jump / max(intra_jump, 1e-6)
        else:
            jump_ratio = 1.0

        stats = {
            "gen_ticks": len(generated),
            "median_tick_ms": round(sorted(tick_times_ms)[len(tick_times_ms) // 2], 2),
            "seam_jump_ratio": round(jump_ratio, 3),
        }
        return mel_seq, stats

    def trainable_param_groups(self, lr_head: float, lr_lora: float, weight_decay: float = 0.01) -> List[Dict[str, object]]:
        head_ids = {
            id(p)
            for p in (
                list(self.sys_proj.parameters())
                + list(self.sys_norm.parameters())
                + [self.sys_scale, self.bos_audio_embed]
                + ([self.mask_audio_embed] if self.mask_audio_embed is not None else [])
                + list(self.stop_head.parameters())
                + list(self.speech_head.parameters())
                + (list(self.ctc_head.parameters()) if self.ctc_head is not None else [])
                + (list(self.jepa_predictor.parameters()) if self.jepa_predictor is not None else [])
            )
        }
        head_p, lora_p = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            (head_p if id(p) in head_ids else lora_p).append(p)
        return [
            {"params": head_p, "lr": lr_head, "weight_decay": weight_decay},
            {"params": lora_p, "lr": lr_lora, "weight_decay": weight_decay},
        ]

    def load_asr_lora_init(self, ckpt_path: str, transfer_proj: bool = True) -> int:
        """Warm-start Qwen LLM LoRA layers (and unified `audio_proj -> sys_proj` when shapes match!) from ASR ckpt.

        When `cfg.merge_asr_lora_init=True`, Stage-A LoRA was ALREADY permanently merged into `base_llm`
        and `audio_proj -> sys_proj` transferred in `__init__`, leaving Stage-B `LoRA_2` cleanly zero-initialized!
        """
        if getattr(self, "_asr_lora_already_merged", False):
            return int(self._merged_asr_lora_tensors + self._last_asr_init_proj_tensors)
        raw = torch.load(ckpt_path, map_location="cpu")
        state = raw["weights"] if isinstance(raw, dict) and "weights" in raw else raw
        load_map: Dict[str, torch.Tensor] = {
            k: v
            for k, v in state.items()
            if ("lora_" in k) and (not k.startswith("ema_")) and (".ema." not in k)
        }
        if not load_map:
            raise RuntimeError(f"No LoRA keys found in ASR checkpoint: {ckpt_path}")

        n_proj = 0
        if transfer_proj:
            own_sd = self.state_dict()
            key_pairs = []
            for k in state.keys():
                if k.startswith("audio_proj."):
                    key_pairs.append((k, "sys_proj." + k[len("audio_proj.") :]))
                elif k.startswith("audio_norm."):
                    key_pairs.append((k, "sys_norm." + k[len("audio_norm.") :]))
                elif k == "audio_scale":
                    key_pairs.append((k, "sys_scale"))
            if key_pairs and all((dst in own_sd and own_sd[dst].shape == state[src].shape) for src, dst in key_pairs):
                for src, dst in key_pairs:
                    load_map[dst] = state[src]
                n_proj = len(key_pairs)

        _, unexpected = self.load_state_dict(load_map, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys when loading ASR init into TTS: {unexpected[:10]}")
        if self.cfg.enable_jepa:
            self.update_jepa_ema(decay=0.0)
        self._last_asr_init_proj_tensors = n_proj
        return len(load_map)

    def export_state_dict(self) -> Dict[str, torch.Tensor]:
        """Export strictly inference-needed weights (drops CTC, MelCTCEar, JEPA Predictor & EMA Teacher -> 0 overhead)."""
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if (not k.startswith(("jepa_predictor.", "ema_", "ctc_head.", "mel_ctc_ear.")))
            and (".ema." not in k)
            and ((not k.startswith("llm.")) or ("lora_" in k))
        }
