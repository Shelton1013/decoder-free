"""P0-3 Route-B Pure Encoder-Free Qwen2.5 / Qwen3 Speech LLM (NO CTC, NO Speech Encoder).

Follows Mel-LLM's full-layer LoRA design so upper layers can establish cross-modal
audio->text attention naturally, while tapping `h_mid` at layer `jepa_layer` (~2/3 depth)
for strictly controlled 3-arm comparison:
  1. `none`: Pure Encoder-Free Mel-LLM baseline (L_text only).
  2. `jepa`: Our Core Innovation — Clean-User Multi-Horizon Causal JEPA on L0..L_{jepa_layer-1}.
  3. `vap`:  Voice Activity Projection control predicting future speech activity on h_mid.

All three arms have IDENTICAL zero-overhead inference architecture (auxiliary JEPA/VAP
modules exist strictly during training).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import AudioConfig

ASR_PROMPT = "Transcribe the following English speech verbatim in lowercase:"
SPOKEN_QA_PROMPT = "Listen carefully to the spoken multiple-choice question and answer with the single correct option letter (A, B, C, or D):"


@dataclass
class QwenP0Config:
    model_path: str
    audio: AudioConfig = field(default_factory=AudioConfig)
    lora_end_layer: int = -1       # <= 0 puts LoRA on ALL layers (Mel-LLM design); >0 caps LoRA layers
    jepa_layer: int = -1           # <= 0 auto-sets round(num_layers * 2/3): 16/24 for Qwen2.5-0.5B
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    aux_mode: Literal["none", "jepa", "vap"] = "jepa"
    jepa_predictor_mode: Literal["mlp", "upper_llm", "mid_linear", "upper_mlp"] = "mlp"
    jepa_loss_type: Literal["mse", "cosine"] = "mse"
    jepa_noisy_only: bool = False
    jepa_masked_only: bool = False
    jepa_ema_align_prefix: bool = False
    jepa_horizons: Tuple[int, ...] = (1, 2, 3, 4)  # 80, 160, 240, 320 ms ahead (0 = same-step denoising)
    jepa_predictor_dim: int = 512
    jepa_predictor_layers: int = 2
    jepa_ema_decay: float = 0.996
    lambda_aux: float = 0.5
    aux_warmup_steps: int = 200
    grad_checkpointing: bool = False
    ema_zero_base_copy: Optional[bool] = None  # None = auto (True for >=3B or MoE models to save 10-41 GB VRAM!)
    dtype: str = "bfloat16"


def resolve_lora_target_modules(base_llm: nn.Module) -> List[str]:
    """Select PEFT target_modules safely across Dense Qwen2/Qwen3, Qwen3-MoE (Qwen3-Omni), and Phi-4."""
    mtype = str(getattr(base_llm.config, "model_type", "")).lower()
    has_moe = int(getattr(base_llm.config, "num_experts", 0) or 0) > 1 or "moe" in mtype
    if has_moe:
        # On 128-expert MoE (e.g. Qwen3-Omni-30B-A3B), targeting `gate_proj` substring would attach
        # LoRA to 18,432 expert linears (~6B trainable params). Target self-attention projections cleanly!
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    mod_names = {name.split(".")[-1] for name, _ in base_llm.named_modules()}
    if "qkv_proj" in mod_names and "gate_up_proj" in mod_names:
        return ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
    return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class HorizonJEPAPredictor(nn.Module):
    """Lightweight predictor P_theta(h_k^mid, Delta) -> predicted clean future hidden [B, K, H, d]."""

    def __init__(self, hidden_dim: int, pred_dim: int, num_layers: int, horizons: Tuple[int, ...]):
        super().__init__()
        self.horizons = horizons
        self.num_horizons = len(horizons)
        self.horizon_embed = nn.Embedding(self.num_horizons, hidden_dim)

        layers: List[nn.Module] = [nn.Linear(hidden_dim, pred_dim), nn.GELU()]
        for _ in range(max(0, num_layers - 1)):
            layers.extend([nn.LayerNorm(pred_dim), nn.Linear(pred_dim, pred_dim), nn.GELU()])
        layers.append(nn.Linear(pred_dim, hidden_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, h_mid: torch.Tensor) -> torch.Tensor:
        h_idx = torch.arange(self.num_horizons, device=h_mid.device)
        delta_emb = self.horizon_embed(h_idx)[None, None, :, :]
        return self.net(h_mid.unsqueeze(2) + delta_emb)


class LinearJEPAReadout(nn.Module):
    """Activation-free single linear readout for Upper-LLM-as-JEPA-Predictor.

    When upper LLM layers L_{jepa_layer}..L_{N-1} serve directly as the Causal JEPA
    Predictor (with full causal & cross-modal attention), this thin linear map aligns
    top-layer RMSNorm hidden states to the L_{jepa_layer-1} clean EMA target basis
    per horizon without distorting lm_head / speech_head, and is deleted at inference.
    """

    def __init__(self, hidden_dim: int, horizons: Tuple[int, ...]):
        super().__init__()
        self.horizons = horizons
        self.num_horizons = len(horizons)
        self.hidden_dim = hidden_dim
        self.norm = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, self.num_horizons * hidden_dim)

    def forward(self, h_top: torch.Tensor) -> torch.Tensor:
        bsz, max_k, _ = h_top.shape
        return self.proj(self.norm(h_top)).view(bsz, max_k, self.num_horizons, self.hidden_dim)


def build_jepa_probe(cfg, hidden_dim: int, depth: int, n_layers: int) -> Tuple[bool, nn.Module]:
    """Keep tap depth and readout type independent. Legacy mode names are unchanged."""
    mode = cfg.jepa_predictor_mode
    if mode not in ("mlp", "upper_llm", "mid_linear", "upper_mlp"):
        raise ValueError(f"Unsupported jepa_predictor_mode: {mode}")
    use_top = mode in ("upper_llm", "upper_mlp")
    if not 1 <= depth <= n_layers or (use_top and depth == n_layers):
        raise ValueError(f"Invalid JEPA depth {depth} for {n_layers} layers and {mode}")
    if mode in ("upper_llm", "mid_linear"):
        return use_top, LinearJEPAReadout(hidden_dim, cfg.jepa_horizons)
    return use_top, HorizonJEPAPredictor(
        hidden_dim, cfg.jepa_predictor_dim, cfg.jepa_predictor_layers, cfg.jepa_horizons
    )


class VAPAuxiliaryHead(nn.Module):
    """Voice Activity Projection control head predicting clean speech activity at k+1..k+4."""

    def __init__(self, hidden_dim: int, num_horizons: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_horizons),
        )

    def forward(self, h_mid: torch.Tensor) -> torch.Tensor:
        return self.net(h_mid)


class QwenEncoderFreeModel(nn.Module):
    """Pure Encoder-Free 12.5 Hz Speech LLM built on pretrained Qwen2.5 / Qwen3."""

    def __init__(self, cfg: QwenP0Config):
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

        self.num_layers = int(base_llm.config.num_hidden_layers)
        self.hidden_dim = int(base_llm.config.hidden_size)
        self.lora_end_layer = (
            self.num_layers if cfg.lora_end_layer <= 0 else min(cfg.lora_end_layer, self.num_layers)
        )
        self.jepa_layer = (
            cfg.jepa_layer if cfg.jepa_layer > 0 else max(1, round(self.num_layers * 2 / 3))
        )
        assert 1 <= self.jepa_layer <= self.num_layers

        # Freeze entire base model, then inject LoRA into L0..L_{lora_end_layer-1}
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

        lora_cfg = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            target_modules=self._lora_targets,
            layers_to_transform=list(range(self.lora_end_layer)),
        )
        self.llm = get_peft_model(base_llm, lora_cfg)
        if cfg.grad_checkpointing:
            self.llm.enable_input_require_grads()
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        inner_model = self._inner_transformer()
        for deep_idx in range(self.lora_end_layer, self.num_layers):
            for p in inner_model.layers[deep_idx].parameters():
                assert not p.requires_grad, f"Layer {deep_idx} should be frozen!"

        # M1: Strictly frame-wise (zero-conv, 0 temporal mixing) 2-layer MLP acoustic projector
        # with floored scale >= pretrained token embedding RMS so audio can never be shrunk away.
        embed_rms = float(inner_model.embed_tokens.weight.detach().float().pow(2).mean().sqrt().item())
        self.min_audio_scale = max(embed_rms, 0.03)
        self.audio_proj = nn.Sequential(
            nn.Linear(cfg.audio.patch_dim, self.hidden_dim * 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
        )
        self.audio_norm = nn.LayerNorm(self.hidden_dim)
        self.audio_scale = nn.Parameter(torch.tensor(self.min_audio_scale * 1.5, dtype=torch.float32))

        # Capture hidden state for auxiliary training-only JEPA/VAP (gated by _capture_jepa)
        self._captured_h_mid: Optional[torch.Tensor] = None
        self._capture_jepa: bool = False

        # Auxiliary training-only branches (never run during evaluation/inference)
        self.jepa_predictor: Optional[nn.Module] = None
        self.vap_head: Optional[VAPAuxiliaryHead] = None
        self.ema_audio_proj: Optional[nn.Sequential] = None
        self.ema_audio_norm: Optional[nn.LayerNorm] = None
        self.ema_audio_scale: Optional[nn.Parameter] = None
        self.ema_shallow_layers: Optional[nn.ModuleList] = None
        self._online_lora_params: List[nn.Parameter] = []
        self._ema_lora_params: List[nn.Parameter] = []
        self._ema_pairs: List[Tuple[nn.Parameter, nn.Parameter]] = []

        self._jepa_uses_top: bool = False
        if cfg.aux_mode == "jepa":
            if not cfg.jepa_horizons or any(d < 0 for d in cfg.jepa_horizons):
                raise ValueError("ASR JEPA requires non-negative horizons (0 = same-step denoising, >0 = future)")
            use_top, self.jepa_predictor = build_jepa_probe(
                cfg, self.hidden_dim, self.jepa_layer, self.num_layers
            )
            self._jepa_uses_top = use_top
            # IMPORTANT (P0-1): Deepcopy shallow layers BEFORE registering forward hook so
            # copy.deepcopy(inner.layers[jepa_layer-1]) never clones `self` via bound hook!
            self._init_jepa_ema_teacher()
            tap = inner_model.norm if use_top else inner_model.layers[self.jepa_layer - 1]
            tap.register_forward_hook(self._hook_h_mid)
        elif cfg.aux_mode == "vap":
            inner_model.layers[self.jepa_layer - 1].register_forward_hook(self._hook_h_mid)
            self.vap_head = VAPAuxiliaryHead(self.hidden_dim, len(cfg.jepa_horizons))
        elif cfg.aux_mode != "none":
            raise ValueError(f"Unsupported aux_mode: {cfg.aux_mode}")

    def _inner_transformer(self) -> nn.Module:
        return self.llm.get_base_model().model

    def _hook_h_mid(self, _module: nn.Module, _inp: tuple, out: object) -> None:
        if self._capture_jepa:
            self._captured_h_mid = out[0] if isinstance(out, tuple) else out  # type: ignore[assignment]

    def _init_jepa_ema_teacher(self) -> None:
        """Create stop-gradient shadow copy of (audio_proj, audio_norm, audio_scale, L0..L_{jepa_layer-1}).

        For >=3B or MoE backbones (e.g. Qwen3-Omni-30B-A3B), uses a frozen 0-dropout PEFT second adapter
        (`adapter_name='ema'`) sharing the frozen base weights (+0.00 GB base VRAM duplication instead of +41 GB!).
        """
        inner = self._inner_transformer()
        self.ema_audio_proj = copy.deepcopy(self.audio_proj)
        self.ema_audio_norm = copy.deepcopy(self.audio_norm)
        self.ema_audio_scale = nn.Parameter(self.audio_scale.detach().clone(), requires_grad=False)
        for mod in (self.ema_audio_proj, self.ema_audio_norm):
            for p in mod.parameters():
                p.requires_grad = False

        self._ema_pairs = [(self.ema_audio_scale, self.audio_scale)]
        for ema_mod, onl_mod in (
            (self.ema_audio_proj, self.audio_proj),
            (self.ema_audio_norm, self.audio_norm),
        ):
            for pe, po in zip(ema_mod.parameters(), onl_mod.parameters()):
                self._ema_pairs.append((pe, po))

        if self._use_peft_ema_adapter:
            ema_lora_cfg = LoraConfig(
                r=self.cfg.lora_rank,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=self._lora_targets,
                layers_to_transform=list(range(min(self.jepa_layer, self.lora_end_layer))),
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
        if self.cfg.aux_mode != "jepa" or not self._ema_pairs:
            return
        tau = self.cfg.jepa_ema_decay if decay is None else decay
        for pe, po in self._ema_pairs:
            pe.data.mul_(tau).add_(po.data.to(pe.dtype), alpha=1.0 - tau)

    def _eff_scale(self, scale_param: nn.Parameter) -> torch.Tensor:
        return scale_param.clamp_min(self.min_audio_scale)

    def project_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """Strictly frame-wise [B, K, 8, 80] -> [B, K, d] matched to LLM embedding magnitude."""
        proj_dtype = self.audio_proj[0].weight.dtype
        flat = mel.reshape(mel.size(0), mel.size(1), -1).to(proj_dtype)
        x = self.audio_norm(self.audio_proj(flat)) * self._eff_scale(self.audio_scale)
        return x.to(self._inner_transformer().embed_tokens.weight.dtype)

    @torch.no_grad()
    def encode_clean_ema_target(
        self,
        clean_mel: torch.Tensor,
        prefix_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run stop-grad EMA teacher strictly on clean user-only Mel [B, K, 8, 80] -> [B, K, d].

        When `self.cfg.jepa_ema_align_prefix` is True and `prefix_emb` is provided, prepends
        the exact same prompt prefix tokens as the online branch so `<|im_start|>` attention
        sink and RoPE position IDs match the online stream bit-for-bit while staying strictly causal.
        """
        assert self.ema_audio_proj is not None and self.ema_audio_norm is not None and self.ema_audio_scale is not None

        inner = self._inner_transformer()
        llm_dtype = inner.embed_tokens.weight.dtype
        proj_dtype = self.ema_audio_proj[0].weight.dtype
        flat = clean_mel.reshape(clean_mel.size(0), clean_mel.size(1), -1).to(proj_dtype)
        x = (self.ema_audio_norm(self.ema_audio_proj(flat)) * self._eff_scale(self.ema_audio_scale)).to(llm_dtype)

        bsz = x.size(0)
        p_len = 0
        if self.cfg.jepa_ema_align_prefix and prefix_emb is not None:
            p_len = int(prefix_emb.size(0))
            pref = prefix_emb.to(dtype=llm_dtype, device=x.device).unsqueeze(0).expand(bsz, -1, -1)
            x = torch.cat([pref, x], dim=1)

        seq_len = x.size(1)
        pos_ids = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, -1)
        pos_emb = inner.rotary_emb(x, pos_ids)

        if self._use_peft_ema_adapter:
            saved_rg = [(p, p.requires_grad) for p in self._online_lora_params]
            prev_cap = self._capture_jepa
            self._capture_jepa = False
            self.llm.set_adapter("ema")
            try:
                for idx in range(self.jepa_layer):
                    out = inner.layers[idx](x, attention_mask=None, position_ids=pos_ids, position_embeddings=pos_emb)
                    x = out[0] if isinstance(out, tuple) else out
            finally:
                self.llm.set_adapter("default")
                self._capture_jepa = prev_cap
                for p, rg in saved_rg:
                    p.requires_grad = rg
                for p in self._ema_lora_params:
                    p.requires_grad = False
        else:
            assert self.ema_shallow_layers is not None
            # model.train() also enables Dropout in the shadow LoRA layers.
            self.ema_shallow_layers.eval()
            for layer in self.ema_shallow_layers:
                out = layer(x, attention_mask=None, position_ids=pos_ids, position_embeddings=pos_emb)
                x = out[0] if isinstance(out, tuple) else out
        if p_len > 0:
            x = x[:, p_len:, :]
        return x

    def _encode_prompt_parts(self, prompt_text: str, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        prefix_str = f"<|im_start|>user\n{prompt_text}\n"
        suffix_str = "<|im_end|>\n<|im_start|>assistant\n"
        prefix_ids = torch.tensor(self.tokenizer.encode(prefix_str, add_special_tokens=False), device=device, dtype=torch.long)
        suffix_ids = torch.tensor(self.tokenizer.encode(suffix_str, add_special_tokens=False), device=device, dtype=torch.long)
        return prefix_ids, suffix_ids

    def _compute_jepa_objective(
        self,
        h_audio: torch.Tensor,
        user_mel: torch.Tensor,
        clean_mel: torch.Tensor,
        audio_valid_mask: torch.Tensor,
        prefix_emb: Optional[torch.Tensor] = None,
        audio_masked_mask: Optional[torch.Tensor] = None,
        is_noisy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Clean-Target Causal JEPA loss (and online temporal std) from audio hidden states [B, K, d]."""
        assert self.jepa_predictor is not None
        device = h_audio.device
        max_k = h_audio.size(1)
        zero = h_audio.new_tensor(0.0, dtype=torch.float32)

        preds = self.jepa_predictor(h_audio.float())
        targets = self.encode_clean_ema_target(clean_mel, prefix_emb=prefix_emb).float()
        targets_norm = F.layer_norm(targets, (self.hidden_dim,))

        noisy_utts = (
            is_noisy.to(device=device, dtype=torch.bool)
            if is_noisy is not None
            else ((user_mel - clean_mel).abs().amax(dim=(1, 2, 3)) > 1e-5)
        )
        noisy_mask: Optional[torch.Tensor] = noisy_utts if self.cfg.jepa_noisy_only else None

        h_loss_sum = zero
        cos_sum = zero
        n_h = 0
        for h_idx, delta in enumerate(self.cfg.jepa_horizons):
            if delta == 0:
                valid_pair = audio_valid_mask.clone()
                if self.cfg.jepa_masked_only and audio_masked_mask is not None:
                    valid_pair = valid_pair & audio_masked_mask
                elif audio_masked_mask is not None and audio_masked_mask.any():
                    valid_pair = valid_pair & (audio_masked_mask | noisy_utts[:, None])
                elif noisy_mask is not None:
                    valid_pair = valid_pair & noisy_mask[:, None]
                if not valid_pair.any():
                    continue
                p_slice = preds[:, :, h_idx, :]
                t_slice = targets_norm.detach()
            else:
                if max_k <= delta:
                    continue
                valid_pair = audio_valid_mask[:, :-delta] & audio_valid_mask[:, delta:]
                if noisy_mask is not None:
                    valid_pair = valid_pair & noisy_mask[:, None]
                if not valid_pair.any():
                    continue
                p_slice = preds[:, :-delta, h_idx, :]
                t_slice = targets_norm[:, delta:, :].detach()
            cos_val = F.cosine_similarity(p_slice, t_slice, dim=-1)
            if self.cfg.jepa_loss_type == "cosine":
                step_err = 1.0 - cos_val
            else:
                step_err = (p_slice - t_slice).pow(2).mean(dim=-1)
            m = valid_pair.float()
            h_loss_sum = h_loss_sum + (step_err * m).sum() / m.sum().clamp_min(1.0)
            with torch.no_grad():
                cos_sum = cos_sum + (cos_val.detach() * m).sum() / m.sum().clamp_min(1.0)
            n_h += 1

        loss_aux = (h_loss_sum / float(n_h)) if n_h > 0 else zero
        jepa_cos_sim = (cos_sum / float(n_h)) if n_h > 0 else zero
        jepa_target_std = zero
        with torch.no_grad():
            valid_t = targets[audio_valid_mask]
            if valid_t.size(0) > 1:
                jepa_target_std = valid_t.std(dim=0).mean()
        return loss_aux, jepa_cos_sim, jepa_target_std, targets

    def forward_unlabeled_jepa(
        self,
        user_mel: torch.Tensor,
        clean_mel: torch.Tensor,
        audio_valid_mask: torch.Tensor,
        prompt_text: str = ASR_PROMPT,
        audio_masked_mask: Optional[torch.Tensor] = None,
        is_noisy: Optional[torch.Tensor] = None,
        var_reg_weight: float = 0.05,
        var_reg_gamma: float = 0.75,
    ) -> Dict[str, torch.Tensor]:
        """Pure audio-only unlabeled JEPA forward (ZERO text transcripts, skips lm_head & upper layers when mid-tap).

        Uses strictly causal attention over `[prefix_emb, audio_emb]` so every valid audio position
        matches the online ASR branch identically while avoiding text/lm_head overhead.
        Includes optional VICReg temporal variance regularization to make collapse impossible.
        """
        assert self.cfg.aux_mode == "jepa" and self.jepa_predictor is not None
        device = user_mel.device
        inner = self._inner_transformer()
        embed_fn = inner.embed_tokens
        llm_dtype = embed_fn.weight.dtype
        bsz = user_mel.size(0)

        prefix_ids, _ = self._encode_prompt_parts(prompt_text, device)
        prefix_emb = embed_fn(prefix_ids)
        p_len = int(prefix_emb.size(0))

        audio_emb = self.project_audio(user_mel)
        pref = prefix_emb.to(dtype=llm_dtype, device=device).unsqueeze(0).expand(bsz, -1, -1)
        x = torch.cat([pref, audio_emb], dim=1)

        seq_len = x.size(1)
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = inner.rotary_emb(x, pos_ids)

        n_run = self.num_layers if self._jepa_uses_top else self.jepa_layer
        use_ckpt = bool(self.cfg.grad_checkpointing and self.training)
        for idx in range(n_run):
            layer_mod = inner.layers[idx]
            if use_ckpt:
                def _run_layer(h_in: torch.Tensor, _l: nn.Module = layer_mod) -> torch.Tensor:
                    o = _l(h_in, attention_mask=None, position_ids=pos_ids, position_embeddings=pos_emb)
                    return o[0] if isinstance(o, tuple) else o

                x = torch.utils.checkpoint.checkpoint(_run_layer, x, use_reentrant=False)
            else:
                out = layer_mod(x, attention_mask=None, position_ids=pos_ids, position_embeddings=pos_emb)
                x = out[0] if isinstance(out, tuple) else out
        if self._jepa_uses_top:
            x = inner.norm(x)

        h_audio = x[:, p_len:, :]
        loss_jepa, jepa_cos_sim, jepa_target_std, _ = self._compute_jepa_objective(
            h_audio=h_audio,
            user_mel=user_mel,
            clean_mel=clean_mel,
            audio_valid_mask=audio_valid_mask,
            prefix_emb=prefix_emb,
            audio_masked_mask=audio_masked_mask,
            is_noisy=is_noisy,
        )

        # Anti-collapse VICReg temporal variance floor across valid audio ticks in the batch
        h_norm_valid = F.layer_norm(h_audio.float(), (self.hidden_dim,))[audio_valid_mask]
        if h_norm_valid.size(0) > 1:
            frame_std = torch.sqrt(h_norm_valid.var(dim=0, unbiased=False) + 1e-4)
            loss_var = F.relu(var_reg_gamma - frame_std).mean()
            online_std = frame_std.detach().mean()
        else:
            loss_var = loss_jepa.new_tensor(0.0)
            online_std = loss_jepa.new_tensor(0.0)

        loss_total = loss_jepa + (float(var_reg_weight) * loss_var if var_reg_weight > 0.0 else 0.0)
        return {
            "loss_total": loss_total,
            "loss_jepa": loss_jepa.detach(),
            "loss_var": loss_var.detach(),
            "jepa_cos_sim": jepa_cos_sim.detach(),
            "jepa_target_std": jepa_target_std.detach(),
            "online_std": online_std.detach(),
        }

    def forward_train(
        self,
        user_mel: torch.Tensor,
        clean_mel: torch.Tensor,
        audio_lens: torch.Tensor,
        audio_valid_mask: torch.Tensor,
        texts: List[str],
        vad_ticks: Optional[torch.Tensor] = None,
        prompt_text: str = ASR_PROMPT,
        aux_weight_scale: float = 1.0,
        audio_masked_mask: Optional[torch.Tensor] = None,
        is_noisy: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = user_mel.device
        inner = self._inner_transformer()
        embed_fn = inner.embed_tokens
        llm_dtype = embed_fn.weight.dtype
        bsz, max_k = user_mel.shape[:2]

        prefix_ids, suffix_ids = self._encode_prompt_parts(prompt_text, device)
        prefix_emb = embed_fn(prefix_ids)
        suffix_emb = embed_fn(suffix_ids)
        p_len, s_len = prefix_emb.size(0), suffix_emb.size(0)

        audio_emb = self.project_audio(user_mel)

        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        pad_emb = embed_fn(torch.tensor([pad_id], device=device, dtype=torch.long))[0]

        seqs: List[torch.Tensor] = []
        label_seqs: List[torch.Tensor] = []
        seq_lens: List[int] = []

        for i in range(bsz):
            a_len = int(audio_lens[i].item())
            t_ids = self.tokenizer.encode(texts[i], add_special_tokens=False) + [eos_id]
            t_tensor = torch.tensor(t_ids, device=device, dtype=torch.long)
            t_emb = embed_fn(t_tensor)

            seq_i = torch.cat([prefix_emb, audio_emb[i, :a_len], suffix_emb, t_emb], dim=0)
            ignore_prefix = torch.full((p_len + a_len + s_len,), -100, device=device, dtype=torch.long)
            lab_i = torch.cat([ignore_prefix, t_tensor], dim=0)

            seqs.append(seq_i)
            label_seqs.append(lab_i)
            seq_lens.append(seq_i.size(0))

        max_seq = max(seq_lens)
        inputs_embeds = pad_emb[None, None, :].expand(bsz, max_seq, -1).clone().to(llm_dtype)
        attention_mask = torch.zeros((bsz, max_seq), device=device, dtype=torch.long)
        labels = torch.full((bsz, max_seq), -100, device=device, dtype=torch.long)

        for i in range(bsz):
            L = seq_lens[i]
            inputs_embeds[i, :L] = seqs[i]
            attention_mask[i, :L] = 1
            labels[i, :L] = label_seqs[i]

        run_aux = self.cfg.aux_mode in ("jepa", "vap") and aux_weight_scale > 0.0
        self._captured_h_mid = None
        self._capture_jepa = run_aux
        try:
            out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
        finally:
            self._capture_jepa = False
        loss_text = out.loss

        h_mid_audio: Optional[torch.Tensor] = None
        if run_aux:
            assert self._captured_h_mid is not None
            h_src = self._captured_h_mid
            self._captured_h_mid = None
            h_mid_audio = h_src.new_zeros((bsz, max_k, self.hidden_dim))
            for i in range(bsz):
                a_len = int(audio_lens[i].item())
                h_mid_audio[i, :a_len] = h_src[i, p_len : p_len + a_len]

        zero = loss_text.new_tensor(0.0)
        loss_aux = zero
        jepa_cos_sim = zero
        jepa_target_std = zero

        if run_aux and self.cfg.aux_mode == "jepa" and self.jepa_predictor is not None:
            assert h_mid_audio is not None
            loss_aux, jepa_cos_sim, jepa_target_std, _ = self._compute_jepa_objective(
                h_audio=h_mid_audio,
                user_mel=user_mel,
                clean_mel=clean_mel,
                audio_valid_mask=audio_valid_mask,
                prefix_emb=prefix_emb,
                audio_masked_mask=audio_masked_mask,
                is_noisy=is_noisy,
            )

        elif run_aux and self.cfg.aux_mode == "vap" and self.vap_head is not None and vad_ticks is not None:
            assert h_mid_audio is not None
            vap_logits = self.vap_head(h_mid_audio.float())
            h_loss_sum = zero
            n_h = 0
            for h_idx, delta in enumerate(self.cfg.jepa_horizons):
                if max_k <= delta:
                    continue
                valid_pair = audio_valid_mask[:, :-delta] & audio_valid_mask[:, delta:]
                if not valid_pair.any():
                    continue
                logits_s = vap_logits[:, :-delta, h_idx]
                tgt_s = vad_ticks[:, delta:].float()
                bce = F.binary_cross_entropy_with_logits(logits_s, tgt_s, reduction="none")
                m = valid_pair.float()
                h_loss_sum = h_loss_sum + (bce * m).sum() / m.sum().clamp_min(1.0)
                n_h += 1
            if n_h > 0:
                loss_aux = h_loss_sum / float(n_h)

        eff_lambda = self.cfg.lambda_aux * aux_weight_scale if self.cfg.aux_mode != "none" else 0.0
        loss_total = loss_text + eff_lambda * loss_aux

        return {
            "loss_total": loss_total,
            "loss_text": loss_text.detach(),
            "loss_aux": loss_aux.detach(),
            "jepa_cos_sim": jepa_cos_sim.detach(),
            "jepa_target_std": jepa_target_std.detach(),
        }

    @torch.no_grad()
    def generate_text(
        self,
        user_mel: torch.Tensor,
        audio_lens: torch.Tensor,
        prompt_text: str = ASR_PROMPT,
        max_new_tokens: int = 96,
    ) -> List[str]:
        """Zero-overhead inference decoding (JEPA & VAP are completely unused)."""
        device = user_mel.device
        inner = self._inner_transformer()
        embed_fn = inner.embed_tokens
        llm_dtype = embed_fn.weight.dtype
        bsz = user_mel.size(0)

        prefix_ids, suffix_ids = self._encode_prompt_parts(prompt_text, device)
        prefix_emb = embed_fn(prefix_ids)
        suffix_emb = embed_fn(suffix_ids)
        pad_emb = embed_fn(torch.tensor([self.tokenizer.pad_token_id], device=device, dtype=torch.long))[0]

        audio_emb = self.project_audio(user_mel)

        seqs: List[torch.Tensor] = []
        for i in range(bsz):
            a_len = int(audio_lens[i].item())
            seqs.append(torch.cat([prefix_emb, audio_emb[i, :a_len], suffix_emb], dim=0))

        max_len = max(s.size(0) for s in seqs)
        inputs_embeds = pad_emb[None, None, :].expand(bsz, max_len, -1).clone().to(llm_dtype)
        attention_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.long)
        for i, s in enumerate(seqs):
            L = s.size(0)
            inputs_embeds[i, max_len - L :] = s
            attention_mask[i, max_len - L :] = 1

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
            self.llm.config.use_cache = False
            inner.config.use_cache = False
        return [self.tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in gen_ids]

    def layer_lora_norm_summary(self) -> Dict[str, float]:
        """Measure shallow (L0..jepa_layer-1) vs deep (L_{jepa_layer}..L_{N-1}) LoRA_B norms."""
        inner = self._inner_transformer()
        shallow_norms, deep_norms = [], []
        for i, layer in enumerate(inner.layers):
            norms = [
                p.detach().float().norm().item()
                for n, p in layer.named_parameters()
                if ("lora_B" in n) and (".ema." not in n)
            ]
            if not norms:
                continue
            mean_n = sum(norms) / len(norms)
            if i < self.jepa_layer:
                shallow_norms.append(mean_n)
            else:
                deep_norms.append(mean_n)
        return {
            "shallow_lora_b": round(sum(shallow_norms) / max(len(shallow_norms), 1), 4),
            "deep_lora_b": round(sum(deep_norms) / max(len(deep_norms), 1), 4),
            "audio_scale": round(float(self._eff_scale(self.audio_scale).item()), 4),
        }

    def trainable_param_groups(self, lr_proj: float, lr_lora: float, weight_decay: float = 0.01) -> List[Dict[str, object]]:
        proj_params: List[nn.Parameter] = []
        lora_params: List[nn.Parameter] = []
        aux_params: List[nn.Parameter] = []
        proj_ids = {
            id(p)
            for p in list(self.audio_proj.parameters()) + list(self.audio_norm.parameters()) + [self.audio_scale]
        }
        aux_ids = set()
        if self.jepa_predictor is not None:
            aux_ids.update(id(p) for p in self.jepa_predictor.parameters())
        if self.vap_head is not None:
            aux_ids.update(id(p) for p in self.vap_head.parameters())
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if id(p) in proj_ids:
                proj_params.append(p)
            elif id(p) in aux_ids:
                aux_params.append(p)
            else:
                lora_params.append(p)
        groups: List[Dict[str, object]] = [
            {"name": "proj", "params": proj_params, "lr": lr_proj, "weight_decay": weight_decay},
            {"name": "lora", "params": lora_params, "lr": lr_lora, "weight_decay": weight_decay},
        ]
        if aux_params:
            groups.append({"name": "aux", "params": aux_params, "lr": lr_lora, "weight_decay": weight_decay})
        return groups

    def export_inference_state_dict(self) -> Dict[str, torch.Tensor]:
        """Export strictly inference-needed weights (audio_proj + audio_norm + audio_scale + online LoRA); drops JEPA/VAP/EMA."""
        state: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if k.startswith(("jepa_predictor.", "vap_head.", "ema_")) or ".ema." in k:
                continue
            if k.startswith(("audio_proj.", "audio_norm.", "audio_scale")) or "lora_" in k:
                state[k] = v.detach().cpu()
        return state

    def export_resume_weights(self) -> Dict[str, torch.Tensor]:
        """Export all trainable weights plus EMA teacher state for lossless full-state training resumption."""
        state: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if (
                k.startswith(("audio_proj.", "audio_norm.", "audio_scale", "jepa_predictor.", "vap_head.", "ema_"))
                or "lora_" in k
            ):
                state[k] = v.detach().cpu()
        return state

    def load_resume_weights(self, state: Dict[str, torch.Tensor]) -> bool:
        """Load full resume weights (supporting branching from aux_mode='none' into 'jepa'/'vap').

        Returns True iff historical EMA teacher weights were present in `state`.
        """
        has_ema = any(k.startswith("ema_") or ".ema." in k for k in state.keys())
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad_unexp = [
            u for u in unexpected if not (u.startswith(("jepa_predictor.", "vap_head.", "ema_")) or ".ema." in u)
        ]
        if bad_unexp:
            raise RuntimeError(f"Unexpected keys when loading resume weights: {bad_unexp}")
        bad_miss = [
            m
            for m in missing
            if (m.startswith(("audio_proj.", "audio_norm.", "audio_scale")) or "lora_" in m)
            and not (m.startswith("ema_") or ".ema." in m)
        ]
        if bad_miss:
            raise RuntimeError(f"Missing core trainable keys when loading resume weights: {bad_miss[:10]}")
        return has_ema

    def load_inference_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        _, unexpected = self.load_state_dict(state, strict=False)
        bad = [u for u in unexpected if not (u.startswith(("jepa_predictor.", "vap_head.", "ema_")) or ".ema." in u)]
        if bad:
            raise RuntimeError(f"Unexpected keys when loading inference checkpoint: {bad}")
