"""P0-3 Real Backbone Implementation: HuggingFace Qwen2.5 / Qwen3 Encoder-Free Speech LLM
with strictly controlled 3-arm ablation:
  1. `none`: Baseline Encoder-Free Speech LLM (Mel-LLM style, L_text only).
  2. `jepa`: Our Core Innovation — Clean-User Multi-Horizon Causal JEPA on L1..L_mid.
  3. `vap`:  Voice Activity Projection control predicting future speech activity on L1..L_mid.

All three arms have IDENTICAL inference architecture, parameter count, and FLOPs
(auxiliary JEPA / VAP modules exist strictly during training).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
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
    audio: AudioConfig = AudioConfig()
    lora_end_layer: int = -1       # <= 0 auto-sets round(num_layers * 2/3): 16/24 for Qwen2.5-0.5B
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    aux_mode: Literal["none", "jepa", "vap"] = "jepa"
    jepa_horizons: Tuple[int, ...] = (1, 2, 3, 4)  # 80, 160, 240, 320 ms ahead
    jepa_predictor_dim: int = 512
    jepa_predictor_layers: int = 2
    jepa_ema_decay: float = 0.996
    lambda_aux: float = 0.5
    aux_warmup_steps: int = 200
    dtype: str = "bfloat16"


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
    """Encoder-Free 12.5 Hz Speech LLM built on pretrained Qwen2.5 / Qwen3."""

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
            cfg.lora_end_layer if cfg.lora_end_layer > 0 else max(1, round(self.num_layers * 2 / 3))
        )
        assert 1 <= self.lora_end_layer < self.num_layers, (
            f"Expected 1 <= lora_end_layer < {self.num_layers}, got {self.lora_end_layer}"
        )

        # Freeze entire base model, then inject LoRA strictly into shallow-mid L0..L_{lora_end_layer-1}
        for p in base_llm.parameters():
            p.requires_grad = False

        lora_cfg = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            layers_to_transform=list(range(self.lora_end_layer)),
        )
        self.llm = get_peft_model(base_llm, lora_cfg)

        # Verify deep layers remain 100% frozen (preserves LLM language reasoning & Spoken QA)
        inner_model = self._inner_transformer()
        for deep_idx in range(self.lora_end_layer, self.num_layers):
            for p in inner_model.layers[deep_idx].parameters():
                assert not p.requires_grad, f"Deep layer {deep_idx} must remain strictly frozen!"

        # M1: Zero-encoder 12.5 Hz Acoustic Linear Projection matched to pretrained text embedding scale
        embed_std = float(inner_model.embed_tokens.weight.detach().float().std().item())
        self.linear_user = nn.Linear(cfg.audio.patch_dim, self.hidden_dim)
        self.audio_norm = nn.LayerNorm(self.hidden_dim)
        self.audio_scale = nn.Parameter(torch.tensor(embed_std, dtype=torch.float32))

        # Capture shallow-mid hidden state h_mid via forward hook (avoids storing all layers)
        self._captured_h_mid: Optional[torch.Tensor] = None
        inner_model.layers[self.lora_end_layer - 1].register_forward_hook(self._hook_h_mid)

        # Auxiliary training-only branches (never run during evaluation/inference)
        self.jepa_predictor: Optional[HorizonJEPAPredictor] = None
        self.vap_head: Optional[VAPAuxiliaryHead] = None
        self.ema_linear_user: Optional[nn.Linear] = None
        self.ema_audio_norm: Optional[nn.LayerNorm] = None
        self.ema_audio_scale: Optional[nn.Parameter] = None
        self.ema_shallow_layers: Optional[nn.ModuleList] = None
        self._ema_pairs: List[Tuple[nn.Parameter, nn.Parameter]] = []

        if cfg.aux_mode == "jepa":
            self.jepa_predictor = HorizonJEPAPredictor(
                hidden_dim=self.hidden_dim,
                pred_dim=cfg.jepa_predictor_dim,
                num_layers=cfg.jepa_predictor_layers,
                horizons=cfg.jepa_horizons,
            )
            self._init_jepa_ema_teacher()
        elif cfg.aux_mode == "vap":
            self.vap_head = VAPAuxiliaryHead(self.hidden_dim, len(cfg.jepa_horizons))
        elif cfg.aux_mode != "none":
            raise ValueError(f"Unsupported aux_mode: {cfg.aux_mode}")

    def _inner_transformer(self) -> nn.Module:
        return self.llm.get_base_model().model

    def _hook_h_mid(self, _module: nn.Module, _inp: tuple, out: object) -> None:
        # transformers 5.x returns Tensor directly; 4.x returns tuple (hidden_states, ...)
        self._captured_h_mid = out[0] if isinstance(out, tuple) else out  # type: ignore[assignment]

    def _init_jepa_ema_teacher(self) -> None:
        """Create stop-gradient shadow copy of (linear_user, audio_norm, audio_scale, L0..L_mid-1)."""
        inner = self._inner_transformer()
        self.ema_linear_user = copy.deepcopy(self.linear_user)
        self.ema_audio_norm = copy.deepcopy(self.audio_norm)
        self.ema_audio_scale = nn.Parameter(self.audio_scale.detach().clone(), requires_grad=False)
        self.ema_shallow_layers = nn.ModuleList(
            [copy.deepcopy(inner.layers[i]) for i in range(self.lora_end_layer)]
        )
        for mod in (self.ema_linear_user, self.ema_audio_norm, self.ema_shallow_layers):
            for p in mod.parameters():
                p.requires_grad = False

        # Cache direct (ema, online) pairs ONLY for trainable params so EMA update is < 0.5 ms
        self._ema_pairs = [(self.ema_audio_scale, self.audio_scale)]
        for ema_mod, onl_mod in (
            (self.ema_linear_user, self.linear_user),
            (self.ema_audio_norm, self.audio_norm),
        ):
            for pe, po in zip(ema_mod.parameters(), onl_mod.parameters()):
                self._ema_pairs.append((pe, po))
        for i in range(self.lora_end_layer):
            for (name, pe), (_, po) in zip(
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

    def project_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """[B, K, 8, 80] -> [B, K, d] matched to LLM embedding scale & dtype."""
        flat = mel.reshape(mel.size(0), mel.size(1), -1).to(self.linear_user.weight.dtype)
        x = self.audio_norm(self.linear_user(flat)) * self.audio_scale
        return x.to(self._inner_transformer().embed_tokens.weight.dtype)

    @torch.no_grad()
    def encode_clean_ema_target(self, clean_mel: torch.Tensor) -> torch.Tensor:
        """Run stop-grad EMA teacher strictly on clean user-only Mel [B, K, 8, 80] -> [B, K, d].

        Because audio sequences are right-padded and every layer uses strictly causal attention,
        valid token i < len NEVER attends to any right-padded key j >= len.
        """
        assert self.ema_linear_user is not None and self.ema_shallow_layers is not None
        assert self.ema_audio_norm is not None and self.ema_audio_scale is not None

        inner = self._inner_transformer()
        llm_dtype = inner.embed_tokens.weight.dtype
        flat = clean_mel.reshape(clean_mel.size(0), clean_mel.size(1), -1).to(self.ema_linear_user.weight.dtype)
        x = (self.ema_audio_norm(self.ema_linear_user(flat)) * self.ema_audio_scale).to(llm_dtype)

        bsz, seq_len, _ = x.shape
        pos_ids = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, -1)
        pos_emb = inner.rotary_emb(x, pos_ids)

        for layer in self.ema_shallow_layers:
            out = layer(x, attention_mask=None, position_ids=pos_ids, position_embeddings=pos_emb)
            x = out[0] if isinstance(out, tuple) else out
        return x

    def _encode_prompt_parts(self, prompt_text: str, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        prefix_str = f"<|im_start|>user\n{prompt_text}\n"
        suffix_str = "<|im_end|>\n<|im_start|>assistant\n"
        prefix_ids = torch.tensor(self.tokenizer.encode(prefix_str, add_special_tokens=False), device=device, dtype=torch.long)
        suffix_ids = torch.tensor(self.tokenizer.encode(suffix_str, add_special_tokens=False), device=device, dtype=torch.long)
        return prefix_ids, suffix_ids

    def forward_train(
        self,
        user_mel: torch.Tensor,          # [B, max_K, 8, 80]
        clean_mel: torch.Tensor,         # [B, max_K, 8, 80]
        audio_lens: torch.Tensor,        # [B]
        audio_valid_mask: torch.Tensor,  # [B, max_K] bool
        texts: List[str],
        vad_ticks: Optional[torch.Tensor] = None,  # [B, max_K] float {0, 1}
        prompt_text: str = ASR_PROMPT,
        aux_weight_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        device = user_mel.device
        inner = self._inner_transformer()
        embed_fn = inner.embed_tokens
        llm_dtype = embed_fn.weight.dtype
        bsz, max_k = user_mel.shape[:2]

        prefix_ids, suffix_ids = self._encode_prompt_parts(prompt_text, device)
        prefix_emb = embed_fn(prefix_ids)  # [P, d]
        suffix_emb = embed_fn(suffix_ids)  # [S, d]
        p_len, s_len = prefix_emb.size(0), suffix_emb.size(0)

        audio_emb = self.project_audio(user_mel)  # [B, max_K, d]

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

        self._captured_h_mid = None
        out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        loss_text = out.loss
        assert self._captured_h_mid is not None

        # Extract h_mid strictly at audio positions [p_len : p_len + a_len] -> [B, max_K, d]
        h_mid_audio = self._captured_h_mid.new_zeros((bsz, max_k, self.hidden_dim))
        for i in range(bsz):
            a_len = int(audio_lens[i].item())
            h_mid_audio[i, :a_len] = self._captured_h_mid[i, p_len : p_len + a_len]

        zero = loss_text.new_tensor(0.0)
        loss_aux = zero
        jepa_cos_sim = zero
        jepa_target_std = zero

        if self.cfg.aux_mode == "jepa" and self.jepa_predictor is not None:
            preds = self.jepa_predictor(h_mid_audio.float())  # [B, max_K, H, d]
            targets = self.encode_clean_ema_target(clean_mel).float()  # [B, max_K, d]
            targets_norm = F.layer_norm(targets, (self.hidden_dim,))

            h_loss_sum = zero
            cos_sum = zero
            n_h = 0
            for h_idx, delta in enumerate(self.cfg.jepa_horizons):
                if max_k <= delta:
                    continue
                valid_pair = audio_valid_mask[:, :-delta] & audio_valid_mask[:, delta:]
                if not valid_pair.any():
                    continue
                p_slice = preds[:, :-delta, h_idx, :]
                t_slice = targets_norm[:, delta:, :].detach()
                sq_err = (p_slice - t_slice).pow(2).mean(dim=-1)  # [B, max_K - delta]
                m = valid_pair.float()
                h_loss_sum = h_loss_sum + (sq_err * m).sum() / m.sum().clamp_min(1.0)
                with torch.no_grad():
                    cos = F.cosine_similarity(p_slice, t_slice, dim=-1)
                    cos_sum = cos_sum + (cos * m).sum() / m.sum().clamp_min(1.0)
                n_h += 1

            if n_h > 0:
                loss_aux = h_loss_sum / float(n_h)
                jepa_cos_sim = cos_sum / float(n_h)
            with torch.no_grad():
                valid_t = targets[audio_valid_mask]
                if valid_t.size(0) > 1:
                    jepa_target_std = valid_t.std(dim=0).mean()

        elif self.cfg.aux_mode == "vap" and self.vap_head is not None and vad_ticks is not None:
            vap_logits = self.vap_head(h_mid_audio.float())  # [B, max_K, H]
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
        user_mel: torch.Tensor,          # [B, max_K, 8, 80]
        audio_lens: torch.Tensor,        # [B]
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

        # Left-pad prompt+audio+suffix for batched greedy generation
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
        gen_ids = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        self.llm.config.use_cache = False
        return [self.tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in gen_ids]

    def trainable_param_groups(self, lr_proj: float, lr_lora: float, weight_decay: float = 0.01) -> List[Dict[str, object]]:
        proj_params: List[nn.Parameter] = []
        other_params: List[nn.Parameter] = []
        proj_ids = {id(p) for p in list(self.linear_user.parameters()) + list(self.audio_norm.parameters()) + [self.audio_scale]}
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if id(p) in proj_ids:
                proj_params.append(p)
            else:
                other_params.append(p)
        return [
            {"params": proj_params, "lr": lr_proj, "weight_decay": weight_decay},
            {"params": other_params, "lr": lr_lora, "weight_decay": weight_decay},
        ]

    def export_inference_state_dict(self) -> Dict[str, torch.Tensor]:
        """Export strictly inference-needed weights (Linear_user + AudioNorm + L1..L_mid LoRA); drops JEPA/VAP."""
        state: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if k.startswith(("jepa_predictor.", "vap_head.", "ema_")):
                continue
            if k.startswith(("linear_user.", "audio_norm.", "audio_scale")) or "lora_" in k:
                state[k] = v.detach().cpu()
        return state

    def load_inference_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad = [u for u in unexpected if not u.startswith(("jepa_predictor.", "vap_head.", "ema_"))]
        if bad:
            raise RuntimeError(f"Unexpected keys when loading inference checkpoint: {bad}")
