"""Unified JEPA-Duplex Model combining Modules 1-5 across Stage 0-4 training & streaming inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .backbone_jepa import CausalJEPAModule, UnifiedCausalBackbone
from .causal_mel import CausalMelExtractor, PerBinMVN
from .causal_vocoder import CausalVocoder
from .config import ModelConfig
from .frontend import ThreeStreamFrontend
from .heads import DecoupledDecisionHeads
from .meanflow import MeanFlowSpeechHead
from .playback import PlaybackConfig, PlaybackController


@dataclass
class StreamingState:
    """All incremental caches needed for real-time 80 ms tick-by-tick full-duplex inference."""

    mel_cache: torch.Tensor                                         # [B, 240]
    kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]]     # Unified 32-layer KV Cache
    vocoder_state: Optional[Dict[str, object]]                      # CausalVocoder cross-tick cache
    prev_play_mel: torch.Tensor                                     # [B, 8, 80] actual played Mel
    prev_text_id: torch.Tensor                                      # [B] previous committed token
    controller: PlaybackController


class JEPADuplexModel(nn.Module):
    """Complete JEPA-Duplex Track-A model (Modules 1-5).

    Properties:
      - Encoder-free (zero neural speech encoder; 0-param Causal Mel + Linear)
      - VQ-free & Codec-free (continuous 8x80 Mel + One-Step MeanFlow + 2-5M Causal Vocoder)
      - Single-backbone (Unified Causal LLM: L1-20 Frozen+LoRA, L21-32 Frozen)
      - Zero-overhead inference JEPA (call `prune_jepa_for_inference()` after Stage 3)
    """

    def __init__(self, cfg: ModelConfig, mvn: Optional[PerBinMVN] = None, enable_jepa: bool = True):
        super().__init__()
        self.cfg = cfg

        # Step 0: Zero-parameter Causal Mel Extractor (shared by M1 and Stage 0 Vocoder)
        self.mel_extractor = CausalMelExtractor(cfg.audio, mvn=mvn)

        # Module 1: Encoder-free Three-Stream Frontend
        self.frontend = ThreeStreamFrontend(cfg)

        # Module 2: Unified Causal LLM Backbone (L1-20 Frozen+LoRA, L21-32 Frozen)
        self.backbone = UnifiedCausalBackbone(cfg)

        # Training-only Module 2B: Clean-User Causal JEPA (deleted at deployment)
        self.jepa: Optional[CausalJEPAModule] = (
            CausalJEPAModule(
                cfg=cfg,
                online_linear_user=self.frontend.linear_user,
                online_input_norm=self.frontend.input_norm,
                online_shallow_layers=self.backbone.shallow_layers,
                online_mid_norm=self.backbone.mid_norm,
            )
            if enable_jepa
            else None
        )

        # Module 3: Three Decoupled Decision Heads (Text / Speech Activity / Turn-taking)
        self.heads = DecoupledDecisionHeads(cfg)

        # Module 4: One-Step MeanFlow Speech Head in 8x80 Mel space
        self.meanflow = MeanFlowSpeechHead(cfg)

        # Module 5A: Stage 0 Pretrained & Frozen Lightweight Causal Vocoder (2-5M)
        self.vocoder = CausalVocoder(cfg.vocoder)

    def freeze_vocoder(self) -> None:
        """Freeze Stage-0 Vocoder before Stage 2/3 duplex training to isolate attribution."""
        self.vocoder.eval()
        for p in self.vocoder.parameters():
            p.requires_grad = False

    def configure_trainable_stage(self, stage: int) -> None:
        """Set requires_grad cleanly for Stage 1, 2, 3, or 4."""
        for p in self.parameters():
            p.requires_grad = False

        def unfreeze(mod: Optional[nn.Module]) -> None:
            if mod is None:
                return
            for p in mod.parameters():
                p.requires_grad = True

        def unfreeze_shallow_lora() -> None:
            for name, p in self.backbone.shallow_layers.named_parameters():
                if "lora_" in name or "norm" in name:
                    p.requires_grad = True
            unfreeze(self.backbone.mid_norm)

        if stage == 1:
            # Stage 1: Hear speech (User Linear + L1-20 LoRA + JEPA Predictor + Text Head)
            unfreeze(self.frontend.linear_user)
            unfreeze(self.frontend.input_norm)
            unfreeze_shallow_lora()
            unfreeze(self.heads.text_head)
            if self.jepa is not None:
                unfreeze(self.jepa.predictor)
        elif stage == 2:
            # Stage 2: Speak continuously (System Linear + MeanFlow + Speech Activity Head)
            unfreeze(self.frontend.linear_sys)
            unfreeze(self.meanflow)
            unfreeze(self.heads.activity_head)
            unfreeze_shallow_lora()
        elif stage == 3:
            # Stage 3: Full-duplex three-stream joint fine-tuning + JEPA + Turn-taking
            unfreeze(self.frontend.linear_user)
            unfreeze(self.frontend.linear_sys)
            unfreeze(self.frontend.input_norm)
            unfreeze_shallow_lora()
            unfreeze(self.heads)
            unfreeze(self.meanflow)
            if self.jepa is not None:
                unfreeze(self.jepa.predictor)
        elif stage == 4:
            # Stage 4: Interaction policy optimization (freeze acoustic generation path)
            unfreeze(self.heads)
        else:
            raise ValueError(f"Expected stage in {{1, 2, 3, 4}}, got {stage}")

        # Guarantee EMA target and Stage-0 Vocoder remain strictly frozen
        self.freeze_vocoder()
        if self.jepa is not None:
            for mod in (
                self.jepa.ema_linear_user,
                self.jepa.ema_input_norm,
                self.jepa.ema_shallow_layers,
                self.jepa.ema_mid_norm,
            ):
                for p in mod.parameters():
                    p.requires_grad = False

    def update_jepa_ema(self) -> None:
        """Advance stop-gradient EMA teacher after each optimizer step."""
        if self.jepa is not None:
            self.jepa.update_ema(
                self.frontend.linear_user,
                self.frontend.input_norm,
                self.backbone.shallow_layers,
                self.backbone.mid_norm,
            )

    def prune_jepa_for_inference(self) -> None:
        """Delete JEPA Predictor and EMA Target permanently for zero-overhead inference."""
        self.jepa = None

    def forward_train(
        self,
        user_mel: torch.Tensor,                              # [B, K, 8, 80] (mixed mic Mel)
        sys_prev_mel: Optional[torch.Tensor] = None,         # [B, K, 8, 80] (actual played prev Mel)
        text_prev_ids: Optional[torch.Tensor] = None,        # [B, K] previous committed tokens
        target_text_ids: Optional[torch.Tensor] = None,      # [B, K] target text (-100 ignored)
        target_sys_mel: Optional[torch.Tensor] = None,       # [B, K, 8, 80] target system Mel
        target_activity: Optional[torch.Tensor] = None,      # [B, K] {0, 1}
        target_turn: Optional[torch.Tensor] = None,          # [B, K] {0, 1, 2} (-100 ignored)
        clean_user_mel: Optional[torch.Tensor] = None,       # [B, K, 8, 80] clean user-only Mel for EMA
        valid_mask: Optional[torch.Tensor] = None,           # [B, K] non-padding ticks
        sys_history_noise_std: float = 0.0,                  # Diffusion Forcing noise on sys_prev_mel
        use_jepa: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Parallel teacher-forcing forward pass supporting Stage 1, 2, 3, and 4."""
        if sys_prev_mel is not None and sys_history_noise_std > 0.0 and self.training:
            sys_in = sys_prev_mel + torch.randn_like(sys_prev_mel) * sys_history_noise_std
        else:
            sys_in = sys_prev_mel

        # M1: Three-stream single-position fusion -> [B, K, d]
        e = self.frontend(user_mel, mel_sys=sys_in, text_ids=text_prev_ids)

        # M2: Unified Causal LLM -> h_mid [B, K, d], h_top [B, K, d]
        h_mid, h_top, _ = self.backbone(e, past_kvs=None)

        # M3: Three decoupled heads
        decisions = self.heads(h_top)
        losses = self.heads.compute_losses(
            decisions,
            target_text=target_text_ids,
            target_activity=target_activity,
            target_turn=target_turn,
            valid_mask=valid_mask,
        )

        # M2B: Training-only Clean-User Causal JEPA
        if use_jepa and self.jepa is not None and clean_user_mel is not None:
            jepa_out = self.jepa.compute_loss(h_mid, clean_user_mel, valid_mask=valid_mask)
            losses.update(jepa_out)
        else:
            losses["loss_jepa"] = h_top.new_tensor(0.0)
            losses["jepa_target_std"] = h_top.new_tensor(0.0)

        # M4: One-Step MeanFlow Speech Head in 8x80 Mel space
        if target_sys_mel is not None:
            # Condition MeanFlow on target text tokens (replacing ignored -100 with text_pad_id)
            if target_text_ids is not None:
                cond_ids = target_text_ids.clamp_min(0)
                cond_ids = torch.where(
                    target_text_ids >= 0,
                    cond_ids,
                    torch.full_like(cond_ids, self.cfg.text_pad_id),
                )
            else:
                cond_ids = torch.full(h_top.shape[:2], self.cfg.text_pad_id, device=h_top.device, dtype=torch.long)
            z_emb = self.frontend.text_embed(cond_ids)

            if target_activity is not None and valid_mask is not None:
                act_mask = (target_activity > 0.5) & (valid_mask > 0.5)
            elif target_activity is not None:
                act_mask = target_activity > 0.5
            else:
                act_mask = valid_mask

            mf_out = self.meanflow.compute_loss(
                h_k=h_top,
                z_emb=z_emb,
                target_mel=target_sys_mel,
                activity_mask=act_mask,
                prev_mel=sys_in,
            )
            losses.update(mf_out)
        else:
            losses["loss_mf"] = h_top.new_tensor(0.0)
            losses["loss_spectral"] = h_top.new_tensor(0.0)

        # Combined Stage 3 objective
        losses["loss_total"] = (
            self.cfg.lambda_text * losses["loss_text"]
            + self.cfg.lambda_mf * losses["loss_mf"]
            + self.cfg.lambda_jepa * losses["loss_jepa"]
            + self.cfg.lambda_activity * losses["loss_activity"]
            + self.cfg.lambda_turn * losses["loss_turn"]
            + self.cfg.lambda_spectral * losses["loss_spectral"]
        )
        return losses

    @torch.no_grad()
    def init_streaming_state(self, device: torch.device, dtype: torch.dtype = torch.float32) -> StreamingState:
        """Create initial batch-1 state for real-time 80 ms full-duplex inference."""
        return StreamingState(
            mel_cache=self.mel_extractor.init_cache(1, device=device, dtype=dtype),
            kv_cache=None,
            vocoder_state=None,
            prev_play_mel=torch.zeros(1, self.cfg.audio.patch_frames, self.cfg.audio.n_mels, device=device, dtype=dtype),
            prev_text_id=torch.tensor([self.cfg.eop_token_id], device=device, dtype=torch.long),
            controller=PlaybackController(
                PlaybackConfig(
                    tick_samples=self.cfg.audio.tick_samples,
                    patch_frames=self.cfg.audio.patch_frames,
                    n_mels=self.cfg.audio.n_mels,
                )
            ),
        )

    @torch.no_grad()
    def infer_tick(
        self,
        mic_pcm_tick: torch.Tensor,
        state: StreamingState,
        meanflow_steps: int = 1,
    ) -> Tuple[np.ndarray, int, str, StreamingState]:
        """Execute a single 80 ms (12.5 Hz) real-time full-duplex tick (batch=1).

        Args:
            mic_pcm_tick: [1, 1920] float32 microphone PCM from current 80 ms window.
            state:        StreamingState carrying all incremental caches.
            meanflow_steps: 1 (default one-step) or 2+ for diagnostic comparison.

        Returns:
            played_pcm: [1920] float32 audio sent to speaker.
            z_k:        Committed text token ID for tick k.
            action:     PlaybackController action ("SPEAK" / "FADE_OUT_STOP" / "SILENT").
            new_state:  Updated StreamingState for tick k+1.
        """
        # M1: Causal Mel [1, 1920] -> [1, 8, 80] + three-stream single-position sum -> [1, 1, d]
        user_mel, new_mel_cache = self.mel_extractor.step_tick(mic_pcm_tick, cache=state.mel_cache, normalize=True)
        e_k = self.frontend(
            mel_user=user_mel.unsqueeze(1),
            mel_sys=state.prev_play_mel.unsqueeze(1),
            text_ids=state.prev_text_id.unsqueeze(1),
        )

        # M2: Unified Causal LLM single-step decode with Unified KV Cache (JEPA not executed)
        _, h_top, new_kv_cache = self.backbone(e_k, past_kvs=state.kv_cache)
        h_k = h_top[:, 0, :]  # [1, d]

        # M3: Decoupled decision heads
        decisions = self.heads(h_top)
        z_k_tensor = decisions.text_logits[:, 0, :].argmax(dim=-1)          # [1]
        p_act = float(torch.sigmoid(decisions.activity_logits[0, 0, 0]).item())
        turn_probs = torch.softmax(decisions.turn_logits[0, 0], dim=-1)
        p_turn_yield = float(turn_probs[-1].item())                         # Class 2: YIELD_INTERRUPT

        # M4: One-Step MeanFlow sampling -> predicted normalized Mel [1, 8, 80]
        z_emb = self.frontend.text_embed(z_k_tensor)                        # [1, d]
        lookback = (
            state.prev_play_mel[:, -self.meanflow.lookback_frames :, :]
            if self.meanflow.use_lookback
            else None
        )
        pred_mel_norm = self.meanflow.sample(h_k, z_emb, lookback_mel=lookback, n_steps=meanflow_steps)

        # M5A: Denormalize Mel & synthesize candidate 80 ms PCM via frozen Stage-0 Causal Vocoder
        pred_mel_raw = self.mel_extractor.denormalize(pred_mel_norm)
        cand_pcm, new_voc_state = self.vocoder.step_tick(pred_mel_raw, state=state.vocoder_state)

        # M5B: Playback Controller -> actual speaker output + actual played Mel feedback
        played_pcm, feedback_mel_np, action = state.controller.step(
            candidate_pcm=cand_pcm[0].cpu().numpy(),
            candidate_mel=pred_mel_norm[0].cpu().numpy(),
            p_activity=p_act,
            p_turn_yield=p_turn_yield,
        )
        next_play_mel = torch.from_numpy(feedback_mel_np).unsqueeze(0).to(
            device=mic_pcm_tick.device, dtype=mic_pcm_tick.dtype
        )

        new_state = StreamingState(
            mel_cache=new_mel_cache,
            kv_cache=new_kv_cache,
            vocoder_state=new_voc_state,
            prev_play_mel=next_play_mel,
            prev_text_id=z_k_tensor,
            controller=state.controller,
        )
        return played_pcm, int(z_k_tensor.item()), action, new_state
