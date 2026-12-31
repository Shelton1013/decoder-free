#!/usr/bin/env python3
"""Zero-Training-Cost Diagnostic Evaluation Suite for P0-2 Codec-Free Streaming TTS.

Implements four controlled diagnostics to disentangle text conditioning, autoregressive
drift, long-horizon stability, and streaming vocoder boundary effects:

  - Experiment A (Text Reliance Test, R_text):
      Fixes identical acoustic history, speaker reference, and random noise while
      swapping (Correct Text, Wrong Text, Empty Text). Measures both MeanFlow/VAE
      training loss jump and 1-step teacher-forced Mel L1 error jump:
        R_text = (L_wrong - L_correct) / L_correct

  - Experiment B (Autoregressive Error Accumulation / Scheduled Rollout):
      Evaluates Mel L1, 85 ms seam jump ratio, and whole-utterance Vocos -> Whisper WER
      across 4 autoregressive rollout horizons:
        1) Teacher Forcing (W = 1, 100% ground-truth history)
        2) Short Rollout   (W = 4 ticks = 0.34 s autonomous blocks)
        3) Medium Rollout  (W = 16 ticks = 1.37 s autonomous blocks)
        4) Full Rollout    (W = inf, free-running from <BOS_AUDIO>)

  - Experiment C (Length-Bucketed Long-Utterance Evaluation):
      Stratifies test-clean utterances into 0-5 s, 5-10 s, 10-20 s, and 20-30 s buckets
      (no 13.6 s truncation), reporting Whisper WER, Speaker Similarity (ECAPA / WavLM),
      n-gram / runaway Repetition Rate, and Early-Stop Rate.

  - Experiment D (Optional Step-2 Streaming Sliding-Window Vocos Check):
      Compares whole-utterance Vocos decode vs sliding-window [29 past + 8 center + 29 future]
      center-cropped 2048-sample streaming Vocos decode vs naive 8-frame independent decode.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from jepa_duplex.data_p0 import normalize_english_text, resample_to_24k
from jepa_duplex.data_p0_tts import (
    LibriTTSRItem,
    P0TTSDataset,
    VocosMelHelper,
    collate_p0_tts,
    fit_or_load_vocos_mvn,
    load_libritts_r_manifest,
)
from jepa_duplex.qwen_p0_tts import QwenCodecFreeTTSModel, QwenTTSConfig, TrueMELLEHead


def set_all_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_wer_list(refs: List[str], hyps: List[str]) -> float:
    norm_refs = [normalize_english_text(r) for r in refs]
    norm_hyps = [normalize_english_text(h) for h in hyps]
    try:
        import jiwer

        return float(jiwer.wer(norm_refs, norm_hyps))
    except ImportError:
        err, words = 0, 0
        for r, h in zip(norm_refs, norm_hyps):
            rw, hw = r.split(), h.split()
            words += max(len(rw), 1)
            dp = list(range(len(hw) + 1))
            for i in range(1, len(rw) + 1):
                prev, dp[0] = dp[0], i
                for j in range(1, len(hw) + 1):
                    cur = dp[j]
                    dp[j] = prev if rw[i - 1] == hw[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
                    prev = cur
            err += dp[-1]
        return float(err) / max(words, 1)


def has_ngram_repetition(norm_hyp: str, n: int = 3, max_repeats: int = 3) -> bool:
    """Detect pathological 3-gram repetition loops in transcribed text."""
    words = norm_hyp.split()
    if len(words) < n * max_repeats:
        return False
    counts: Dict[Tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        ng = tuple(words[i : i + n])
        counts[ng] = counts.get(ng, 0) + 1
        if counts[ng] >= max_repeats:
            return True
    return False


def compute_seam_jump_ratio(mel_seq: torch.Tensor, patch_frames: int = 8) -> float:
    flat = mel_seq.reshape(-1, mel_seq.size(-1))
    if flat.size(0) <= patch_frames:
        return 1.0
    diffs = (flat[1:] - flat[:-1]).abs().mean(dim=-1)
    seam_idx = torch.arange(patch_frames - 1, diffs.size(0), patch_frames, device=mel_seq.device)
    mask = torch.zeros_like(diffs, dtype=torch.bool)
    mask[seam_idx] = True
    seam = float(diffs[mask].mean().item())
    intra = float(diffs[~mask].mean().item())
    return seam / max(intra, 1e-6)


class LocalWhisperASR:
    def __init__(self, whisper_path: str, device: torch.device):
        self.whisper_path = whisper_path
        self.device = device
        self.model = None
        self.processor = None

    def transcribe_batch(self, wavs_24k: List[np.ndarray]) -> List[str]:
        if not self.whisper_path or not os.path.exists(self.whisper_path):
            return [""] * len(wavs_24k)
        if self.model is None:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(self.whisper_path)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.whisper_path, dtype=torch.bfloat16
            ).to(self.device)
            self.model.eval()
        outs: List[str] = []
        with torch.no_grad():
            for wav in wavs_24k:
                wav_16k = resample_to_24k(wav, 24_000, 16_000)
                inp = self.processor(wav_16k, sampling_rate=16_000, return_tensors="pt")
                feats = inp.input_features.to(self.device, dtype=torch.bfloat16)
                gen_ids = self.model.generate(feats, language="en", task="transcribe", max_new_tokens=192)
                txt = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
                outs.append(normalize_english_text(txt))
        return outs


class LocalSpeakerSimEvaluator:
    """Computes cosine speaker similarity using cached SpeechBrain ECAPA or WavLM-base-plus."""

    def __init__(self, hf_cache_root: str, device: torch.device):
        self.device = device
        self.backend = "none"
        self.ecapa = None
        self.wavlm = None
        self.wavlm_fe = None

        ecapa_snaps = sorted(
            glob.glob(os.path.join(hf_cache_root, "models--speechbrain--spkrec-ecapa-voxceleb", "snapshots", "*"))
        )
        wavlm_snaps = sorted(
            glob.glob(os.path.join(hf_cache_root, "models--microsoft--wavlm-base-plus", "snapshots", "*"))
        )

        if ecapa_snaps:
            try:
                from speechbrain.inference.speaker import EncoderClassifier

                self.ecapa = EncoderClassifier.from_hparams(
                    source=ecapa_snaps[-1], run_opts={"device": str(device)}
                )
                self.backend = "ecapa-voxceleb"
                return
            except Exception:
                pass

        if wavlm_snaps:
            try:
                from transformers import AutoFeatureExtractor, AutoModel

                self.wavlm_fe = AutoFeatureExtractor.from_pretrained(wavlm_snaps[-1])
                self.wavlm = AutoModel.from_pretrained(wavlm_snaps[-1]).to(device).eval()
                self.backend = "wavlm-base-plus"
                return
            except Exception:
                pass

    @torch.no_grad()
    def embed_24k(self, wav_24k: np.ndarray) -> Optional[torch.Tensor]:
        wav_16k = resample_to_24k(wav_24k, 24_000, 16_000)
        if len(wav_16k) < 1600:
            wav_16k = np.pad(wav_16k, (0, 1600 - len(wav_16k)))
        if self.backend == "ecapa-voxceleb" and self.ecapa is not None:
            t = torch.from_numpy(wav_16k).unsqueeze(0).to(self.device)
            emb = self.ecapa.encode_batch(t).reshape(-1).float()
            return F.normalize(emb, dim=0)
        if self.backend == "wavlm-base-plus" and self.wavlm is not None and self.wavlm_fe is not None:
            inp = self.wavlm_fe(wav_16k, sampling_rate=16_000, return_tensors="pt")
            vals = inp.input_values.to(self.device)
            out = self.wavlm(vals).last_hidden_state[0].mean(dim=0).float()
            return F.normalize(out, dim=0)
        return None

    def similarity(self, ref_wav_24k: np.ndarray, syn_wav_24k: np.ndarray) -> Optional[float]:
        e1 = self.embed_24k(ref_wav_24k)
        e2 = self.embed_24k(syn_wav_24k)
        if e1 is None or e2 is None:
            return None
        return float((e1 * e2).sum().item())


@torch.no_grad()
def teacher_forced_onestep_mel_l1(
    model: QwenCodecFreeTTSModel,
    text: str,
    ref_mel: torch.Tensor,     # [R, pf, 100]
    target_mel: torch.Tensor,  # [K, pf, 100]
    seed: int,
    ref_text: str = "",
) -> float:
    """1-step Mel L1 under identical ground-truth history M_{<k} and fixed sampling noise."""
    model.eval()
    device = target_mel.device
    inner = model._inner_transformer()
    llm_dtype = inner.embed_tokens.weight.dtype
    k_len = target_mel.size(0)

    set_all_seeds(seed - 1)
    r_emb = model.project_mel(ref_mel.unsqueeze(0))[0]
    bos_emb = model.bos_audio_embed.to(llm_dtype)
    prefix = model._build_prefix_with_bos(text, r_emb, bos_emb, device, ref_text=ref_text)
    ar_in = model._prepare_ar_feedback_mel(target_mel)
    set_all_seeds(seed - 2)
    ar_emb = model.project_mel(ar_in.unsqueeze(0))[0]
    seq = torch.cat([prefix, ar_emb[: max(k_len - 1, 0)]], dim=0).unsqueeze(0)

    out = inner(inputs_embeds=seq, use_cache=False)
    st = prefix.size(0) - 1
    h_flat = out.last_hidden_state[0, st : st + k_len].float()

    lb_n = model.cfg.lookback_frames
    lb = torch.zeros((k_len, lb_n, model.cfg.n_mels), device=device, dtype=torch.float32)
    if k_len > 1:
        lb[1:] = ar_in[: k_len - 1, -lb_n :, :].float()

    set_all_seeds(seed)
    if model.cfg.head_type == "temporal_mf":
        m_pred = model.speech_head.sample(h_flat, lookback_mel=lb, n_steps=1, temp=1.0)
        m_pre = m_pred
    elif model.cfg.head_type == "melle":
        assert isinstance(model.speech_head, TrueMELLEHead)
        m_pre = model.speech_head.sample_step(h_flat, temp=0.8)
        m_pred = model.speech_head.apply_postnet_single(m_pre)
    else:
        m_pred = model.speech_head.sample(
            h_flat, n_steps=1, temp=0.8 if model.cfg.head_type == "vae" else 1.0
        )
        m_pre = m_pred
    return (
        float(F.l1_loss(m_pred, target_mel.float()).item()),
        float(F.l1_loss(m_pre, target_mel.float()).item()),
    )


@torch.no_grad()
def run_exp_a_text_reliance(
    model: QwenCodecFreeTTSModel,
    ds: P0TTSDataset,
    device: torch.device,
    n_utts: int = 48,
    base_seed: int = 2026,
) -> Dict[str, float]:
    """Experiment A: Text Reliance R_text comparing Correct vs Wrong vs Empty text."""
    model.eval()
    n = min(n_utts, len(ds))
    loss_c, loss_w, loss_e = [], [], []
    mel_c, mel_w, mel_e = [], [], []
    mel_pre_c, mel_pre_w, mel_pre_e = [], [], []

    for idx in range(n):
        sample = ds[idx]
        wrong_sample = ds[(idx + len(ds) // 2) % len(ds)]
        batch = collate_p0_tts([sample])
        ref_mel = batch["ref_mel"].to(device)
        ref_lens = batch["ref_lens"].to(device)
        tgt_mel = batch["target_mel"].to(device)
        tgt_lens = batch["target_lens"].to(device)
        valid_mask = batch["target_valid_mask"].to(device)

        s_seed = base_seed + idx * 17
        ref_txt = str(sample.get("ref_text", ""))
        variants = [str(sample["text"]), str(wrong_sample["text"]), ""]
        losses, mels, mels_pre = [], [], []
        for txt in variants:
            set_all_seeds(s_seed)
            out = model.forward_train(
                texts=[txt],
                ref_mel=ref_mel,
                ref_lens=ref_lens,
                target_mel=tgt_mel,
                target_lens=tgt_lens,
                target_valid_mask=valid_mask,
                ref_texts=[ref_txt],
                ref_truncated=batch["ref_truncated"].to(device) if "ref_truncated" in batch else None,
                jepa_weight_scale=0.0,
            )
            losses.append(float(out["loss_speech"].item()))
            l1_final, l1_causal_pre = teacher_forced_onestep_mel_l1(
                model, txt, ref_mel[0], tgt_mel[0], seed=s_seed + 999, ref_text=ref_txt
            )
            mels.append(l1_final)
            mels_pre.append(l1_causal_pre)

        loss_c.append(losses[0])
        loss_w.append(losses[1])
        loss_e.append(losses[2])
        mel_c.append(mels[0])
        mel_w.append(mels[1])
        mel_e.append(mels[2])
        mel_pre_c.append(mels_pre[0])
        mel_pre_w.append(mels_pre[1])
        mel_pre_e.append(mels_pre[2])

    lc, lw, le = float(np.mean(loss_c)), float(np.mean(loss_w)), float(np.mean(loss_e))
    mc, mw, me = float(np.mean(mel_c)), float(np.mean(mel_w)), float(np.mean(mel_e))
    pc, pw, pe = float(np.mean(mel_pre_c)), float(np.mean(mel_pre_w)), float(np.mean(mel_pre_e))
    return {
        "n_utterances": n,
        "loss_correct": round(lc, 5),
        "loss_wrong": round(lw, 5),
        "loss_empty": round(le, 5),
        "R_text_loss_wrong": round((lw - lc) / max(lc, 1e-6), 5),
        "R_text_loss_empty": round((le - lc) / max(lc, 1e-6), 5),
        "mel_l1_correct": round(mc, 5),
        "mel_l1_wrong": round(mw, 5),
        "mel_l1_empty": round(me, 5),
        "R_text_mel_wrong": round((mw - mc) / max(mc, 1e-6), 5),
        "R_text_mel_empty": round((me - mc) / max(mc, 1e-6), 5),
        "mel_l1_causal_pre_postnet_correct": round(pc, 5),
        "mel_l1_causal_pre_postnet_wrong": round(pw, 5),
        "mel_l1_causal_pre_postnet_empty": round(pe, 5),
        "R_text_mel_causal_pre_postnet_wrong": round((pw - pc) / max(pc, 1e-6), 5),
        "R_text_mel_causal_pre_postnet_empty": round((pe - pc) / max(pc, 1e-6), 5),
    }


@torch.no_grad()
def scheduled_window_rollout(
    model: QwenCodecFreeTTSModel,
    text: str,
    ref_mel: torch.Tensor,     # [R, pf, 100]
    target_mel: torch.Tensor,  # [K, pf, 100]
    window_size: int,          # 1 (TF), 4*s (Short), 16*s (Medium), or >=K (Full over K ticks)
    n_steps: int = 1,
    seed: int = 42,
    ref_text: str = "",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate (final_mel, causal_pre_postnet_mel) of shape [K, pf, 100]."""
    model.eval()
    set_all_seeds(seed)
    device = target_mel.device
    inner = model._inner_transformer()
    llm_dtype = inner.embed_tokens.weight.dtype
    k_len = target_mel.size(0)
    lb_n = model.cfg.lookback_frames
    temp = 0.8 if model.cfg.head_type in ("vae", "melle") else 1.0

    r_emb_1d = model.project_mel(ref_mel.unsqueeze(0))[0]
    bos_emb = model.bos_audio_embed.to(llm_dtype)
    prefix_1d = model._build_prefix_with_bos(text, r_emb_1d, bos_emb, device, ref_text=ref_text)
    ar_in = model._prepare_ar_feedback_mel(target_mel)

    if window_size == 1:
        ar_emb = model.project_mel(ar_in.unsqueeze(0))[0]
        seq = torch.cat([prefix_1d, ar_emb[: max(k_len - 1, 0)]], dim=0).unsqueeze(0)
        out = inner(inputs_embeds=seq, use_cache=False)
        st = prefix_1d.size(0) - 1
        h_flat = out.last_hidden_state[0, st : st + k_len].float()
        lb = torch.zeros((k_len, lb_n, model.cfg.n_mels), device=device, dtype=torch.float32)
        if k_len > 1:
            lb[1:] = ar_in[: k_len - 1, -lb_n :, :].float()
        if model.cfg.head_type == "temporal_mf":
            preds = model.speech_head.sample(h_flat, lookback_mel=lb, n_steps=n_steps, temp=temp).clamp(-5.0, 5.0)
            return preds, preds
        if model.cfg.head_type == "melle":
            assert isinstance(model.speech_head, TrueMELLEHead)
            pre = model.speech_head.sample_step(h_flat, temp=temp).clamp(-5.0, 5.0)
            fin = model.speech_head.apply_postnet_single(pre).clamp(-5.0, 5.0)
            return fin, pre
        preds = model.speech_head.sample(h_flat, n_steps=n_steps, temp=temp).clamp(-5.0, 5.0)
        return preds, preds

    prefix = prefix_1d.unsqueeze(0)
    gt_ar_emb = model.project_mel(ar_in.unsqueeze(0))  # [1, K, d]

    preds_list: List[torch.Tensor] = []
    for b0 in range(0, k_len, window_size):
        b_end = min(b0 + window_size, k_len)
        if b0 == 0:
            prefill = prefix
            prev_lb = torch.zeros((1, lb_n, model.cfg.n_mels), device=device, dtype=torch.float32)
        else:
            prefill = torch.cat([prefix, gt_ar_emb[:, :b0]], dim=1)
            prev_lb = ar_in[b0 - 1 : b0, -lb_n :, :].float()

        out = inner(inputs_embeds=prefill, use_cache=True)
        past_kv = out.past_key_values
        h_k = out.last_hidden_state[:, -1, :].float()

        for k in range(b0, b_end):
            if model.cfg.head_type == "melle":
                assert isinstance(model.speech_head, TrueMELLEHead)
                m_k = model.speech_head.sample_step(h_k, temp=temp)
            elif model.cfg.head_type == "temporal_mf":
                m_k = model.speech_head.sample(h_k, lookback_mel=prev_lb, n_steps=n_steps, temp=temp)
            else:
                m_k = model.speech_head.sample(h_k, n_steps=n_steps, temp=temp)
            m_k = m_k.clamp(-5.0, 5.0)
            preds_list.append(m_k[0])
            if k + 1 < b_end:
                m_k_ar = model._prepare_ar_feedback_mel(m_k)
                prev_lb = m_k_ar[:, -lb_n :, :]
                nxt = model.project_mel(m_k_ar.unsqueeze(1))
                out = inner(inputs_embeds=nxt, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                h_k = out.last_hidden_state[:, -1, :].float()

    mel_pre = torch.stack(preds_list, dim=0)
    if model.cfg.head_type == "melle":
        assert isinstance(model.speech_head, TrueMELLEHead)
        mel_fin = model.speech_head.apply_postnet_single(mel_pre).clamp(-5.0, 5.0)
        return mel_fin, mel_pre
    return mel_pre, mel_pre


@torch.no_grad()
def run_exp_b_rollout_accumulation(
    model: QwenCodecFreeTTSModel,
    ds: P0TTSDataset,
    vocos: VocosMelHelper,
    mvn,
    asr: LocalWhisperASR,
    device: torch.device,
    n_utts: int = 24,
) -> Dict[str, object]:
    """Experiment B: Compare TF (W=1) vs Short (W=4) vs Medium (W=16) vs Full Rollout."""
    mvn_mean = torch.from_numpy(mvn.mean).to(device)
    mvn_std = torch.from_numpy(mvn.std).to(device)
    n = min(n_utts, len(ds))
    pf = model.cfg.patch_frames
    s_fac = max(1, 8 // pf)
    modes = [
        ("teacher_forcing_w1", 1),
        ("short_rollout_w4", 4 * s_fac),
        ("medium_rollout_w16", 16 * s_fac),
        ("full_rollout_oracle_len", 10_000),
    ]
    results: Dict[str, object] = {}

    for name, w in modes:
        l1s, l1s_pre, seams, refs, wavs = [], [], [], [], []
        for idx in range(n):
            s = ds[idx]
            ref_mel = s["ref_mel"].to(device)
            tgt_mel = s["target_mel"].to(device)
            pred_norm, pred_pre = scheduled_window_rollout(
                model,
                str(s["text"]),
                ref_mel,
                tgt_mel,
                window_size=w,
                seed=100 + idx,
                ref_text=str(s.get("ref_text", "")),
            )
            l1s.append(float(F.l1_loss(pred_norm.float(), tgt_mel.float()).item()))
            l1s_pre.append(float(F.l1_loss(pred_pre.float(), tgt_mel.float()).item()))
            seams.append(compute_seam_jump_ratio(pred_norm, patch_frames=pf))
            wav_t = vocos.patches_to_wav(pred_norm * mvn_std + mvn_mean).cpu().numpy()
            wavs.append(np.clip(wav_t, -0.99, 0.99).astype(np.float32))
            refs.append(str(s["norm_text"]))

        hyps = asr.transcribe_batch(wavs)
        wer = round(compute_wer_list(refs, hyps) * 100.0, 2) if any(hyps) else -1.0
        results[name] = {
            "mel_l1": round(float(np.mean(l1s)), 4),
            "mel_l1_causal_pre_postnet": round(float(np.mean(l1s_pre)), 4),
            "mean_seam_jump_ratio": round(float(np.mean(seams)), 3),
            "whisper_wer": wer,
        }
    return results


@torch.no_grad()
def run_exp_c_length_buckets(
    model: QwenCodecFreeTTSModel,
    items: List[LibriTTSRItem],
    vocos_dir: str,
    vocos: VocosMelHelper,
    mvn,
    asr: LocalWhisperASR,
    spk_sim: LocalSpeakerSimEvaluator,
    device: torch.device,
    n_per_bucket: int = 16,
) -> Dict[str, object]:
    """Experiment C: Stratified evaluation across 0-5s, 5-10s, 10-20s, and 20-30s buckets."""
    pf = model.cfg.patch_frames
    s_fac = max(1, 8 // pf)
    long_ds = P0TTSDataset(
        items,
        vocos_dir=vocos_dir,
        mvn=mvn,
        max_target_ticks=360 * s_fac,
        deterministic_eval=True,
        patch_frames=pf,
        full_ref_utterance=(model.cfg.prompt_order == "melle_icl"),
    )
    mvn_mean = torch.from_numpy(mvn.mean).to(device)
    mvn_std = torch.from_numpy(mvn.std).to(device)

    buckets: List[Tuple[str, float, float]] = [
        ("0_5s", 0.0, 5.0),
        ("5_10s", 5.0, 10.0),
        ("10_20s", 10.0, 20.0),
        ("20_30s", 20.0, 35.0),
    ]
    bucket_indices: Dict[str, List[int]] = {b[0]: [] for b in buckets}

    for idx, it in enumerate(items):
        if all(len(v) >= n_per_bucket for v in bucket_indices.values()):
            break
        try:
            info = sf.info(it.wav_path)
            dur = float(info.frames) / float(info.samplerate)
        except Exception:
            continue
        for b_name, lo, hi in buckets:
            if lo <= dur < hi and len(bucket_indices[b_name]) < n_per_bucket:
                bucket_indices[b_name].append(idx)
                break

    out_buckets: Dict[str, object] = {"speaker_sim_backend": spk_sim.backend}
    for b_name, _, _ in buckets:
        idxs = bucket_indices[b_name]
        if not idxs:
            out_buckets[b_name] = {"count": 0}
            continue
        refs, wavs, sims = [], [], []
        early_stops, runaway_lens = 0, 0
        for idx in idxs:
            s = long_ds[idx]
            ref_mel = s["ref_mel"].to(device)
            k_true = int(s["target_mel"].shape[0])
            max_gen = min(380 * s_fac, max(int(k_true * 1.6) + 12 * s_fac, 40 * s_fac))
            mel_norm, _ = model.synthesize_mel(
                text=str(s["text"]),
                ref_mel=ref_mel,
                n_steps=1,
                max_ticks=max_gen,
                min_ticks=max(5, 5 * s_fac),
                temp=0.8 if model.cfg.head_type in ("vae", "melle") else 1.0,
                ref_text=str(s.get("ref_text", "")),
            )
            k_gen = int(mel_norm.size(0))
            if k_gen < int(0.70 * k_true):
                early_stops += 1
            if k_gen >= max_gen or k_gen > int(1.45 * k_true) + 6:
                runaway_lens += 1

            syn_wav = vocos.patches_to_wav(mel_norm * mvn_std + mvn_mean).cpu().numpy()
            syn_wav = np.clip(syn_wav, -0.99, 0.99).astype(np.float32)
            ref_wav = vocos.patches_to_wav(ref_mel * mvn_std + mvn_mean).cpu().numpy()
            sim_val = spk_sim.similarity(ref_wav, syn_wav)
            if sim_val is not None:
                sims.append(sim_val)

            refs.append(str(s["norm_text"]))
            wavs.append(syn_wav)

        hyps = asr.transcribe_batch(wavs)
        rep_cnt = sum(
            1 for i, h in enumerate(hyps)
            if has_ngram_repetition(h)
        )
        # Combine text 3-gram loop or acoustic runaway length into repetition/loop rate
        wer = round(compute_wer_list(refs, hyps) * 100.0, 2) if any(hyps) else -1.0
        out_buckets[b_name] = {
            "count": len(idxs),
            "whisper_wer": wer,
            "speaker_sim": round(float(np.mean(sims)), 4) if sims else None,
            "ngram_repetition_rate": round(100.0 * rep_cnt / len(idxs), 2),
            "length_runaway_rate": round(100.0 * runaway_lens / len(idxs), 2),
            "early_stop_rate": round(100.0 * early_stops / len(idxs), 2),
        }
    return out_buckets


@torch.no_grad()
def streaming_sliding_window_vocos(
    vocos: VocosMelHelper,
    patches_raw: torch.Tensor,  # [K, 8, 100]
    ctx_frames: int = 29,       # 27 ConvNeXt RF + 2 iSTFT overlap frames
) -> np.ndarray:
    """Step-2 Streaming Vocos simulation: [29 past | 8 current | 29 future] -> center 2048 PCM crop."""
    k_ticks, pf, n_mels = patches_raw.shape
    hop = vocos.hop_length
    full_mel = patches_raw.reshape(k_ticks * pf, n_mels)  # [T, 100]
    # Replicate-pad edges by ctx_frames
    left = full_mel[:1].expand(ctx_frames, -1)
    right = full_mel[-1:].expand(ctx_frames, -1)
    padded = torch.cat([left, full_mel, right], dim=0)    # [T + 2*ctx, 100]

    pcm_chunks: List[np.ndarray] = []
    start_pcm = ctx_frames * hop
    end_pcm = (ctx_frames + pf) * hop  # exact 8 * 256 = 2048 samples per tick
    for k in range(k_ticks):
        f0 = k * pf
        win = padded[f0 : f0 + ctx_frames + pf + ctx_frames]  # [66, 100]
        mel_bmt = win.transpose(0, 1).unsqueeze(0).to(vocos.device)
        wav_win = vocos.vocos.decode(mel_bmt)[0]
        pcm_chunks.append(wav_win[start_pcm:end_pcm].cpu().numpy())
    return np.concatenate(pcm_chunks, axis=0)


@torch.no_grad()
def run_exp_d_streaming_vocos_check(
    ds: P0TTSDataset,
    vocos: VocosMelHelper,
    mvn,
    asr: LocalWhisperASR,
    device: torch.device,
    n_utts: int = 16,
) -> Dict[str, object]:
    """Compare Whole-Utterance Vocos vs Sliding-Window [29+8+29] Center-Crop vs Naive 8-Frame Decode on GT Mel."""
    mvn_mean = torch.from_numpy(mvn.mean).to(device)
    mvn_std = torch.from_numpy(mvn.std).to(device)
    n = min(n_utts, len(ds))
    refs, wav_whole, wav_slide, wav_naive = [], [], [], []
    snr_slide_vs_whole: List[float] = []

    for idx in range(n):
        s = ds[idx]
        raw_patches = s["target_mel"].to(device) * mvn_std + mvn_mean  # [K, 8, 100]
        w_full = vocos.patches_to_wav(raw_patches).cpu().numpy()
        w_sw = streaming_sliding_window_vocos(vocos, raw_patches, ctx_frames=29)

        # Naive independent 8-frame decode (demonstrates (8-1)*256 = 1792 sample truncation & RF loss)
        naive_chunks = []
        for k in range(raw_patches.size(0)):
            mb = raw_patches[k].transpose(0, 1).unsqueeze(0).to(vocos.device)
            naive_chunks.append(vocos.vocos.decode(mb)[0].cpu().numpy())
        w_nv = np.concatenate(naive_chunks, axis=0)

        min_l = min(len(w_full), len(w_sw))
        noise = w_full[:min_l] - w_sw[:min_l]
        snr = 10.0 * np.log10(max(float(np.mean(w_full[:min_l] ** 2)), 1e-9) / max(float(np.mean(noise ** 2)), 1e-12))
        snr_slide_vs_whole.append(snr)

        refs.append(str(s["norm_text"]))
        wav_whole.append(w_full.astype(np.float32))
        wav_slide.append(w_sw.astype(np.float32))
        wav_naive.append(w_nv.astype(np.float32))

    return {
        "whole_utt_whisper_wer": round(compute_wer_list(refs, asr.transcribe_batch(wav_whole)) * 100.0, 2),
        "sliding_29_8_29_whisper_wer": round(compute_wer_list(refs, asr.transcribe_batch(wav_slide)) * 100.0, 2),
        "naive_8frame_whisper_wer": round(compute_wer_list(refs, asr.transcribe_batch(wav_naive)) * 100.0, 2),
        "sliding_vs_whole_snr_db": round(float(np.mean(snr_slide_vs_whole)), 2),
        "sample_len_ratio_sliding": round(len(wav_slide[0]) / max(len(wav_whole[0]), 1), 4),
        "sample_len_ratio_naive": round(len(wav_naive[0]) / max(len(wav_whole[0]), 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-2 Zero-Cost Diagnostic Suite (Exp A / B / C / D)")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/pxieaf/home2/hf_cache/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
    )
    parser.add_argument("--data-root", type=str, default="/home/pxieaf/home2/jepa_duplex_data/libritts_r")
    parser.add_argument("--vocos-dir", type=str, default="/home/pxieaf/home2/jepa_duplex_data/vocos_24khz")
    parser.add_argument("--hf-cache", type=str, default="/home/pxieaf/home2/hf_cache/hub")
    parser.add_argument("--whisper-dir", type=str, default="/home/pxieaf/home2/hf_cache/hub/models--openai--whisper-large-v3/snapshots")
    parser.add_argument("--head-type", choices=["vae", "melle", "mlp_mf", "temporal_mf"], required=True)
    parser.add_argument("--patch-frames", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--sys-proj-type", choices=["auto", "mlp2", "prenet"], default="auto")
    parser.add_argument("--use-g2p", action="store_true")
    parser.add_argument("--prenet-dropout", type=float, default=0.0)
    parser.add_argument("--prompt-order", choices=["text_first", "ref_first", "melle_icl"], default="ref_first")
    parser.add_argument("--ar-input-mode", choices=["full", "haar_coarse"], default="full")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to best_tts.pt or last_tts.pt")
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--n-text-reliance", type=int, default=48)
    parser.add_argument("--n-rollout", type=int, default=24)
    parser.add_argument("--n-per-bucket", type=int, default=16)
    parser.add_argument("--eval-streaming-vocos", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mvn_path = os.path.join(args.data_root, "mvn_libritts_r_vocos100.npz")
    test_items = load_libritts_r_manifest(args.data_root, "test-clean")
    mvn = fit_or_load_vocos_mvn(mvn_path, test_items, args.vocos_dir)
    test_ds = P0TTSDataset(
        test_items,
        vocos_dir=args.vocos_dir,
        mvn=mvn,
        max_target_ticks=240 * max(1, 8 // args.patch_frames),
        deterministic_eval=True,
        patch_frames=args.patch_frames,
        full_ref_utterance=(args.prompt_order == "melle_icl"),
    )

    cfg = QwenTTSConfig(
        model_path=args.model_path,
        patch_frames=args.patch_frames,
        head_type=args.head_type,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        sys_proj_type=args.sys_proj_type,
        use_g2p=args.use_g2p,
        prompt_order=args.prompt_order,
        prenet_layers=3 if args.head_type == "melle" else 2,
        prenet_dropout=args.prenet_dropout,
        ar_input_mode=args.ar_input_mode,
        enable_jepa=False,
    )
    model = QwenCodecFreeTTSModel(cfg).to(device)
    sd = torch.load(args.ckpt, map_location=device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    try:
        from jepa_duplex.veomni_accel import patch_qwen3_moe_fused_experts

        n_moe, moe_bk = patch_qwen3_moe_fused_experts(model, "auto", device)
    except Exception:
        n_moe, moe_bk = 0, "eager"
    print(f"[Diag:{args.head_type}] Loaded {args.ckpt} (unexpected={len(unexpected)}, fused_moe={n_moe}:{moe_bk})")
    model.eval()

    # When >=2 GPUs are visible (e.g. 61 GB 30B-A3B on 50%-shared H200), place Whisper & WavLM on cuda:1!
    aux_device = torch.device("cuda:1") if (device.type == "cuda" and torch.cuda.device_count() > 1) else device
    vocos = VocosMelHelper(args.vocos_dir, device=device, patch_frames=args.patch_frames)
    whisper_path = args.whisper_dir
    if os.path.isdir(whisper_path) and not os.path.exists(os.path.join(whisper_path, "config.json")):
        snaps = [os.path.join(whisper_path, d) for d in os.listdir(whisper_path) if not d.startswith(".")]
        if snaps:
            whisper_path = sorted(snaps)[0]
    asr = LocalWhisperASR(whisper_path, device=aux_device)
    spk_sim = LocalSpeakerSimEvaluator(args.hf_cache, device=aux_device)

    report: Dict[str, object] = {"head_type": args.head_type, "ckpt": args.ckpt}
    print("[1/3] Running Experiment A: Text Reliance Test...")
    report["exp_a_text_reliance"] = run_exp_a_text_reliance(model, test_ds, device, n_utts=args.n_text_reliance)
    print(json.dumps(report["exp_a_text_reliance"], indent=2), flush=True)

    print("[2/3] Running Experiment B: Autoregressive Rollout Error Accumulation...")
    report["exp_b_rollout_accumulation"] = run_exp_b_rollout_accumulation(
        model, test_ds, vocos, mvn, asr, device, n_utts=args.n_rollout
    )
    print(json.dumps(report["exp_b_rollout_accumulation"], indent=2), flush=True)

    print("[3/3] Running Experiment C: Length-Bucketed Long-Utterance Evaluation...")
    report["exp_c_length_buckets"] = run_exp_c_length_buckets(
        model, test_items, args.vocos_dir, vocos, mvn, asr, spk_sim, device, n_per_bucket=args.n_per_bucket
    )
    print(json.dumps(report["exp_c_length_buckets"], indent=2), flush=True)

    if args.eval_streaming_vocos:
        print("[4/4] Running Experiment D: Step-2 Streaming Sliding-Window Vocos Check...")
        report["exp_d_streaming_vocos"] = run_exp_d_streaming_vocos_check(test_ds, vocos, mvn, asr, device)
        print(json.dumps(report["exp_d_streaming_vocos"], indent=2), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Diag:{args.head_type}] Saved full diagnostic report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
