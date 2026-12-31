#!/usr/bin/env python3
"""Offline-Ready Multi-GPU Full `test-clean (4-10s)` (N=1,792) TTS Benchmark Evaluator.

Evaluates already-trained `best_tts.pt` / `last_tts.pt` checkpoints (supports both 30B MoE
with FSDP2 ZeRO-3 via `VeOmniAccelerator` on 4x/8x H200 and Dense 3B/7B via DDP) with ZERO
re-training and ZERO internet access required:

  1. Whisper-large-v3 WER (%) on standard `test-clean [4s, 10s]` (VALL-E / MELLE / Mel-LLM Table VII)
  2. UTMOS (`utmos22_strong`, Saeki et al. Interspeech 2022, Mel-LLM Table VII) naturalness MOS (1~5 ↑)
     - Supports 100% offline loading via `--utmos-repo-dir` + `--utmos-ckpt` (pure torch + torchaudio, NO fairseq!)
  3. Speaker Similarity (`microsoft/wavlm-base-plus-sv`, VALL-E / MELLE official SV model):
     - `SIM-o` (vs. original raw 3s reference WAV) and `SIM-r` (vs. Vocos-reconstructed reference WAV)
     - Optional if `--wavlm-sv-dir` is not uploaded on offline clusters.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
if (REPO_ROOT / ".pydeps").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pydeps"))

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, AutoModelForSpeechSeq2Seq, AutoProcessor, WavLMForXVector

from jepa_duplex.data_p0 import normalize_english_text, resample_to_24k
from jepa_duplex.data_p0_tts import (
    P0TTSDataset,
    VocosMelHelper,
    fit_or_load_vocos_mvn,
    load_libritts_r_manifest,
)
from jepa_duplex.dist_utils import (
    DistInfo,
    cleanup_distributed,
    dist_barrier,
    gather_list_across_ranks,
    init_distributed,
)
from jepa_duplex.qwen_p0_tts import QwenCodecFreeTTSModel, QwenTTSConfig, TrueMELLEHead
from jepa_duplex.veomni_accel import (
    PatchAutoModelAttnContext,
    VeOmniAccelerator,
    add_veomni_cli_args,
    apply_liger_kernels_for_model,
    load_veomni_yaml_overrides,
    resolve_best_attn_implementation,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def trim_trailing_silence_24k(wav_24k: np.ndarray, rms_thresh: float = 0.001, min_tail_sec: float = 0.35) -> np.ndarray:
    """Trim ONLY trailing digital silence (<-60 dB, RMS < 0.001 for >= 0.35s) at utterance tail."""
    sr = 24_000
    win = int(0.05 * sr)
    n_win = len(wav_24k) // win
    if n_win < 8:
        return wav_24k
    reshaped = wav_24k[: n_win * win].reshape(n_win, win)
    w_rms = np.sqrt(np.mean(reshaped * reshaped, axis=1))
    active = np.nonzero(w_rms >= rms_thresh)[0]
    if len(active) == 0:
        return wav_24k[: win * 4]
    last_act = int(active[-1])
    tail_silent_wins = (n_win - 1) - last_act
    if tail_silent_wins * 0.05 < min_tail_sec:
        return wav_24k
    keep_samples = min(len(wav_24k), (last_act + 4) * win)
    return wav_24k[:keep_samples]


def compute_wer_corpus(refs: List[str], hyps: List[str]) -> float:
    norm_refs = [normalize_english_text(r) for r in refs]
    norm_hyps = [normalize_english_text(h) for h in hyps]
    try:
        import jiwer

        return round(float(jiwer.wer(norm_refs, norm_hyps)) * 100.0, 2)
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
        return round(100.0 * float(err) / max(words, 1), 2)


def compute_4gram_rep(hyps: List[str]) -> float:
    rep_utts, valid = 0, 0
    for h in hyps:
        words = normalize_english_text(h).split()
        if len(words) < 4:
            continue
        valid += 1
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        if len(set(ngrams)) < len(ngrams):
            rep_utts += 1
    return round(100.0 * rep_utts / max(1, valid), 2)


def _sync_int_max(val: int, dist_info: Optional[DistInfo]) -> int:
    if dist_info is None or not dist_info.distributed:
        return val
    if dist.get_backend() == "nccl":
        t = torch.tensor([val], device=dist_info.device, dtype=torch.long)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())
    t_cpu = torch.tensor([val], dtype=torch.long)
    dist.all_reduce(t_cpu, op=dist.ReduceOp.MAX)
    return int(t_cpu.item())


@torch.no_grad()
def _synthesize_mel_fsdp_synced(
    model: QwenCodecFreeTTSModel,
    text: str,
    ref_mel: torch.Tensor,
    max_ticks: int,
    min_ticks: int,
    stop_threshold: float,
    temp: float,
    ref_text: str,
    dist_info: Optional[DistInfo],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Step-synchronized AR synthesis when >30B FSDP2 model runs under 70GB shared VRAM cap."""
    device = ref_mel.device
    inner = model._inner_transformer()
    llm_dtype = inner.embed_tokens.weight.dtype

    synced_max_ticks = _sync_int_max(max_ticks, dist_info)
    r_emb_1d = model.project_mel(ref_mel.unsqueeze(0))[0]
    bos_emb = model.bos_audio_embed.to(llm_dtype)
    prefill_cond = model._build_prefix_with_bos(text, r_emb_1d, bos_emb, device, ref_text=ref_text).unsqueeze(0)

    out_c = inner(inputs_embeds=prefill_cond, use_cache=True)
    past_kv_c = out_c.past_key_values
    h_k = out_c.last_hidden_state[:, -1, :].float()

    generated: List[torch.Tensor] = []
    tick_times_ms: List[float] = []
    lb_n = model.cfg.lookback_frames
    prev_lb = torch.zeros((1, lb_n, model.cfg.n_mels), device=device, dtype=torch.float32)
    stopped_at: Optional[int] = None

    for k in range(synced_max_ticks):
        t0 = time.perf_counter()
        if model.cfg.head_type == "melle":
            assert isinstance(model.speech_head, TrueMELLEHead)
            m_k = model.speech_head.sample_step(h_k, temp=temp)
        elif model.cfg.head_type == "temporal_mf":
            m_k = model.speech_head.sample(h_k, lookback_mel=prev_lb, n_steps=1, temp=temp)
        else:
            m_k = model.speech_head.sample(h_k, n_steps=1, temp=temp)
        m_k = m_k.clamp(-5.0, 5.0)

        if stopped_at is None:
            generated.append(m_k[0])
            p_stop = float(torch.sigmoid(model.stop_head(h_k)[0, 0]).item())
            if (k + 1 >= min_ticks and p_stop >= stop_threshold) or (k + 1 >= max_ticks):
                stopped_at = k + 1
            tick_times_ms.append((time.perf_counter() - t0) * 1000.0)

        still_running = 0 if stopped_at is not None else 1
        if _sync_int_max(still_running, dist_info) == 0:
            break

        m_k_ar = model._prepare_ar_feedback_mel(m_k)
        prev_lb = m_k_ar[:, -lb_n:, :]
        next_in = model.project_mel(m_k_ar.unsqueeze(1))
        out_c = inner(inputs_embeds=next_in, past_key_values=past_kv_c, use_cache=True)
        past_kv_c = out_c.past_key_values
        h_k = out_c.last_hidden_state[:, -1, :].float()

    mel_seq = torch.stack(generated, dim=0)
    if model.cfg.head_type == "melle":
        assert isinstance(model.speech_head, TrueMELLEHead)
        mel_seq = model.speech_head.apply_postnet_single(mel_seq).clamp(-5.0, 5.0)

    flat_frames = mel_seq.reshape(-1, model.cfg.n_mels)
    if flat_frames.size(0) > model.cfg.patch_frames:
        diffs = (flat_frames[1:] - flat_frames[:-1]).abs().mean(dim=-1)
        seam_idx = torch.arange(model.cfg.patch_frames - 1, diffs.size(0), model.cfg.patch_frames, device=device)
        mask_seam = torch.zeros_like(diffs, dtype=torch.bool)
        mask_seam[seam_idx] = True
        jump_ratio = float(diffs[mask_seam].mean().item()) / max(float(diffs[~mask_seam].mean().item()), 1e-6)
    else:
        jump_ratio = 1.0

    return mel_seq, {
        "gen_ticks": len(generated),
        "median_tick_ms": round(sorted(tick_times_ms)[len(tick_times_ms) // 2], 2) if tick_times_ms else 0.0,
        "seam_jump_ratio": round(jump_ratio, 3),
    }


def resolve_hf_snapshot_dir(path_str: str) -> str:
    if not path_str or not os.path.isdir(path_str):
        return path_str
    if os.path.isfile(os.path.join(path_str, "config.json")):
        return path_str
    # Support passing either `models--org--repo` or `models--org--repo/snapshots`
    for cand_root in [Path(path_str), Path(path_str) / "snapshots"]:
        if cand_root.is_dir():
            snaps = sorted(p for p in cand_root.iterdir() if p.is_dir() and (p / "config.json").is_file())
            if snaps:
                return str(snaps[-1])
    return path_str


def load_utmos_predictor(
    utmos_repo_dir: str,
    utmos_ckpt: str,
    allow_online: bool,
    device: torch.device,
    is_main: bool,
) -> Optional[torch.nn.Module]:
    """Load `utmos22_strong` (Saeki et al., Interspeech 2022) offline or online without fairseq."""
    repo_p = utmos_repo_dir.strip()
    ckpt_p = utmos_ckpt.strip()

    # Case 1: Local offline repo directory + local .pt checkpoint
    if repo_p and os.path.isdir(repo_p) and ckpt_p and os.path.isfile(ckpt_p):
        if is_main:
            print(f"[UTMOS] Loading OFFLINE utmos22_strong from repo={repo_p} | ckpt={ckpt_p}", flush=True)
        try:
            model = torch.hub.load(repo_p, "utmos22_strong", source="local", pretrained=False, trust_repo=True)
        except TypeError:
            model = torch.hub.load(repo_p, "utmos22_strong", source="local", pretrained=False)
        sd = torch.load(ckpt_p, map_location="cpu")
        model.load_state_dict(sd)
        return model.to(device).eval()

    # Case 2: Online torch.hub fallback (for internet-connected servers such as HKUST)
    if allow_online:
        if is_main:
            print("[UTMOS] Loading ONLINE tarepan/SpeechMOS:v1.2.0 (`utmos22_strong`) via torch.hub ...", flush=True)
        model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
        return model.to(device).eval()

    if is_main:
        print(
            "[UTMOS-SKIP] No offline `--utmos-repo-dir` / `--utmos-ckpt` found and `--allow-online-utmos` is off; skipping UTMOS.",
            flush=True,
        )
    return None


class EvalScorers:
    def __init__(
        self,
        vocos_dir: str,
        whisper_dir: str,
        wavlm_sv_dir: str,
        utmos_repo_dir: str,
        utmos_ckpt: str,
        allow_online_utmos: bool,
        patch_frames: int,
        device: torch.device,
        is_main: bool,
    ):
        self.device = device
        self.vocos = VocosMelHelper(vocos_dir, device=device, patch_frames=patch_frames)

        w_snap = resolve_hf_snapshot_dir(whisper_dir)
        self.w_proc = AutoProcessor.from_pretrained(w_snap, local_files_only=True)
        try:
            self.whisper = AutoModelForSpeechSeq2Seq.from_pretrained(
                w_snap, dtype=torch.bfloat16, local_files_only=True
            ).to(device).eval()
        except TypeError:
            self.whisper = AutoModelForSpeechSeq2Seq.from_pretrained(
                w_snap, torch_dtype=torch.bfloat16, local_files_only=True
            ).to(device).eval()

        self.sv_fe = None
        self.sv_model = None
        sv_snap = resolve_hf_snapshot_dir(wavlm_sv_dir)
        if sv_snap and os.path.isdir(sv_snap) and os.path.isfile(os.path.join(sv_snap, "config.json")):
            if is_main:
                print(f"[WavLM-SV] Loading OFFLINE speaker verification model from {sv_snap}", flush=True)
            self.sv_fe = AutoFeatureExtractor.from_pretrained(sv_snap, local_files_only=True)
            self.sv_model = WavLMForXVector.from_pretrained(sv_snap, local_files_only=True).to(device).eval()
        elif allow_online_utmos:
            try:
                self.sv_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv", local_files_only=True)
                self.sv_model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv", local_files_only=True).to(device).eval()
                if is_main:
                    print("[WavLM-SV] Loaded cached `microsoft/wavlm-base-plus-sv`.", flush=True)
            except Exception:
                if is_main:
                    print("[WavLM-SV-SKIP] `wavlm-base-plus-sv` not found locally; SIM-o / SIM-r will be skipped.", flush=True)
        else:
            if is_main:
                print("[WavLM-SV-SKIP] `--wavlm-sv-dir` not provided; SIM-o / SIM-r will be skipped.", flush=True)

        self.utmos = load_utmos_predictor(utmos_repo_dir, utmos_ckpt, allow_online_utmos, device, is_main)

    @property
    def has_sim(self) -> bool:
        return self.sv_model is not None and self.sv_fe is not None

    @property
    def has_utmos(self) -> bool:
        return self.utmos is not None

    @torch.no_grad()
    def transcribe(self, wav_24k: np.ndarray) -> str:
        wav_16k = resample_to_24k(wav_24k, 24_000, 16_000)
        inp = self.w_proc(wav_16k, sampling_rate=16_000, return_tensors="pt")
        feats = inp.input_features.to(self.device, dtype=torch.bfloat16)
        gen_ids = self.whisper.generate(feats, language="en", task="transcribe", max_new_tokens=128)
        txt = self.w_proc.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return normalize_english_text(txt)

    @torch.no_grad()
    def spk_emb(self, wav_24k: np.ndarray) -> torch.Tensor:
        assert self.sv_fe is not None and self.sv_model is not None
        wav_16k = resample_to_24k(wav_24k, 24_000, 16_000)
        if len(wav_16k) < 3200:
            wav_16k = np.pad(wav_16k, (0, 3200 - len(wav_16k)))
        inp = self.sv_fe(wav_16k, sampling_rate=16_000, return_tensors="pt")
        emb = self.sv_model(inp.input_values.to(self.device)).embeddings[0].float()
        return F.normalize(emb, dim=0)

    @torch.no_grad()
    def score_utmos(self, wav_24k: np.ndarray) -> float:
        assert self.utmos is not None
        if len(wav_24k) < 2400:
            wav_24k = np.pad(wav_24k, (0, 2400 - len(wav_24k)))
        w_t = torch.from_numpy(wav_24k).float().unsqueeze(0).to(self.device)
        score = self.utmos(w_t, 24_000)
        return float(score.reshape(-1)[0].item())


def get_deterministic_ref_wav_24k(ds: P0TTSDataset, idx: int) -> np.ndarray:
    it = ds.items[idx]
    same_spk = ds.spk_to_indices[it.speaker_id]
    others = [j for j in same_spk if j != idx]
    short_others = [j for j in ds.spk_short_indices.get(it.speaker_id, []) if j != idx]
    if not (short_others or others):
        ref_idx = idx
    elif short_others:
        ref_idx = short_others[idx % len(short_others)]
    else:
        ref_idx = min(others, key=lambda j: ds.items[j].byte_size)
    wav, sr = sf.read(ds.items[ref_idx].wav_path, dtype="float32")
    wav = resample_to_24k(wav, sr, 24_000)
    max_samples = ds.max_ref_ticks * ds.patch_frames * 256
    if len(wav) > max_samples:
        wav = wav[:max_samples]
    return wav


@torch.no_grad()
def evaluate_checkpoint_on_1792(
    model: QwenCodecFreeTTSModel,
    accel: VeOmniAccelerator,
    ds: P0TTSDataset,
    indices: List[int],
    scorers: EvalScorers,
    mvn,
    device: torch.device,
    dist_info: DistInfo,
    temp: float,
    stop_threshold: float,
    seed: int = 42,
) -> Dict[str, object]:
    model.eval()
    set_seed(seed + dist_info.rank)
    mvn_mean = torch.from_numpy(mvn.mean).to(device)
    mvn_std = torch.from_numpy(mvn.std).to(device)
    scale = 8.0 / float(model.cfg.patch_frames)
    min_t = max(5, int(round(5 * scale)))

    real_indices = indices[dist_info.rank :: dist_info.world_size]
    max_rank_n = (len(indices) + dist_info.world_size - 1) // dist_info.world_size

    local_recs = []
    t0 = time.perf_counter()

    with accel.eval_generation_context(model) as is_unsharded:
        need_sync_ar = bool(accel.fsdp_enabled and not is_unsharded and dist_info.distributed)
        iter_indices = list(real_indices)
        if need_sync_ar:
            while len(iter_indices) < max_rank_n and indices:
                iter_indices.append(indices[-1])

        if dist_info.is_main:
            print(
                f"  [EvalMode] fsdp={accel.fsdp_enabled} | unsharded={is_unsharded} | synced_ar={need_sync_ar} | "
                f"temp={temp} | stop_th={stop_threshold} | per_rank={len(real_indices)}",
                flush=True,
            )

        for pos, idx in enumerate(iter_indices):
            sample = ds[idx]
            ref_mel = sample["ref_mel"].to(device)
            norm_t = str(sample["norm_text"])
            max_t = min(int(round(220 * scale)), max(int(round(35 * scale)), len(norm_t) * int(round(4 * scale))))

            if need_sync_ar:
                mel_norm, st = _synthesize_mel_fsdp_synced(
                    model,
                    text=str(sample["text"]),
                    ref_mel=ref_mel,
                    max_ticks=max_t,
                    min_ticks=min_t,
                    stop_threshold=stop_threshold,
                    temp=temp,
                    ref_text=str(sample.get("ref_text", "")),
                    dist_info=dist_info,
                )
            else:
                mel_norm, st = model.synthesize_mel(
                    text=str(sample["text"]),
                    ref_mel=ref_mel,
                    n_steps=1,
                    max_ticks=max_t,
                    min_ticks=min_t,
                    stop_threshold=stop_threshold,
                    temp=temp,
                    cfg_scale=1.0,
                    ref_text=str(sample.get("ref_text", "")),
                )

            if pos >= len(real_indices):
                continue

            mel_raw = mel_norm * mvn_std + mvn_mean
            wav_syn = np.clip(scorers.vocos.patches_to_wav(mel_raw).cpu().numpy(), -0.99, 0.99).astype(np.float32)
            wav_trim = trim_trailing_silence_24k(wav_syn)

            hyp_raw = scorers.transcribe(wav_syn)
            hyp_trim = hyp_raw if len(wav_trim) == len(wav_syn) else scorers.transcribe(wav_trim)

            sim_o, sim_r = 0.0, 0.0
            if scorers.has_sim:
                emb_syn = scorers.spk_emb(wav_trim)
                ref_wav_orig = get_deterministic_ref_wav_24k(ds, idx)
                emb_orig = scorers.spk_emb(ref_wav_orig)
                ref_mel_raw = ref_mel * mvn_std + mvn_mean
                ref_wav_rec = np.clip(scorers.vocos.patches_to_wav(ref_mel_raw).cpu().numpy(), -0.99, 0.99).astype(np.float32)
                emb_rec = scorers.spk_emb(ref_wav_rec)
                sim_o = float((emb_syn * emb_orig).sum().item())
                sim_r = float((emb_syn * emb_rec).sum().item())

            utmos_raw, utmos_trim = 0.0, 0.0
            if scorers.has_utmos:
                utmos_raw = scorers.score_utmos(wav_syn)
                utmos_trim = utmos_raw if len(wav_trim) == len(wav_syn) else scorers.score_utmos(wav_trim)

            local_recs.append(
                (
                    idx,
                    norm_t,
                    hyp_raw,
                    hyp_trim,
                    sim_o,
                    sim_r,
                    utmos_raw,
                    utmos_trim,
                    1 if int(st["gen_ticks"]) >= max_t else 0,
                    float(st["seam_jump_ratio"]),
                    float(st["median_tick_ms"]),
                    int(st["gen_ticks"]),
                )
            )
            if dist_info.is_main and ((pos + 1) % 25 == 0 or (pos + 1) == len(real_indices)):
                print(f"  [rank0] {pos+1}/{len(real_indices)} utterances scored ({time.perf_counter()-t0:.1f}s)", flush=True)

    all_recs = gather_list_across_ranks(local_recs, dist_info) if dist_info.distributed else local_recs
    all_recs.sort(key=lambda r: r[0])

    refs = [r[1] for r in all_recs]
    hyps_raw = [r[2] for r in all_recs]
    hyps_trim = [r[3] for r in all_recs]
    sims_o = [r[4] for r in all_recs]
    sims_r = [r[5] for r in all_recs]
    utmos_r_list = [r[6] for r in all_recs]
    utmos_t_list = [r[7] for r in all_recs]
    hits = [r[8] for r in all_recs]
    jumps = [r[9] for r in all_recs]
    tms = [r[10] for r in all_recs]
    gticks = [r[11] for r in all_recs]

    return {
        "n_utterances": len(all_recs),
        "stop_threshold": stop_threshold,
        "temp": temp,
        "wer_4_10s_raw": compute_wer_corpus(refs, hyps_raw),
        "wer_4_10s_silence_trimmed": compute_wer_corpus(refs, hyps_trim),
        "utmos_raw": round(float(np.mean(utmos_r_list)), 4) if scorers.has_utmos else None,
        "utmos_silence_trimmed": round(float(np.mean(utmos_t_list)), 4) if scorers.has_utmos else None,
        "sim_o_wavlm_sv": round(float(np.mean(sims_o)), 4) if scorers.has_sim else None,
        "sim_r_wavlm_sv": round(float(np.mean(sims_r)), 4) if scorers.has_sim else None,
        "rep_4gram_raw": compute_4gram_rep(hyps_raw),
        "hit_max_ticks_rate": round(100.0 * sum(hits) / max(1, len(hits)), 2),
        "mean_seam_jump_ratio": round(float(np.mean(jumps)), 3),
        "median_tick_ms": round(float(np.median(tms)), 2),
        "mean_gen_ticks": round(float(np.mean(gticks)), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def infer_cfg_from_ckpt_dir(ckpt_path: str, default_model_path: str, default_rank: int, default_alpha: int) -> QwenTTSConfig:
    cfg_json = Path(ckpt_path).parent / "config.json"
    d = {}
    if cfg_json.is_file():
        with open(cfg_json, "r", encoding="utf-8") as f:
            d = json.load(f)
    head_type = d.get("head_type", "melle")
    pf = int(d.get("patch_frames", 4))
    rank = int(d.get("lora_rank", default_rank))
    alpha = int(d.get("lora_alpha", default_alpha))
    use_g2p = bool(d.get("use_g2p", True))
    ar_mode = str(d.get("ar_input_mode", "haar_coarse"))
    sys_proj = str(d.get("sys_proj_type", "mlp2"))
    prompt_order = str(d.get("prompt_order", "melle_icl"))
    return QwenTTSConfig(
        model_path=default_model_path,
        patch_frames=pf,
        head_type=head_type,
        lora_rank=rank,
        lora_alpha=alpha,
        sys_proj_type=sys_proj,
        use_g2p=use_g2p,
        prompt_order=prompt_order,
        prenet_layers=3 if head_type == "melle" else 2,
        prenet_dropout=float(d.get("prenet_dropout", 0.0)),
        ar_input_mode=ar_mode,
        enable_jepa=False,  # Training-only Mid-JEPA is 100% removed at inference (+0 params, +0 ms)!
        init_asr_lora_ckpt=str(d.get("init_asr_lora_ckpt", "")),
        merge_asr_lora_init=bool(d.get("merge_asr_lora_init", False)),
        merge_asr_lora_alpha=int(d.get("merge_asr_lora_alpha", 0)),
        asr_loss_verbatim=bool(d.get("asr_loss_verbatim", False)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-GPU Offline Full test-clean (4-10s) WER + UTMOS + SIM Evaluator")
    parser.add_argument("--model-path", type=str, required=True, help="Path to Thinker-NoEncoder base LLM")
    parser.add_argument("--data-root", type=str, required=True, help="Path to libritts_r directory")
    parser.add_argument("--vocos-dir", type=str, required=True, help="Path to vocos_24khz directory")
    parser.add_argument("--whisper-dir", type=str, required=True, help="Path to local whisper-large-v3 directory")
    parser.add_argument("--ckpts", type=str, required=True, help="Comma-separated tag=path/to/best_tts.pt pairs (or bare paths)")
    parser.add_argument("--out-json", type=str, required=True, help="Output summary JSON path")
    parser.add_argument("--utmos-repo-dir", type=str, default="", help="Offline path to unzipped SpeechMOS-1.2.0 directory")
    parser.add_argument("--utmos-ckpt", type=str, default="", help="Offline path to utmos22_strong_step7459_v1.pt")
    parser.add_argument("--wavlm-sv-dir", type=str, default="", help="Optional offline path to microsoft/wavlm-base-plus-sv")
    parser.add_argument("--allow-online-utmos", action="store_true", help="Allow torch.hub online download if local files absent")
    parser.add_argument("--lora-rank", type=int, default=128)
    parser.add_argument("--lora-alpha", type=int, default=256)
    parser.add_argument("--stop-thresholds", type=str, default="0.5", help="Comma-separated stop thresholds to test, e.g. '0.5' or '0.5,0.35'")
    parser.add_argument("--eval-mean-mode", action="store_true", help="Also evaluate temp=0.0 mean decoding in addition to temp=0.8")
    parser.add_argument("--max-utterances", type=int, default=0, help="0 = full N=1,792 [4s,10s] set; >0 = quick subset smoke test")
    parser.add_argument("--seed", type=int, default=42)
    add_veomni_cli_args(parser)
    args = parser.parse_args()

    vo_cfg = load_veomni_yaml_overrides(args, parser)
    dist_info = init_distributed()
    try:
        _run_eval_main(args, vo_cfg, dist_info)
    finally:
        cleanup_distributed()


def _run_eval_main(args: argparse.Namespace, vo_cfg, dist_info: DistInfo) -> None:
    set_seed(args.seed)
    device = dist_info.device

    accel = VeOmniAccelerator(vo_cfg, dist_info)
    attn_used = resolve_best_attn_implementation(vo_cfg.attn_implementation)
    apply_liger_kernels_for_model(args.model_path, enabled=vo_cfg.enable_liger_kernel)

    if dist_info.is_main:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        test_items = load_libritts_r_manifest(args.data_root, "test-clean")
        mvn_path = os.path.join(args.data_root, "mvn_libritts_r_vocos100.npz")
        mvn = fit_or_load_vocos_mvn(mvn_path, test_items, args.vocos_dir)
    dist_barrier(dist_info)
    if not dist_info.is_main:
        test_items = load_libritts_r_manifest(args.data_root, "test-clean")
        mvn_path = os.path.join(args.data_root, "mvn_libritts_r_vocos100.npz")
        mvn = fit_or_load_vocos_mvn(mvn_path, test_items, args.vocos_dir)

    # Parse checkpoint entries
    ckpt_specs: List[Tuple[str, str]] = []
    for raw_entry in [x.strip() for x in args.ckpts.split(",") if x.strip()]:
        if "=" in raw_entry:
            tag, cp = raw_entry.split("=", 1)
        else:
            cp = raw_entry
            tag = Path(cp).parent.name
        if os.path.isfile(cp):
            ckpt_specs.append((tag.strip(), cp.strip()))
        elif dist_info.is_main:
            print(f"[WARN] Checkpoint not found, skipping: {cp}", flush=True)

    if not ckpt_specs:
        raise FileNotFoundError(f"No valid checkpoints found in --ckpts={args.ckpts}")

    first_cfg = infer_cfg_from_ckpt_dir(ckpt_specs[0][1], args.model_path, args.lora_rank, args.lora_alpha)
    max_eval_ticks = max(120, int(round(20.5 * 24_000 / (256 * first_cfg.patch_frames))))
    test_ds = P0TTSDataset(
        test_items,
        args.vocos_dir,
        mvn,
        max_target_ticks=max_eval_ticks,
        deterministic_eval=True,
        patch_frames=first_cfg.patch_frames,
        full_ref_utterance=(first_cfg.prompt_order == "melle_icl"),
    )

    test_4_10_idx = [i for i, it in enumerate(test_items) if 4.0 <= (it.byte_size - 44) / 48_000.0 <= 10.0]
    if args.max_utterances > 0:
        test_4_10_idx = test_4_10_idx[: args.max_utterances]

    if dist_info.is_main:
        print(
            f"[FullEval-4-10s] N={len(test_4_10_idx)} utterances | world_size={dist_info.world_size} | "
            f"ckpts={[t for t, _ in ckpt_specs]}",
            flush=True,
        )

    scorers = EvalScorers(
        vocos_dir=args.vocos_dir,
        whisper_dir=args.whisper_dir,
        wavlm_sv_dir=args.wavlm_sv_dir,
        utmos_repo_dir=args.utmos_repo_dir,
        utmos_ckpt=args.utmos_ckpt,
        allow_online_utmos=args.allow_online_utmos,
        patch_frames=first_cfg.patch_frames,
        device=device,
        is_main=dist_info.is_main,
    )

    # Also measure ground-truth naturalness UTMOS ceiling on the same test subset if UTMOS is active
    gt_utmos_mean: Optional[float] = None
    if scorers.has_utmos:
        local_gt_idx = test_4_10_idx[dist_info.rank :: dist_info.world_size]
        local_gt_scores = []
        for idx in local_gt_idx:
            wav_gt, sr_gt = sf.read(test_items[idx].wav_path, dtype="float32")
            wav_gt = resample_to_24k(wav_gt, sr_gt, 24_000)
            local_gt_scores.append(scorers.score_utmos(wav_gt))
        all_gt_scores = gather_list_across_ranks(local_gt_scores, dist_info) if dist_info.distributed else local_gt_scores
        gt_utmos_mean = round(float(np.mean(all_gt_scores)), 4) if all_gt_scores else None
        if dist_info.is_main:
            print(f"[Oracle-GT] Ground-Truth Human Speech UTMOS on N={len(test_4_10_idx)}: {gt_utmos_mean}", flush=True)

    stop_ths = [float(x.strip()) for x in args.stop_thresholds.split(",") if x.strip()]

    summary: Dict[str, object] = {
        "protocol": "LibriTTS-R test-clean [4s, 10s] standard VALL-E / MELLE / Mel-LLM Table VII benchmark",
        "n_test_4_10s": len(test_4_10_idx),
        "model_path": args.model_path,
        "gt_human_utmos": gt_utmos_mean,
        "results": {},
    }

    def save_json() -> None:
        if dist_info.is_main:
            tmp = args.out_json + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            os.replace(tmp, args.out_json)

    # Group checkpoints by matching architecture config so we only instantiate & FSDP2-shard the 30B base LLM once!
    current_sig = None
    model: Optional[QwenCodecFreeTTSModel] = None

    for tag, ckpt_p in ckpt_specs:
        cfg_i = infer_cfg_from_ckpt_dir(ckpt_p, args.model_path, args.lora_rank, args.lora_alpha)
        sig_i = (cfg_i.lora_rank, cfg_i.lora_alpha, cfg_i.patch_frames, cfg_i.head_type, cfg_i.sys_proj_type, cfg_i.use_g2p, cfg_i.ar_input_mode)
        if model is None or sig_i != current_sig:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with PatchAutoModelAttnContext(attn_used):
                base_model = QwenCodecFreeTTSModel(cfg_i)
            model = accel.prepare_model(base_model)
            current_sig = sig_i

        sd = torch.load(ckpt_p, map_location="cpu")
        if accel.fsdp_enabled:
            accel.load_plain_weights_into_fsdp2(model, sd)
        else:
            raw_m = model.module if hasattr(model, "module") else model
            raw_m.load_state_dict(sd, strict=False)
        del sd
        dist_barrier(dist_info)

        raw_eval_model = model.module if hasattr(model, "module") else model
        arm_res: Dict[str, object] = {"ckpt": ckpt_p, "ar_input_mode": cfg_i.ar_input_mode, "use_g2p": cfg_i.use_g2p}

        for th in stop_ths:
            key_s1 = f"steps_1_temp0.8_th{th:g}" if len(stop_ths) > 1 else "steps_1_temp0.8"
            if dist_info.is_main:
                print(f"\n>>> Evaluating [{tag}] ({ckpt_p}) | temp=0.8 | stop_th={th} ...", flush=True)
            res_s1 = evaluate_checkpoint_on_1792(
                raw_eval_model, accel, test_ds, test_4_10_idx, scorers, mvn, device, dist_info, temp=0.8, stop_threshold=th, seed=args.seed
            )
            arm_res[key_s1] = res_s1
            if dist_info.is_main:
                print(f"[RESULT {tag} | {key_s1}] {json.dumps(res_s1)}", flush=True)

            if args.eval_mean_mode:
                key_m = f"steps_1_mean_temp0.0_th{th:g}" if len(stop_ths) > 1 else "steps_1_mean_temp0.0"
                res_m = evaluate_checkpoint_on_1792(
                    raw_eval_model, accel, test_ds, test_4_10_idx, scorers, mvn, device, dist_info, temp=0.0, stop_threshold=th, seed=args.seed
                )
                arm_res[key_m] = res_m
                if dist_info.is_main:
                    print(f"[RESULT {tag} | {key_m}] {json.dumps(res_m)}", flush=True)

        summary["results"][tag] = arm_res
        save_json()
        dist_barrier(dist_info)

    if dist_info.is_main:
        print(f"\n[ALL EVALUATIONS COMPLETE] Summary written to: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
