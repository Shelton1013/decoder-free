#!/usr/bin/env python3
"""VeOmni-Accelerated Large-Scale Encoder-Free & Codec-Free Streaming TTS Training & Evaluation.

Accelerates `Qwen2.5-Omni-7B-Thinker-NoEncoder` and `Qwen3-Omni-30B-A3B-Thinker-NoEncoder` 585h
LibriTTS-R training on multi-GPU Hopper (4 x H200 / 8 x H200) via:
  - VeOmni / PyTorch Composable FSDP2 (`fully_shard`, ZeRO-2 or ZeRO-3) -> disables `grad_checkpointing`
    for +30% speedup across Scheduled Sampling, MELLE+JEPA, and Shared-Backbone ASR passes;
  - Zero-Sync Fused Grouped-GEMM MoE (for 30B MoE backbones);
  - FlashAttention-3 / FlashAttention-2 + Liger-Kernel Fused RMSNorm/RoPE/SwiGLU/CE;
  - VeOmni Dynamic Token-Budget Length-Balanced BatchSampler (`--max-tokens-per-gpu`);
  - Sharded multi-GPU Whisper-large-v3 evaluation (`whisper_wer` + Mel-LLM `wer_4_10s`).

Preserves 100% CLI flag and checkpoint compatibility (`best_tts.pt`, `eval_summary.json`) with
`scripts/run_p0_2_qwen_tts.py` and `scripts/eval_p0_2_diagnostics.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from jepa_duplex.data_p0 import normalize_english_text, resample_to_24k
from jepa_duplex.data_p0_tts import (
    IndexedJSONLTTSDataset,
    LibriTTSRItem,
    P0TTSDataset,
    VocosMelHelper,
    build_tts_jsonl_index,
    collate_p0_tts,
    fit_or_load_vocos_mvn,
    load_libritts_r_manifest,
    load_libritts_r_splits,
    load_tts_jsonl_manifests,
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
    VeOmniDynamicBatchSampler,
    add_veomni_cli_args,
    apply_liger_kernels_for_model,
    load_veomni_yaml_overrides,
    resolve_best_attn_implementation,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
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


def compute_4gram_rep_rate(hyps: List[str]) -> float:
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


class WhisperEvaluator:
    """Lazy-loaded local Whisper-large-v3 ASR evaluator for synthesized TTS intelligibility WER."""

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
                gen_ids = self.model.generate(feats, language="en", task="transcribe", max_new_tokens=128)
                txt = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
                outs.append(normalize_english_text(txt))
        return outs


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
    n_steps: int,
    max_ticks: int,
    min_ticks: int,
    stop_threshold: float,
    temp: float,
    ref_text: str,
    dist_info: Optional[DistInfo],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Step-synchronized AR synthesis fallback used ONLY when a >30B model cannot fit unsharded during eval."""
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
            m_k = model.speech_head.sample(h_k, lookback_mel=prev_lb, n_steps=n_steps, temp=temp)
        else:
            m_k = model.speech_head.sample(h_k, n_steps=n_steps, temp=temp)
        m_k = m_k.clamp(-5.0, 5.0)

        if stopped_at is None:
            generated.append(m_k[0])
            p_stop = float(torch.sigmoid(model.stop_head(h_k)[0, 0]).item())
            if (k + 1 >= min_ticks and p_stop >= stop_threshold) or (k + 1 >= max_ticks):
                stopped_at = k + 1
            tick_times_ms.append((time.perf_counter() - t0) * 1000.0)

        # Check across all ranks if EVERYONE has stopped so we can break early synchronously!
        still_running = 0 if stopped_at is not None else 1
        if _sync_int_max(still_running, dist_info) == 0:
            break

        m_k_ar = model._prepare_ar_feedback_mel(m_k)
        prev_lb = m_k_ar[:, -lb_n :, :]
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

    stats = {
        "gen_ticks": len(generated),
        "median_tick_ms": round(sorted(tick_times_ms)[len(tick_times_ms) // 2], 2) if tick_times_ms else 0.0,
        "seam_jump_ratio": round(jump_ratio, 3),
    }
    return mel_seq, stats


@torch.no_grad()
def evaluate_tts_veomni(
    model: QwenCodecFreeTTSModel,
    accel: VeOmniAccelerator,
    eval_ds: Dataset,
    vocos: VocosMelHelper,
    mvn,
    device: torch.device,
    out_wav_dir: str,
    n_samples: int = 60,
    step_list: Tuple[int, ...] = (1, 2),
    cfg_scale: float = 1.0,
    stop_threshold: float = 0.5,
    whisper_eval: Optional[WhisperEvaluator] = None,
    dist_info: Optional[DistInfo] = None,
) -> Dict[str, object]:
    model.eval()
    if dist_info is None or dist_info.is_main:
        os.makedirs(out_wav_dir, exist_ok=True)
    if dist_info is not None and dist_info.distributed:
        dist_barrier(dist_info)
    mvn_mean = torch.from_numpy(mvn.mean).to(device)
    mvn_std = torch.from_numpy(mvn.std).to(device)

    all_indices = list(range(min(n_samples, len(eval_ds))))
    if dist_info is not None and dist_info.distributed:
        real_indices = all_indices[dist_info.rank :: dist_info.world_size]
        max_rank_n = int(math.ceil(len(all_indices) / float(dist_info.world_size)))
    else:
        real_indices = all_indices
        max_rank_n = len(all_indices)

    pf = model.cfg.patch_frames
    tick_sec = (pf * 256.0) / 24_000.0
    scale = 8.0 / float(pf)
    min_t = max(5, int(round(5 * scale)))
    if model.cfg.head_type == "vae":
        eval_modes: List[Tuple[str, int, float, float]] = [("steps_1", 1, 1.0, 0.8)]
    elif model.cfg.head_type == "melle":
        eval_modes = [("steps_1", 1, 1.0, 0.8), ("steps_1_mean", 1, 1.0, 0.0)]
    else:
        eval_modes = [(f"steps_{ns}", ns, 1.0, 1.0) for ns in step_list]
        if cfg_scale > 1.01:
            eval_modes.append((f"steps_1_cfg{cfg_scale:g}", 1, cfg_scale, 1.0))

    results: Dict[str, object] = {}
    with accel.eval_generation_context(model) as is_unsharded:
        need_sync_ar = bool(accel.fsdp_enabled and not is_unsharded and dist_info is not None and dist_info.distributed)
        iter_indices = list(real_indices)
        if need_sync_ar:
            while len(iter_indices) < max_rank_n and all_indices:
                iter_indices.append(all_indices[-1])

        for mode_key, ns, cs, smp_temp in eval_modes:
            local_wavs: List[np.ndarray] = []
            local_meta: List[tuple] = []
            for pos, idx in enumerate(iter_indices):
                sample = eval_ds[idx]
                ref_mel = sample["ref_mel"].to(device)
                gt_sec = float(sample["target_mel"].shape[0]) * tick_sec
                norm_t = str(sample["norm_text"])
                max_t = min(int(round(220 * scale)), max(int(round(35 * scale)), len(norm_t) * int(round(4 * scale))))
                if need_sync_ar:
                    mel_norm, st = _synthesize_mel_fsdp_synced(
                        model,
                        text=str(sample["text"]),
                        ref_mel=ref_mel,
                        n_steps=ns,
                        max_ticks=max_t,
                        min_ticks=min_t,
                        stop_threshold=stop_threshold,
                        temp=smp_temp,
                        ref_text=str(sample.get("ref_text", "")),
                        dist_info=dist_info,
                    )
                else:
                    mel_norm, st = model.synthesize_mel(
                        text=str(sample["text"]),
                        ref_mel=ref_mel,
                        n_steps=ns,
                        max_ticks=max_t,
                        min_ticks=min_t,
                        stop_threshold=stop_threshold,
                        temp=smp_temp,
                        cfg_scale=cs,
                        ref_text=str(sample.get("ref_text", "")),
                    )
                if pos >= len(real_indices):
                    continue
                mel_raw = mel_norm * mvn_std + mvn_mean
                wav_t = vocos.patches_to_wav(mel_raw).cpu().numpy()
                wav_t = np.clip(wav_t, -0.99, 0.99).astype(np.float32)
                local_wavs.append(wav_t)
                local_meta.append(
                    (
                        idx,
                        norm_t,
                        float(st["seam_jump_ratio"]),
                        float(st["median_tick_ms"]),
                        int(st["gen_ticks"]),
                        gt_sec,
                        1 if int(st["gen_ticks"]) >= max_t else 0,
                    )
                )
                if idx < 6:
                    sf.write(os.path.join(out_wav_dir, f"sample{idx:02d}_{mode_key}_{sample['utt_id']}.wav"), wav_t, 24_000)

            local_hyps = whisper_eval.transcribe_batch(local_wavs) if (whisper_eval is not None and local_wavs) else [""] * len(local_wavs)
            local_records = [(m[0], m[1], hyp, m[2], m[3], m[4], m[5], m[6]) for m, hyp in zip(local_meta, local_hyps)]
            if dist_info is not None and dist_info.distributed:
                all_records = gather_list_across_ranks(local_records, dist_info)
                all_records.sort(key=lambda r: r[0])
            else:
                all_records = local_records

            refs = [r[1] for r in all_records]
            hyps = [r[2] for r in all_records]
            jump_ratios = [r[3] for r in all_records]
            tick_ms = [r[4] for r in all_records]
            gen_ticks = [r[5] for r in all_records]
            gt_secs = [r[6] for r in all_records]
            hit_max_flags = [r[7] for r in all_records]

            has_hyps = bool(hyps and any(hyps))
            wer = round(compute_wer_list(refs, hyps) * 100.0, 2) if has_hyps else -1.0
            wer_4_10s, n_4_10s = -1.0, 0
            buckets: Dict[str, Dict[str, object]] = {}
            if has_hyps:
                for bname, lo_s, hi_s in (
                    ("0_5s", 0.0, 5.0),
                    ("5_10s", 5.0, 10.0),
                    ("10_20s", 10.0, 999.0),
                    ("mel_llm_4_10s", 4.0, 10.0),
                ):
                    b_idx = [i for i, gs in enumerate(gt_secs) if lo_s <= gs < hi_s]
                    if b_idx:
                        b_wer = round(compute_wer_list([refs[i] for i in b_idx], [hyps[i] for i in b_idx]) * 100.0, 2)
                        buckets[bname] = {"wer": b_wer, "n": len(b_idx)}
                        if bname == "mel_llm_4_10s":
                            wer_4_10s, n_4_10s = b_wer, len(b_idx)

            results[mode_key] = {
                "whisper_wer": wer,
                "wer_4_10s": wer_4_10s,
                "n_4_10s": n_4_10s,
                "hit_max_ticks_rate": round(100.0 * sum(hit_max_flags) / max(1, len(hit_max_flags)), 2),
                "rep_4gram_rate": compute_4gram_rep_rate(hyps) if has_hyps else 0.0,
                "length_buckets": buckets,
                "mean_seam_jump_ratio": round(float(np.mean(jump_ratios)), 3) if jump_ratios else 0.0,
                "median_tick_ms": round(float(np.median(tick_ms)), 2) if tick_ms else 0.0,
                "mean_gen_ticks": round(float(np.mean(gen_ticks)), 1) if gen_ticks else 0.0,
                "preview": [{"ref": refs[i], "hyp": hyps[i] if has_hyps else ""} for i in range(min(3, len(refs)))],
            }
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VeOmni-Accelerated Encoder-Free & Codec-Free Streaming TTS")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="/data/jepa_duplex_data/libritts_r")
    parser.add_argument("--train-splits", type=str, default="train-clean-100,train-clean-360,train-other-500")
    parser.add_argument("--train-manifest", type=str, default="", help="Zero-copy JSONL manifest(s) (e.g. Libriheavy 50,000h); overrides --train-splits when set")
    parser.add_argument("--dev-manifest", type=str, default="", help="Optional dev JSONL manifest (defaults to LibriTTS-R dev-clean under --data-root)")
    parser.add_argument("--test-manifest", type=str, default="", help="Optional test JSONL manifest (defaults to LibriTTS-R test-clean under --data-root)")
    parser.add_argument("--mvn-path", type=str, default="", help="Optional explicit 100-bin Vocos MVN .npz path")
    parser.add_argument("--max-hours-per-epoch", type=float, default=0.0, help=">0 splits 50,000h into non-overlapping virtual epochs of N hours each for regular eval/ckpt")
    parser.add_argument("--vocos-dir", type=str, default="/data/jepa_duplex_data/vocos_24khz")
    parser.add_argument("--whisper-dir", type=str, default="/data/models/whisper-large-v3")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--head-type", choices=["vae", "melle", "mlp_mf", "temporal_mf"], default="melle")
    parser.add_argument("--patch-frames", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=128)
    parser.add_argument("--lora-alpha", type=int, default=256)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--sys-proj-type", choices=["auto", "mlp2", "prenet"], default="mlp2")
    parser.add_argument("--use-g2p", action="store_true")
    parser.add_argument("--stop-tail-ticks", type=int, default=2)
    parser.add_argument("--stop-threshold", type=float, default=0.5)
    parser.add_argument("--sched-samp-prob", type=float, default=0.0)
    parser.add_argument("--sched-samp-start-frac", type=float, default=0.15)
    parser.add_argument("--max-target-sec", type=float, default=14.0)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr-head", type=float, default=4e-4)
    parser.add_argument("--lr-lora", type=float, default=1.5e-4)
    parser.add_argument("--prompt-order", choices=["text_first", "ref_first", "melle_icl"], default="melle_icl")
    parser.add_argument("--prenet-dropout", type=float, default=0.0)
    parser.add_argument("--melle-dropout", type=float, default=0.5)
    parser.add_argument("--melle-kl-weight", type=float, default=0.05)
    parser.add_argument("--melle-kl-warmup-steps", type=int, default=400)
    parser.add_argument("--melle-flux-weight", type=float, default=0.5)
    parser.add_argument("--melle-icl-prob", type=float, default=0.75)
    parser.add_argument("--lambda-asr", type=float, default=0.25)
    parser.add_argument("--ar-input-mode", choices=["full", "haar_coarse"], default="haar_coarse")
    parser.add_argument("--history-noise", type=float, default=0.08)
    parser.add_argument("--span-mask-prob", type=float, default=0.0)
    parser.add_argument("--full-mask-prob", type=float, default=0.0)
    parser.add_argument("--text-drop-prob", type=float, default=0.0)
    parser.add_argument("--eval-cfg-scale", type=float, default=1.0)
    parser.add_argument("--enable-ctc", action="store_true")
    parser.add_argument("--lambda-ctc", type=float, default=0.25)
    parser.add_argument("--ctc-upsample", type=int, default=2)
    parser.add_argument("--mel-ctc-ear-ckpt", type=str, default="")
    parser.add_argument("--lambda-mel-ctc", type=float, default=0.5)
    parser.add_argument("--learnable-mask-embed", action="store_true")
    parser.add_argument("--lookback-drop-prob", type=float, default=0.0)
    parser.add_argument("--enable-jepa", action="store_true")
    parser.add_argument("--jepa-predictor-mode", choices=["mlp", "upper_llm", "mid_linear", "upper_mlp"], default="mid_linear")
    parser.add_argument("--jepa-layer", type=int, default=-1)
    parser.add_argument("--jepa-ema-decay", type=float, default=0.998)
    parser.add_argument("--jepa-horizons", type=str, default="0,1,2,4,8")
    parser.add_argument("--lambda-jepa", type=float, default=0.20)
    parser.add_argument("--jepa-warmup-steps", type=int, default=400)
    parser.add_argument("--jepa-cosine-decay", action="store_true")
    parser.add_argument("--jepa-decay-start-frac", type=float, default=0.0)
    parser.add_argument("--jepa-exit-frac", type=float, default=0.0)
    parser.add_argument("--eval-samples", type=int, default=80)
    parser.add_argument("--final-eval-samples", type=int, default=250)
    parser.add_argument("--eval-every-epochs", type=int, default=1)
    parser.add_argument("--eval-every-steps", type=int, default=0, help="Optional mid-epoch dev TTS eval every N optimizer steps")
    parser.add_argument("--init-asr-lora-ckpt", type=str, default="")
    parser.add_argument("--merge-asr-lora-init", action="store_true", help="Mode-2: fuse Stage-A ASR LoRA into base_llm and allocate fresh LoRA_2")
    parser.add_argument("--merge-asr-lora-alpha", type=int, default=0, help="Alpha of Stage-A ASR LoRA when --merge-asr-lora-init is set (0 = auto 2*rank)")
    parser.add_argument("--asr-loss-verbatim", action="store_true", help="Supervise L_ASR on verbatim words instead of G2P phonemes")
    parser.add_argument("--init-tts-ckpt", type=str, default="", help="Optional best_tts.pt / last_tts.pt checkpoint to warm-resume TTS weights")
    parser.add_argument("--auto-resume", action="store_true", help="Auto-resume from <out-dir>/last_tts.pt + train_progress.json if present")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    add_veomni_cli_args(parser)
    return parser


def _run_tts_main(args: argparse.Namespace, vo_cfg, dist_info: DistInfo) -> None:
    set_seed(args.seed)
    accel = VeOmniAccelerator(vo_cfg, dist_info)
    attn_used = resolve_best_attn_implementation(vo_cfg.attn_implementation)
    liger_patched = apply_liger_kernels_for_model(args.model_path, enabled=vo_cfg.enable_liger_kernel)

    if dist_info.is_main:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as cf:
            json.dump({**vars(args), "world_size": dist_info.world_size}, cf, indent=2)
    dist_barrier(dist_info)
    device = dist_info.device

    splits = [s.strip() for s in args.train_splits.split(",") if s.strip()]
    train_manifests = [m.strip() for m in args.train_manifest.split(",") if m.strip()]
    use_indexed_jsonl = len(train_manifests) == 1 and os.path.isfile(train_manifests[0])
    mvn_path = args.mvn_path.strip() or os.path.join(args.data_root, "mvn_libritts_r_vocos100.npz")
    if train_manifests and not args.mvn_path.strip() and not os.path.isdir(args.data_root):
        mvn_path = os.path.join(args.out_dir, "mvn_vocos100.npz")

    train_items: List[LibriTTSRItem] = []
    if dist_info.is_main:
        if use_indexed_jsonl:
            idx_p = train_manifests[0] + ".idx.npz"
            if not os.path.isfile(idx_p):
                print(f"[VeOmni-TTS] Building binary CSR index for {train_manifests[0]} -> {idx_p} ...", flush=True)
                build_tts_jsonl_index(train_manifests[0], idx_p)
            mvn_seed_items = IndexedJSONLTTSDataset.sample_items_from_indexed_jsonl(train_manifests[0], 512, args.seed)
            mvn = fit_or_load_vocos_mvn(mvn_path, mvn_seed_items, args.vocos_dir)
        elif train_manifests:
            train_items = load_tts_jsonl_manifests(train_manifests)
            mvn = fit_or_load_vocos_mvn(mvn_path, train_items, args.vocos_dir)
        else:
            train_items = load_libritts_r_splits(args.data_root, splits)
            mvn = fit_or_load_vocos_mvn(mvn_path, train_items, args.vocos_dir)

        dev_items = (
            load_tts_jsonl_manifests([args.dev_manifest])
            if args.dev_manifest.strip()
            else load_libritts_r_manifest(args.data_root, "dev-clean")
        )
        test_items = (
            load_tts_jsonl_manifests([args.test_manifest])
            if args.test_manifest.strip()
            else load_libritts_r_manifest(args.data_root, "test-clean")
        )
    dist_barrier(dist_info)
    if not dist_info.is_main:
        if not use_indexed_jsonl:
            train_items = load_tts_jsonl_manifests(train_manifests) if train_manifests else load_libritts_r_splits(args.data_root, splits)
        dev_items = (
            load_tts_jsonl_manifests([args.dev_manifest])
            if args.dev_manifest.strip()
            else load_libritts_r_manifest(args.data_root, "dev-clean")
        )
        test_items = (
            load_tts_jsonl_manifests([args.test_manifest])
            if args.test_manifest.strip()
            else load_libritts_r_manifest(args.data_root, "test-clean")
        )
        mvn = fit_or_load_vocos_mvn(mvn_path, dev_items, args.vocos_dir)

    horizons_tuple = tuple(int(x.strip()) for x in args.jepa_horizons.split(",") if x.strip())
    cfg = QwenTTSConfig(
        model_path=args.model_path,
        patch_frames=args.patch_frames,
        head_type=args.head_type,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        prompt_order=args.prompt_order,
        sys_proj_type=args.sys_proj_type,
        use_g2p=args.use_g2p,
        stop_tail_ticks=args.stop_tail_ticks,
        sched_samp_prob=args.sched_samp_prob,
        grad_checkpointing=args.grad_checkpointing,
        prenet_layers=3 if args.head_type == "melle" else 2,
        prenet_dropout=args.prenet_dropout,
        melle_dropout=args.melle_dropout,
        melle_kl_weight=args.melle_kl_weight,
        melle_kl_warmup_steps=args.melle_kl_warmup_steps,
        melle_flux_weight=args.melle_flux_weight,
        melle_icl_prob=args.melle_icl_prob,
        lambda_asr=args.lambda_asr,
        ar_input_mode=args.ar_input_mode,
        history_noise_std=args.history_noise,
        history_span_mask_prob=args.span_mask_prob,
        history_full_mask_prob=args.full_mask_prob,
        text_drop_prob=args.text_drop_prob,
        enable_ctc=args.enable_ctc,
        lambda_ctc=args.lambda_ctc,
        ctc_upsample=args.ctc_upsample,
        mel_ctc_ear_ckpt=args.mel_ctc_ear_ckpt,
        lambda_mel_ctc=args.lambda_mel_ctc,
        use_learnable_mask_embed=args.learnable_mask_embed,
        lookback_drop_prob=args.lookback_drop_prob,
        enable_jepa=args.enable_jepa,
        jepa_predictor_mode=args.jepa_predictor_mode,
        jepa_layer=args.jepa_layer,
        jepa_ema_decay=args.jepa_ema_decay,
        jepa_horizons=horizons_tuple,
        lambda_jepa=args.lambda_jepa,
        jepa_warmup_steps=args.jepa_warmup_steps,
        init_asr_lora_ckpt=args.init_asr_lora_ckpt,
        merge_asr_lora_init=args.merge_asr_lora_init,
        merge_asr_lora_alpha=args.merge_asr_lora_alpha,
        asr_loss_verbatim=args.asr_loss_verbatim,
    )

    # Construct on CPU, warm-start from T0 ASR ckpt (or resume TTS ckpt) on CPU, then shard onto GPUs via VeOmniAccelerator
    with PatchAutoModelAttnContext(attn_used):
        model = QwenCodecFreeTTSModel(cfg)
    if args.init_asr_lora_ckpt:
        n_loaded = model.load_asr_lora_init(args.init_asr_lora_ckpt)
        n_proj = getattr(model, "_last_asr_init_proj_tensors", 0)
        if dist_info.is_main:
            print(
                f"[VeOmni-TTS:{args.head_type}] Warm-started {n_loaded} tensors (proj_tensors={n_proj}, merged={args.merge_asr_lora_init}) from {args.init_asr_lora_ckpt}",
                flush=True,
            )

    resume_epoch_start = 1
    resume_opt_step = 0
    resume_best_wer = float("inf")
    progress_json_p = os.path.join(args.out_dir, "train_progress.json")
    auto_last_p = os.path.join(args.out_dir, "last_tts.pt")
    tts_init_p = args.init_tts_ckpt.strip()
    if args.auto_resume and os.path.isfile(auto_last_p):
        tts_init_p = auto_last_p
        if os.path.isfile(progress_json_p):
            with open(progress_json_p, "r", encoding="utf-8") as pf:
                prog_d = json.load(pf)
            resume_opt_step = int(prog_d.get("opt_step", 0))
            resume_best_wer = float(prog_d.get("best_wer", float("inf")))
            saved_ep = int(prog_d.get("completed_epoch", 0))
            resume_epoch_start = max(1, saved_ep + 1)
    if tts_init_p:
        if not os.path.isfile(tts_init_p):
            raise FileNotFoundError(f"--init-tts-ckpt not found: {tts_init_p}")
        sd_tts = torch.load(tts_init_p, map_location="cpu")
        model.load_state_dict(sd_tts, strict=False)
        if model.cfg.enable_jepa:
            model.update_jepa_ema(decay=0.0)
        if dist_info.is_main:
            print(
                f"[VeOmni-TTS:{args.head_type}] Loaded TTS checkpoint ({len(sd_tts)} tensors) from {tts_init_p} "
                f"(start_epoch={resume_epoch_start}, opt_step={resume_opt_step})",
                flush=True,
            )
        del sd_tts

    model = accel.prepare_model(model)  # type: ignore[assignment]
    set_seed(args.seed + 1000 + dist_info.rank)
    vocos = VocosMelHelper(args.vocos_dir, device=device, patch_frames=args.patch_frames)

    whisper_snap = None
    if args.whisper_dir and os.path.isdir(args.whisper_dir):
        if os.path.isfile(os.path.join(args.whisper_dir, "config.json")):
            whisper_snap = args.whisper_dir
        else:
            snaps = sorted(p for p in Path(args.whisper_dir).iterdir() if p.is_dir() and (p / "config.json").is_file())
            if snaps:
                whisper_snap = str(snaps[0])
    whisper_eval = WhisperEvaluator(whisper_snap, device=device) if whisper_snap else None

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if dist_info.is_main:
        g2p_tag = model._g2p.backend if model._g2p is not None else "off"
        vo_info = accel.summary_dict(attn_used, liger_patched)
        print(
            f"[VeOmni-TTS:{args.head_type}] pf={args.patch_frames} r={args.lora_rank} g2p={g2p_tag} "
            f"trainable={n_train/1e6:.2f}M world={dist_info.world_size} | "
            f"jepa={args.enable_jepa}({args.jepa_predictor_mode}, EMA=L0..L{model.jepa_layer-1}) | "
            f"VeOmni={json.dumps(vo_info)}",
            flush=True,
        )

    max_train_ticks = max(60, int(round(args.max_target_sec * 24_000 / (256 * args.patch_frames))))
    max_eval_ticks = max(120, int(round(20.5 * 24_000 / (256 * args.patch_frames))))
    use_full_ref = args.prompt_order == "melle_icl"
    tick_hz = 24_000.0 / (256.0 * float(args.patch_frames))

    if use_indexed_jsonl:
        train_ds: Dataset = IndexedJSONLTTSDataset(
            train_manifests[0],
            args.vocos_dir,
            mvn,
            max_target_ticks=max_train_ticks,
            deterministic_eval=False,
            patch_frames=args.patch_frames,
            full_ref_utterance=use_full_ref,
            max_hours_per_epoch=args.max_hours_per_epoch,
            seed=args.seed,
        )
        est_tokens = train_ds.estimated_token_lengths(tick_hz, max_train_ticks)  # type: ignore[attr-defined]
        if dist_info.is_main:
            print(
                f"[VeOmni-TTS:IndexedJSONL] total_utts={train_ds.total_size:,} ({train_ds.total_hours:,.1f}h) | "  # type: ignore[attr-defined]
                f"virtual_shards={train_ds.num_virtual_shards} (active_utts_per_epoch={len(train_ds):,})",  # type: ignore[attr-defined]
                flush=True,
            )
    else:
        train_ds = P0TTSDataset(
            train_items, args.vocos_dir, mvn, max_target_ticks=max_train_ticks, deterministic_eval=False, patch_frames=args.patch_frames, full_ref_utterance=use_full_ref
        )
        est_tokens = [min(float(max_train_ticks), it.est_dur_sec * tick_hz) + 140.0 for it in train_items]

    dev_ds = P0TTSDataset(
        dev_items, args.vocos_dir, mvn, max_target_ticks=max_eval_ticks, deterministic_eval=True, patch_frames=args.patch_frames, full_ref_utterance=use_full_ref
    )
    test_ds = P0TTSDataset(
        test_items, args.vocos_dir, mvn, max_target_ticks=max_eval_ticks, deterministic_eval=True, patch_frames=args.patch_frames, full_ref_utterance=use_full_ref
    )

    sampler = VeOmniDynamicBatchSampler(
        lengths=est_tokens,
        batch_size=args.batch_size,
        max_tokens_per_gpu=vo_cfg.max_tokens_per_gpu,
        drop_last=True,
        seed=args.seed,
        rank=dist_info.rank,
        world_size=dist_info.world_size,
    )
    steps_per_epoch = max(1, len(sampler) // args.grad_accum)
    total_opt_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(50, int(0.05 * total_opt_steps))

    opt = torch.optim.AdamW(model.trainable_param_groups(lr_head=args.lr_head, lr_lora=args.lr_lora), betas=(0.9, 0.95))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = (step_idx - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    for _ in range(resume_opt_step):
        sched.step()
    metrics_file = Path(args.out_dir) / "metrics.jsonl"

    opt_step = resume_opt_step
    best_wer = resume_best_wer
    t_start = time.perf_counter()

    def _save_progress(completed_ep: int) -> None:
        if dist_info.is_main:
            ptmp = progress_json_p + ".tmp"
            with open(ptmp, "w", encoding="utf-8") as pf:
                json.dump(
                    {
                        "completed_epoch": completed_ep,
                        "opt_step": opt_step,
                        "total_opt_steps": total_opt_steps,
                        "best_wer": best_wer if math.isfinite(best_wer) else -1.0,
                    },
                    pf,
                    indent=2,
                )
            os.replace(ptmp, progress_json_p)

    for epoch in range(resume_epoch_start, args.epochs + 1):
        if isinstance(train_ds, IndexedJSONLTTSDataset) and train_ds.num_virtual_shards > 1:
            train_ds.set_virtual_epoch(epoch)
            sampler = VeOmniDynamicBatchSampler(
                lengths=train_ds.estimated_token_lengths(tick_hz, max_train_ticks),
                batch_size=args.batch_size,
                max_tokens_per_gpu=vo_cfg.max_tokens_per_gpu,
                drop_last=True,
                seed=args.seed,
                rank=dist_info.rank,
                world_size=dist_info.world_size,
            )
        sampler.set_epoch(epoch)
        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            collate_fn=collate_p0_tts,
            pin_memory=True,
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        a_sp = a_spec = a_stop = a_kl = a_asr = a_ctc = a_ctcb = a_mctc = a_mctcb = a_jepa = a_cos = a_std = 0.0
        mc = 0

        for batch in loader:
            if args.enable_jepa:
                g_prog_j = float(opt_step) / float(max(1, total_opt_steps))
                if args.jepa_exit_frac > 0.0 and g_prog_j >= args.jepa_exit_frac:
                    jepa_scale = 0.0
                else:
                    jepa_scale = min(1.0, float(opt_step + 1) / float(max(1, args.jepa_warmup_steps)))
                    if args.jepa_exit_frac > 0.0 and g_prog_j > args.jepa_decay_start_frac:
                        denom = max(1e-6, args.jepa_exit_frac - args.jepa_decay_start_frac)
                        t_p = min(1.0, (g_prog_j - args.jepa_decay_start_frac) / denom)
                        jepa_scale *= 0.5 * (1.0 + math.cos(math.pi * t_p))
                    elif args.jepa_cosine_decay and opt_step > total_opt_steps // 2:
                        prog = float(opt_step - total_opt_steps // 2) / float(max(1, total_opt_steps - total_opt_steps // 2))
                        jepa_scale *= 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            else:
                jepa_scale = 0.0

            kl_scale = min(1.0, float(opt_step) / float(max(1, args.melle_kl_warmup_steps)))
            ss_prob_eff = 0.0
            if args.sched_samp_prob > 0.0:
                g_prog = float(opt_step) / float(max(1, total_opt_steps))
                if g_prog >= args.sched_samp_start_frac:
                    ramp = min(1.0, (g_prog - args.sched_samp_start_frac) / 0.25)
                    ss_prob_eff = args.sched_samp_prob * ramp

            tgt_mel_d = batch["target_mel"].to(device, non_blocking=True)
            tgt_lens_d = batch["target_lens"].to(device, non_blocking=True)
            tgt_trunc_d = batch["target_truncated"].to(device, non_blocking=True)

            is_final_micro = (mc + 1) == args.grad_accum
            do_asr_micro = args.lambda_asr > 0.0 and ((args.grad_accum < 2) or (mc % 2 == 0))
            # Check if ALL ranks have at least 1 non-truncated item for ASR micro-pass so collective sync stays aligned
            if do_asr_micro and dist_info.distributed:
                has_valid_local = any(
                    batch["texts"][i].strip() and not bool(tgt_trunc_d[i].item())
                    for i in range(tgt_mel_d.size(0))
                )
                flag = torch.tensor([1 if has_valid_local else 0], device=device if dist.get_backend() == "nccl" else "cpu")
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                do_asr_micro = bool(flag.item() == 1)

            accel.set_gradient_sync(is_final_micro and not do_asr_micro)
            out = model.forward_train(
                texts=batch["texts"],
                ref_mel=batch["ref_mel"].to(device, non_blocking=True),
                ref_lens=batch["ref_lens"].to(device, non_blocking=True),
                target_mel=tgt_mel_d,
                target_lens=tgt_lens_d,
                target_valid_mask=batch["target_valid_mask"].to(device, non_blocking=True),
                target_truncated=tgt_trunc_d,
                ref_texts=batch.get("ref_texts"),
                ref_truncated=batch["ref_truncated"].to(device, non_blocking=True) if "ref_truncated" in batch else None,
                jepa_weight_scale=jepa_scale,
                kl_scale=kl_scale,
                sched_samp_prob_eff=ss_prob_eff,
            )
            (out["loss_total"] / float(args.grad_accum)).backward()

            if do_asr_micro:
                accel.set_gradient_sync(is_final_micro)
                asr_loss = model.compute_asr_loss(
                    target_mel=tgt_mel_d,
                    target_lens=tgt_lens_d,
                    texts=batch["texts"],
                    target_truncated=tgt_trunc_d,
                )
                if asr_loss is not None:
                    asr_mult = 2.0 if args.grad_accum >= 2 else 1.0
                    safe_asr = torch.where(torch.isfinite(asr_loss), asr_loss, torch.zeros_like(asr_loss))
                    (args.lambda_asr * asr_mult * safe_asr / float(args.grad_accum)).backward()
                    a_asr += float(safe_asr.item()) * asr_mult

            a_sp += float(out["loss_speech"].item())
            a_spec += float(out["loss_spectral"].item())
            a_stop += float(out["loss_stop"].item())
            a_kl += float(out["loss_kl"].item())
            a_ctc += float(out["loss_ctc"].item())
            a_ctcb += float(out["ctc_nonblank"].item())
            a_mctc += float(out["loss_mel_ctc"].item())
            a_mctcb += float(out["mel_ctc_nonblank"].item())
            a_jepa += float(out["loss_jepa"].item())
            a_cos += float(out["jepa_cos"].item())
            a_std += float(out["jepa_std"].item())
            mc += 1

            if is_final_micro:
                accel.sync_and_clip_grads(model, max_norm=1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if args.enable_jepa and jepa_scale > 0.0:
                    model.update_jepa_ema()
                opt_step += 1

                if dist_info.is_main and (opt_step == 1 or opt_step % 50 == 0 or opt_step == total_opt_steps):
                    vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                    rec = {
                        "type": "train",
                        "engine": "veomni",
                        "dp_mode": "fsdp2" if accel.fsdp_enabled else "ddp",
                        "head_type": args.head_type,
                        "patch_frames": args.patch_frames,
                        "ar_input_mode": args.ar_input_mode,
                        "sched_samp": round(ss_prob_eff, 3),
                        "enable_ctc": args.enable_ctc,
                        "enable_jepa": args.enable_jepa,
                        "jepa_predictor_mode": args.jepa_predictor_mode,
                        "epoch": epoch,
                        "step": opt_step,
                        "total_steps": total_opt_steps,
                        "loss_speech": round(a_sp / mc, 4),
                        "loss_spectral": round(a_spec / mc, 4),
                        "loss_stop": round(a_stop / mc, 4),
                        "loss_kl": round(a_kl / mc, 4),
                        "loss_asr": round(a_asr / mc, 4),
                        "loss_ctc": round(a_ctc / mc, 4),
                        "ctc_nonblank": round(a_ctcb / mc, 4),
                        "loss_mel_ctc": round(a_mctc / mc, 4),
                        "mel_ctc_nonblank": round(a_mctcb / mc, 4),
                        "loss_jepa": round(a_jepa / mc, 4),
                        "jepa_cos": round(a_cos / mc, 4),
                        "jepa_std": round(a_std / mc, 4),
                        "lr_head": round(sched.get_last_lr()[0], 6),
                        "peak_vram_gb": round(vram, 2),
                        "elapsed_s": round(time.perf_counter() - t_start, 1),
                    }
                    print(json.dumps(rec), flush=True)
                    with metrics_file.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                a_sp = a_spec = a_stop = a_kl = a_asr = a_ctc = a_ctcb = a_mctc = a_mctcb = a_jepa = a_cos = a_std = 0.0
                mc = 0

                if opt_step % 500 == 0:
                    mid_sd = model.export_state_dict()
                    if dist_info.is_main:
                        ckpt_tmp = os.path.join(args.out_dir, "last_tts.pt.tmp")
                        torch.save(mid_sd, ckpt_tmp)
                        os.replace(ckpt_tmp, os.path.join(args.out_dir, "last_tts.pt"))
                    _save_progress(epoch - 1)
                    del mid_sd

                if args.eval_every_steps > 0 and (opt_step % args.eval_every_steps == 0) and (opt_step % steps_per_epoch != 0):
                    dist_barrier(dist_info)
                    mid_wav_dir = os.path.join(args.out_dir, "samples", f"step{opt_step:05d}")
                    mid_res = evaluate_tts_veomni(
                        model,
                        accel,
                        dev_ds,
                        vocos,
                        mvn,
                        device,
                        out_wav_dir=mid_wav_dir,
                        n_samples=args.eval_samples,
                        cfg_scale=args.eval_cfg_scale,
                        stop_threshold=args.stop_threshold,
                        whisper_eval=whisper_eval,
                        dist_info=dist_info,
                    )
                    mid_sd2 = model.export_state_dict()
                    if dist_info.is_main:
                        mrec = {
                            "type": "dev_eval_step",
                            "engine": "veomni",
                            "head_type": args.head_type,
                            "enable_jepa": args.enable_jepa,
                            "jepa_predictor_mode": args.jepa_predictor_mode,
                            "epoch": epoch,
                            "step": opt_step,
                            **mid_res,
                        }
                        print(json.dumps(mrec), flush=True)
                        with metrics_file.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(mrec) + "\n")
                        mcand = [
                            float(v["whisper_wer"])  # type: ignore[index]
                            for k_m, v in mid_res.items()
                            if k_m.startswith("steps_1") and float(v["whisper_wer"]) >= 0  # type: ignore[index]
                        ]
                        ms1 = min(mcand) if mcand else -1.0
                        best_tts_p = os.path.join(args.out_dir, "best_tts.pt")
                        if (ms1 >= 0 and ms1 < best_wer) or (not os.path.exists(best_tts_p)):
                            if ms1 >= 0 and ms1 < best_wer:
                                best_wer = ms1
                            torch.save(mid_sd2, best_tts_p)
                    del mid_sd2
                    dist_barrier(dist_info)
                    model.train()

                if args.max_steps > 0 and opt_step >= args.max_steps:
                    break

        # Collective DTensor export BEFORE evaluation so epoch weights are always safely persisted first!
        tts_sd = model.export_state_dict()
        if dist_info.is_main:
            ckpt_tmp = os.path.join(args.out_dir, "last_tts.pt.tmp")
            torch.save(tts_sd, ckpt_tmp)
            os.replace(ckpt_tmp, os.path.join(args.out_dir, "last_tts.pt"))
        dist_barrier(dist_info)

        ev_every = max(1, int(args.eval_every_epochs))
        did_eval = False
        eval_res: Dict[str, object] = {}
        if epoch == 1 or epoch % ev_every == 0 or epoch == args.epochs or (args.max_steps > 0 and opt_step >= args.max_steps):
            did_eval = True
            wav_dir = os.path.join(args.out_dir, "samples", f"ep{epoch:02d}")
            eval_res = evaluate_tts_veomni(
                model,
                accel,
                dev_ds,
                vocos,
                mvn,
                device,
                out_wav_dir=wav_dir,
                n_samples=min(8, args.eval_samples) if args.max_steps > 0 else args.eval_samples,
                cfg_scale=args.eval_cfg_scale,
                stop_threshold=args.stop_threshold,
                whisper_eval=whisper_eval,
                dist_info=dist_info,
            )

        if dist_info.is_main and did_eval:
            rec = {
                "type": "dev_eval",
                "engine": "veomni",
                "head_type": args.head_type,
                "enable_jepa": args.enable_jepa,
                "jepa_predictor_mode": args.jepa_predictor_mode,
                "epoch": epoch,
                "step": opt_step,
                **eval_res,
            }
            print(json.dumps(rec), flush=True)
            with metrics_file.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

            cand_wers = [
                float(v["whisper_wer"])  # type: ignore[index]
                for k_mode, v in eval_res.items()
                if k_mode.startswith("steps_1") and float(v["whisper_wer"]) >= 0  # type: ignore[index]
            ]
            s1_wer = min(cand_wers) if cand_wers else -1.0
            best_tts_p = os.path.join(args.out_dir, "best_tts.pt")
            if (s1_wer >= 0 and s1_wer < best_wer) or (not os.path.exists(best_tts_p)):
                if s1_wer >= 0 and s1_wer < best_wer:
                    best_wer = s1_wer
                torch.save(tts_sd, best_tts_p)
        _save_progress(epoch)
        del tts_sd
        dist_barrier(dist_info)

        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    best_p = os.path.join(args.out_dir, "best_tts.pt")
    if os.path.exists(best_p):
        accel.load_plain_weights_into_fsdp2(model, torch.load(best_p, map_location="cpu"))
    dist_barrier(dist_info)

    final_res = evaluate_tts_veomni(
        model,
        accel,
        test_ds,
        vocos,
        mvn,
        device,
        out_wav_dir=os.path.join(args.out_dir, "samples", "test_final"),
        n_samples=min(12, args.eval_samples) if args.max_steps > 0 else max(args.final_eval_samples, args.eval_samples),
        step_list=(1, 2, 8),
        cfg_scale=args.eval_cfg_scale,
        stop_threshold=args.stop_threshold,
        whisper_eval=whisper_eval,
        dist_info=dist_info,
    )
    if dist_info.is_main:
        summary_path = os.path.join(args.out_dir, "eval_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "engine": "veomni",
                    "head_type": args.head_type,
                    "train_splits": splits,
                    "patch_frames": args.patch_frames,
                    "use_g2p": args.use_g2p,
                    "enable_jepa": args.enable_jepa,
                    "jepa_predictor_mode": args.jepa_predictor_mode,
                    "world_size": dist_info.world_size,
                    "veomni": accel.summary_dict(attn_used, liger_patched),
                    "test_clean": final_res,
                },
                f,
                indent=2,
            )
        print(f"[VeOmni-TTS:{args.head_type}] FINAL SUMMARY -> {summary_path}\n{json.dumps(final_res, indent=2)}", flush=True)
    dist_barrier(dist_info)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    vo_cfg = load_veomni_yaml_overrides(args, parser)
    dist_info = init_distributed()
    try:
        _run_tts_main(args, vo_cfg, dist_info)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
