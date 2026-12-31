#!/usr/bin/env python3
"""P0-2 Controlled 3-Arm Codec-Free Streaming TTS Training & Evaluation Script.

Compares 3 Mel-space streaming generation heads on identical Qwen2.5-0.5B + LibriTTS-R + Vocos-24kHz:
  - GPU 2 (`--head-type vae`):         Single-Step Mel VAE + PostNet (MELLE / Mel-LLM baseline)
  - GPU 3 (`--head-type mlp_mf`):      4-Layer Flat MLP One-Step MeanFlow (800-dim)
  - GPU 9 (`--head-type temporal_mf`): 4-Layer Temporal MeanFlow + 2-Frame Lookback (main proposal)

Evaluates synthesized .wav samples using local Whisper-large-v3 WER, 85 ms seam jump ratio,
and median per-tick synthesis latency across 1-step / 2-step / 8-step sampling.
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
from torch.utils.data import DataLoader

from jepa_duplex.config import AudioConfig
from jepa_duplex.data_p0 import (
    LengthBucketBatchSampler,
    MusanNoisePool,
    P0ASRDataset,
    collate_p0_asr,
    load_librispeech_splits,
    normalize_english_text,
    resample_to_24k,
)
from jepa_duplex.data_p0_tts import (
    P0TTSDataset,
    VocosMelHelper,
    collate_p0_tts,
    fit_or_load_vocos_mvn,
    load_libritts_r_manifest,
    load_libritts_r_splits,
)
from jepa_duplex.dist_utils import (
    DistInfo,
    allreduce_trainable_grads,
    broadcast_trainable_and_ema,
    cleanup_distributed,
    dist_barrier,
    gather_list_across_ranks,
    init_distributed,
)
from jepa_duplex.qwen_p0_tts import QwenCodecFreeTTSModel, QwenTTSConfig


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


def compute_4gram_rep_rate(hyps: List[str]) -> float:
    rep_utts = 0
    valid = 0
    for h in hyps:
        words = normalize_english_text(h).split()
        if len(words) < 4:
            continue
        valid += 1
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        if len(set(ngrams)) < len(ngrams):
            rep_utts += 1
    return round(100.0 * rep_utts / max(1, valid), 2)


@torch.no_grad()
def evaluate_tts(
    model: QwenCodecFreeTTSModel,
    eval_ds: P0TTSDataset,
    vocos: VocosMelHelper,
    mvn,
    device: torch.device,
    out_wav_dir: str,
    n_samples: int = 24,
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
        local_indices = all_indices[dist_info.rank :: dist_info.world_size]
    else:
        local_indices = all_indices
    pf = model.cfg.patch_frames
    tick_sec = (pf * 256.0) / 24_000.0
    scale = 8.0 / float(pf)
    min_t = max(5, int(round(5 * scale)))
    if model.cfg.head_type == "vae":
        eval_modes: List[Tuple[str, int, float, float]] = [("steps_1", 1, 1.0, 0.8)]
    elif model.cfg.head_type == "melle":
        # Evaluate both stochastic Latent Sampling (temp=0.8) and mean decoding (temp=0.0, MELLE Table 4 ✦)
        eval_modes = [("steps_1", 1, 1.0, 0.8), ("steps_1_mean", 1, 1.0, 0.0)]
    else:
        eval_modes = [(f"steps_{ns}", ns, 1.0, 1.0) for ns in step_list]
        if cfg_scale > 1.01:
            eval_modes.append((f"steps_1_cfg{cfg_scale:g}", 1, cfg_scale, 1.0))
            if 2 in step_list:
                eval_modes.append((f"steps_2_cfg{cfg_scale:g}", 2, cfg_scale, 1.0))

    results: Dict[str, object] = {}

    for mode_key, ns, cs, smp_temp in eval_modes:
        local_wavs: List[np.ndarray] = []
        local_meta: List[tuple] = []
        for idx in local_indices:
            sample = eval_ds[idx]
            ref_mel = sample["ref_mel"].to(device)
            gt_sec = float(sample["target_mel"].shape[0]) * tick_sec
            norm_t = str(sample["norm_text"])
            max_t = min(int(round(220 * scale)), max(int(round(35 * scale)), len(norm_t) * int(round(4 * scale))))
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
            mel_raw = mel_norm * mvn_std + mvn_mean
            wav_t = vocos.patches_to_wav(mel_raw).cpu().numpy()
            wav_t = np.clip(wav_t, -0.99, 0.99).astype(np.float32)

            local_wavs.append(wav_t)
            local_meta.append(
                (
                    idx,
                    str(sample["norm_text"]),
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
        local_records = [
            (m[0], m[1], hyp, m[2], m[3], m[4], m[5], m[6])
            for m, hyp in zip(local_meta, local_hyps)
        ]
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
        wer_4_10s = -1.0
        n_4_10s = 0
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
                    b_refs = [refs[i] for i in b_idx]
                    b_hyps = [hyps[i] for i in b_idx]
                    b_wer = round(compute_wer_list(b_refs, b_hyps) * 100.0, 2)
                    buckets[bname] = {"wer": b_wer, "n": len(b_idx)}
                    if bname == "mel_llm_4_10s":
                        wer_4_10s = b_wer
                        n_4_10s = len(b_idx)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-2: Codec-Free Streaming TTS (VAE vs MLP-MF vs Temporal-MF)")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/pxieaf/home2/hf_cache/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
    )
    parser.add_argument("--data-root", type=str, default="/home/pxieaf/home2/jepa_duplex_data/libritts_r")
    parser.add_argument(
        "--train-splits",
        type=str,
        default="train-clean-100",
        help="Comma-separated LibriTTS-R splits (use train-clean-100,train-clean-360,train-other-500 for full 585h)",
    )
    parser.add_argument("--vocos-dir", type=str, default="/home/pxieaf/home2/jepa_duplex_data/vocos_24khz")
    parser.add_argument("--whisper-dir", type=str, default="/home/pxieaf/home2/hf_cache/hub/models--openai--whisper-large-v3/snapshots")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--head-type", choices=["vae", "melle", "mlp_mf", "temporal_mf"], required=True)
    parser.add_argument("--patch-frames", type=int, default=8, help="Time reduction factor r (2 for Mel-LLM/MELLE, 4 for unified 43ms, 8 for 85ms)")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--sys-proj-type", choices=["auto", "mlp2", "prenet"], default="auto")
    parser.add_argument("--use-g2p", action="store_true", help="Enable cached English G2P phoneme front-end (MELLE Sec 4.1)")
    parser.add_argument("--stop-tail-ticks", type=int, default=1, help="Number of tail ticks marked 1.0 for stop_head (2-3 prevents AR overshoot)")
    parser.add_argument("--stop-threshold", type=float, default=0.5)
    parser.add_argument("--sched-samp-prob", type=float, default=0.0, help="Detached 1-pass scheduled sampling probability on AR Mel history")
    parser.add_argument("--sched-samp-start-frac", type=float, default=0.15, help="Training progress fraction where scheduled sampling ramps in")
    parser.add_argument("--max-target-sec", type=float, default=14.0, help="Max target utterance seconds during training")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--lr-lora", type=float, default=2e-4)
    parser.add_argument("--prompt-order", choices=["text_first", "ref_first", "melle_icl"], default="ref_first")
    parser.add_argument("--prenet-dropout", type=float, default=0.0, help="0.5 for MELLE/Mel-LLM Pre-Net dropout (train & inference)")
    parser.add_argument("--melle-dropout", type=float, default=0.5)
    parser.add_argument("--melle-kl-weight", type=float, default=0.05)
    parser.add_argument("--melle-kl-warmup-steps", type=int, default=400)
    parser.add_argument("--melle-flux-weight", type=float, default=0.5)
    parser.add_argument("--melle-icl-prob", type=float, default=0.75)
    parser.add_argument("--lambda-asr", type=float, default=0.0, help="Shared-backbone Mel->Text alignment weight")
    parser.add_argument("--ar-input-mode", choices=["full", "haar_coarse"], default="full")
    parser.add_argument("--history-noise", type=float, default=0.08)
    parser.add_argument("--span-mask-prob", type=float, default=0.0)
    parser.add_argument("--full-mask-prob", type=float, default=0.0)
    parser.add_argument("--text-drop-prob", type=float, default=0.0)
    parser.add_argument("--eval-cfg-scale", type=float, default=1.0)
    parser.add_argument("--enable-ctc", action="store_true", help="Enable training-only Character-CTC alignment head")
    parser.add_argument("--lambda-ctc", type=float, default=0.5)
    parser.add_argument("--ctc-upsample", type=int, default=4)
    parser.add_argument("--mel-ctc-ear-ckpt", type=str, default="", help="Path to frozen MelCTCEar checkpoint for serial 1-step Mel-CTC")
    parser.add_argument("--lambda-mel-ctc", type=float, default=0.5)
    parser.add_argument("--learnable-mask-embed", action="store_true")
    parser.add_argument("--lookback-drop-prob", type=float, default=0.0)
    parser.add_argument("--enable-jepa", action="store_true", help="Enable training-only System-Side Clean-Target Causal JEPA")
    parser.add_argument(
        "--jepa-predictor-mode",
        choices=["mlp", "upper_llm", "mid_linear", "upper_mlp"],
        default="mlp",
        help="Tap x readout: mlp = mid/MLP, upper_llm = top/linear, mid_linear = mid/linear, upper_mlp = top/MLP",
    )
    parser.add_argument("--jepa-layer", type=int, default=-1, help="Tap/EMA shallow depth (-1 = 2/3 depth automatically)")
    parser.add_argument("--jepa-ema-decay", type=float, default=0.996)
    parser.add_argument("--jepa-horizons", type=str, default="0,1,2,3")
    parser.add_argument("--lambda-jepa", type=float, default=0.2)
    parser.add_argument("--jepa-warmup-steps", type=int, default=200)
    parser.add_argument("--jepa-cosine-decay", action="store_true")
    parser.add_argument("--jepa-decay-start-frac", type=float, default=0.0, help="Progress fraction where TTS JEPA cosine phase-out begins")
    parser.add_argument("--jepa-exit-frac", type=float, default=0.0, help="Progress fraction where TTS JEPA reaches exact 0.0 and disables EMA")
    parser.add_argument("--eval-samples", type=int, default=24)
    parser.add_argument("--final-eval-samples", type=int, default=200, help="Number of test-clean utterances evaluated on best checkpoint")
    parser.add_argument("--eval-every-epochs", type=int, default=2, help="Run dev TTS generation eval every N epochs (plus ep 1 & final)")
    parser.add_argument("--eval-every-steps", type=int, default=0, help="Optional mid-epoch dev TTS eval every N optimizer steps (0 = epoch-end only)")
    parser.add_argument(
        "--init-asr-lora-ckpt",
        type=str,
        default="",
        help="Optional trained ASR checkpoint (e.g. 460h best_inference.pt) to warm-start all Qwen LoRA layers",
    )
    parser.add_argument(
        "--merge-asr-lora-init",
        action="store_true",
        help="Mode-2 Unified Dual-Task: merge Stage-A ASR LoRA into frozen base LLM and attach fresh shared LoRA_2",
    )
    parser.add_argument("--merge-asr-lora-alpha", type=int, default=0)
    parser.add_argument(
        "--asr-loss-verbatim",
        action="store_true",
        help="Supervise compute_asr_loss on verbatim lowercase English words (ASR_PROMPT) even when TTS uses --use-g2p",
    )
    parser.add_argument("--asr-mix-librispeech-root", type=str, default="", help="Optional data_root containing librispeech/ & musan/ for 16k+24k ASR replay")
    parser.add_argument("--asr-mix-librispeech-splits", type=str, default="", help="Optional LibriSpeech splits (e.g. train-clean-100) mixed 50/50 into L_ASR")
    parser.add_argument("--asr-mix-p-noise", type=float, default=0.4, help="MUSAN noise prob on LibriSpeech ASR replay batches")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dist_info = init_distributed()
    try:
        _run_tts_main(args, dist_info)
    finally:
        cleanup_distributed()


def _run_tts_main(args: argparse.Namespace, dist_info: DistInfo) -> None:
    set_seed(args.seed)
    if dist_info.is_main:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as cf:
            json.dump({**vars(args), "world_size": dist_info.world_size}, cf, indent=2)
    dist_barrier(dist_info)
    device = dist_info.device

    splits = [s.strip() for s in args.train_splits.split(",") if s.strip()]
    if dist_info.is_main:
        train_items = load_libritts_r_splits(args.data_root, splits)
        dev_items = load_libritts_r_manifest(args.data_root, "dev-clean")
        test_items = load_libritts_r_manifest(args.data_root, "test-clean")
        mvn_path = os.path.join(args.data_root, "mvn_libritts_r_vocos100.npz")
        mvn = fit_or_load_vocos_mvn(mvn_path, train_items, args.vocos_dir)
    dist_barrier(dist_info)
    if not dist_info.is_main:
        train_items = load_libritts_r_splits(args.data_root, splits)
        dev_items = load_libritts_r_manifest(args.data_root, "dev-clean")
        test_items = load_libritts_r_manifest(args.data_root, "test-clean")
        mvn_path = os.path.join(args.data_root, "mvn_libritts_r_vocos100.npz")
        mvn = fit_or_load_vocos_mvn(mvn_path, train_items, args.vocos_dir)

    if dist_info.is_main:
        print(
            f"[P0-2:{args.head_type}] world={dist_info.world_size} splits={splits} train={len(train_items)} "
            f"dev={len(dev_items)} test={len(test_items)} | mvn mean=[{mvn.mean.min():.2f},{mvn.mean.max():.2f}] "
            f"std=[{mvn.std.min():.2f},{mvn.std.max():.2f}]",
            flush=True,
        )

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
    model = QwenCodecFreeTTSModel(cfg).to(device)
    if args.init_asr_lora_ckpt:
        n_loaded = model.load_asr_lora_init(args.init_asr_lora_ckpt)
        n_proj = getattr(model, "_last_asr_init_proj_tensors", 0)
        mode_tag = "MERGED-INTO-BASE + FRESH-LORA2 (Mode-2)" if args.merge_asr_lora_init else "IN-PLACE-LORA (Mode-1)"
        if dist_info.is_main:
            print(
                f"[P0-2:{args.head_type}] Warm-started {n_loaded} tensors (proj_tensors={n_proj}, mode={mode_tag}) from ASR ckpt: {args.init_asr_lora_ckpt}",
                flush=True,
            )
    broadcast_trainable_and_ema(model, dist_info)
    set_seed(args.seed + 1000 + dist_info.rank)
    vocos = VocosMelHelper(args.vocos_dir, device=device, patch_frames=args.patch_frames)

    whisper_snap = None
    if args.whisper_dir and os.path.isdir(args.whisper_dir):
        if os.path.isfile(os.path.join(args.whisper_dir, "config.json")):
            whisper_snap = args.whisper_dir
        else:
            snaps = sorted(
                p for p in Path(args.whisper_dir).iterdir() if p.is_dir() and (p / "config.json").is_file()
            )
            if snaps:
                whisper_snap = str(snaps[0])
    whisper_eval = WhisperEvaluator(whisper_snap, device=device) if whisper_snap else None

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if dist_info.is_main:
        g2p_tag = model._g2p.backend if model._g2p is not None else "off"
        print(
            f"[P0-2:{args.head_type}] pf={args.patch_frames} r={args.lora_rank} g2p={g2p_tag} sys_proj={args.sys_proj_type} "
            f"trainable={n_train/1e6:.2f}M on {device} (world={dist_info.world_size}) | "
            f"jepa={args.enable_jepa}({args.jepa_predictor_mode}, EMA=L0..L{model.jepa_layer-1}) | whisper={whisper_snap}",
            flush=True,
        )

    max_train_ticks = max(60, int(round(args.max_target_sec * 24_000 / (256 * args.patch_frames))))
    max_eval_ticks = max(120, int(round(20.5 * 24_000 / (256 * args.patch_frames))))
    use_full_ref = args.prompt_order == "melle_icl"
    train_ds = P0TTSDataset(
        train_items,
        args.vocos_dir,
        mvn,
        max_target_ticks=max_train_ticks,
        deterministic_eval=False,
        patch_frames=args.patch_frames,
        full_ref_utterance=use_full_ref,
    )
    dev_ds = P0TTSDataset(
        dev_items,
        args.vocos_dir,
        mvn,
        max_target_ticks=max_eval_ticks,
        deterministic_eval=True,
        patch_frames=args.patch_frames,
        full_ref_utterance=use_full_ref,
    )
    test_ds = P0TTSDataset(
        test_items,
        args.vocos_dir,
        mvn,
        max_target_ticks=max_eval_ticks,
        deterministic_eval=True,
        patch_frames=args.patch_frames,
        full_ref_utterance=use_full_ref,
    )

    sampler = LengthBucketBatchSampler(
        lengths=[it.byte_size for it in train_items],
        batch_size=args.batch_size,
        drop_last=True,
        seed=args.seed,
        rank=dist_info.rank,
        world_size=dist_info.world_size,
    )
    asr_replay_loader: Optional[DataLoader] = None
    asr_replay_sampler: Optional[LengthBucketBatchSampler] = None
    asr_replay_iter = None
    asr_replay_epoch = 1
    if args.asr_mix_librispeech_root.strip() and args.asr_mix_librispeech_splits.strip() and args.lambda_asr > 0.0:
        ls_splits = [s.strip() for s in args.asr_mix_librispeech_splits.split(",") if s.strip()]
        ls_items = load_librispeech_splits(os.path.join(args.asr_mix_librispeech_root, "librispeech"), ls_splits)
        musan_p = os.path.join(args.asr_mix_librispeech_root, "musan")
        ls_noise = MusanNoisePool(musan_p, target_sr=24_000, split="train") if os.path.isdir(musan_p) else None
        ls_audio_cfg = AudioConfig.from_preset("vocos24k_43ms")
        ls_ds = P0ASRDataset(
            ls_items,
            mvn=mvn,
            cfg=ls_audio_cfg,
            noise_pool=ls_noise,
            p_noise=args.asr_mix_p_noise,
            snr_range=(0.0, 20.0),
            train_seed=args.seed + 77,
            vocos_dir=args.vocos_dir,
        )
        asr_replay_sampler = LengthBucketBatchSampler(
            lengths=[it.byte_size for it in ls_items],
            batch_size=args.batch_size,
            drop_last=True,
            seed=args.seed + 77,
            rank=dist_info.rank,
            world_size=dist_info.world_size,
        )
        asr_replay_sampler.set_epoch(asr_replay_epoch)
        asr_replay_loader = DataLoader(
            ls_ds,
            batch_sampler=asr_replay_sampler,
            num_workers=max(1, args.num_workers // 2),
            collate_fn=collate_p0_asr,
            pin_memory=True,
        )
        asr_replay_iter = iter(asr_replay_loader)
        if dist_info.is_main:
            print(
                f"[P0-2:DualTask-ASR-Replay] Enabled 50/50 16k+24k ASR replay on {len(ls_items)} LibriSpeech items (p_noise={args.asr_mix_p_noise})",
                flush=True,
            )
    steps_per_epoch = max(1, len(sampler) // args.grad_accum)
    total_opt_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(50, int(0.05 * total_opt_steps))

    all_trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(model.trainable_param_groups(lr_head=args.lr_head, lr_lora=args.lr_lora), betas=(0.9, 0.95))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = (step_idx - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    metrics_file = Path(args.out_dir) / "metrics.jsonl"

    opt_step = 0
    best_wer = float("inf")
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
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

            # Separate backward for shared-backbone Mel->Text ASR alignment (0 extra peak VRAM!)
            if args.lambda_asr > 0.0:
                do_asr_micro = (args.grad_accum < 2) or (mc % 2 == 0)
                if do_asr_micro:
                    use_ls_replay = (asr_replay_iter is not None) and ((opt_step + mc) % 2 == 1)
                    if use_ls_replay:
                        try:
                            ls_b = next(asr_replay_iter)  # type: ignore[arg-type]
                        except StopIteration:
                            if asr_replay_sampler is not None:
                                asr_replay_epoch += 1
                                asr_replay_sampler.set_epoch(asr_replay_epoch)
                            asr_replay_iter = iter(asr_replay_loader)  # type: ignore[arg-type]
                            ls_b = next(asr_replay_iter)
                        asr_loss = model.compute_asr_loss(
                            target_mel=ls_b["user_mel"].to(device, non_blocking=True),
                            target_lens=ls_b["audio_lens"].to(device, non_blocking=True),
                            texts=ls_b["texts"],
                            target_truncated=None,
                        )
                    else:
                        asr_loss = model.compute_asr_loss(
                            target_mel=tgt_mel_d,
                            target_lens=tgt_lens_d,
                            texts=batch["texts"],
                            target_truncated=tgt_trunc_d,
                        )
                    if asr_loss is not None and torch.isfinite(asr_loss):
                        asr_mult = 2.0 if args.grad_accum >= 2 else 1.0
                        (args.lambda_asr * asr_mult * asr_loss / float(args.grad_accum)).backward()
                        a_asr += float(asr_loss.item()) * asr_mult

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

            if mc == args.grad_accum:
                allreduce_trainable_grads(all_trainable_params, dist_info)
                torch.nn.utils.clip_grad_norm_(all_trainable_params, 1.0)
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

                if dist_info.is_main and opt_step % 500 == 0:
                    ckpt_tmp = os.path.join(args.out_dir, "last_tts.pt.tmp")
                    torch.save(model.export_state_dict(), ckpt_tmp)
                    os.replace(ckpt_tmp, os.path.join(args.out_dir, "last_tts.pt"))

                if args.eval_every_steps > 0 and (opt_step % args.eval_every_steps == 0) and (opt_step % steps_per_epoch != 0):
                    dist_barrier(dist_info)
                    mid_wav_dir = os.path.join(args.out_dir, "samples", f"step{opt_step:05d}")
                    mid_res = evaluate_tts(
                        model,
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
                    if dist_info.is_main:
                        mrec = {
                            "type": "dev_eval_step",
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
                            torch.save(model.export_state_dict(), best_tts_p)
                    dist_barrier(dist_info)
                    model.train()

                if args.max_steps > 0 and opt_step >= args.max_steps:
                    break

        # Always persist epoch checkpoint BEFORE distributed evaluation so weights are safe on disk!
        if dist_info.is_main:
            ckpt_tmp = os.path.join(args.out_dir, "last_tts.pt.tmp")
            torch.save(model.export_state_dict(), ckpt_tmp)
            os.replace(ckpt_tmp, os.path.join(args.out_dir, "last_tts.pt"))
        dist_barrier(dist_info)

        # Evaluate across all DDP ranks in parallel
        ev_every = max(1, int(args.eval_every_epochs))
        if epoch == 1 or epoch % ev_every == 0 or epoch == args.epochs or (args.max_steps > 0 and opt_step >= args.max_steps):
            wav_dir = os.path.join(args.out_dir, "samples", f"ep{epoch:02d}")
            eval_res = evaluate_tts(
                model,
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
            if dist_info.is_main:
                rec = {
                    "type": "dev_eval",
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
                    torch.save(model.export_state_dict(), best_tts_p)
        if dist_info.is_main:
            torch.save(model.export_state_dict(), os.path.join(args.out_dir, "last_tts.pt"))
        dist_barrier(dist_info)

        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    # Final test-clean evaluation on best checkpoint sharded across all DDP ranks
    best_p = os.path.join(args.out_dir, "best_tts.pt")
    if os.path.exists(best_p):
        model.load_state_dict(torch.load(best_p, map_location=device), strict=False)
    dist_barrier(dist_info)
    final_res = evaluate_tts(
        model,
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
                    "head_type": args.head_type,
                    "train_splits": splits,
                    "patch_frames": args.patch_frames,
                    "use_g2p": args.use_g2p,
                    "enable_jepa": args.enable_jepa,
                    "jepa_predictor_mode": args.jepa_predictor_mode,
                    "world_size": dist_info.world_size,
                    "test_clean": final_res,
                },
                f,
                indent=2,
            )
        print(f"[P0-2:{args.head_type}] FINAL SUMMARY -> {summary_path}\n{json.dumps(final_res, indent=2)}", flush=True)
    dist_barrier(dist_info)


if __name__ == "__main__":
    main()
