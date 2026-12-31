#!/usr/bin/env python3
"""P0-3 Route-B Pure Encoder-Free Training & Evaluation Script on real Qwen2.5 / Qwen3 (NO CTC).

Runs strictly controlled 3-arm comparison on GPU 2 / 3 / 9 with identical backbone,
all-layer Mel-LLM LoRA, frame-wise 2-layer MLP projector, clean-first noise curriculum,
length-bucketed batching, and identical 0-overhead inference architecture:
  - Arm 1 (`--aux-mode none`): Pure Encoder-Free Mel-LLM baseline (L_text only)
  - Arm 2 (`--aux-mode jepa`): Clean-Target Multi-Horizon Causal JEPA at L16 (core innovation)
  - Arm 3 (`--aux-mode vap`):  Voice Activity Projection control at L16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from jepa_duplex.config import AUDIO_PRESETS, AudioConfig
from jepa_duplex.data_p0 import (
    LengthBucketBatchSampler,
    MusanNoisePool,
    P0ASRDataset,
    UtteranceItem,
    collate_p0_asr,
    fit_or_load_librispeech_mvn,
    load_jsonl_manifest,
    load_jsonl_manifests,
    load_librispeech_manifest,
    load_librispeech_splits,
    load_voicebench_subset,
    normalize_english_text,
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
from jepa_duplex.qwen_p0_asr import ASR_PROMPT, SPOKEN_QA_PROMPT, QwenEncoderFreeModel, QwenP0Config


def compute_wer_list(refs: List[str], hyps: List[str]) -> float:
    norm_refs = [normalize_english_text(r) for r in refs]
    norm_hyps = [normalize_english_text(h) for h in hyps]
    try:
        import jiwer

        return float(jiwer.wer(norm_refs, norm_hyps))
    except ImportError:
        total_err = 0
        total_words = 0
        for r, h in zip(norm_refs, norm_hyps):
            rw, hw = r.split(), h.split()
            total_words += max(len(rw), 1)
            dp = list(range(len(hw) + 1))
            for i in range(1, len(rw) + 1):
                prev = dp[0]
                dp[0] = i
                for j in range(1, len(hw) + 1):
                    cur = dp[j]
                    dp[j] = prev if rw[i - 1] == hw[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
                    prev = cur
            total_err += dp[-1]
        return float(total_err) / max(total_words, 1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_asr_split(
    model: QwenEncoderFreeModel,
    dataset: P0ASRDataset,
    batch_size: int,
    device: torch.device,
    max_samples: Optional[int] = None,
    num_workers: int = 4,
    dist_info: Optional[DistInfo] = None,
) -> Dict[str, object]:
    model.eval()
    total_n = min(len(dataset), max_samples) if max_samples is not None else len(dataset)
    base_indices = list(range(total_n))
    # Sort descending by audio duration BEFORE interleaved multi-GPU sharding:
    # 1) Every rank gets identical length distribution (balanced DDP eval);
    # 2) Adjacent items inside each eval batch have near-identical lengths (2-4x less padding waste);
    # 3) Original g_idx ordering is restored below -> bit-for-bit identical WER & samples!
    if hasattr(dataset, "items") and len(getattr(dataset, "items")) >= total_n:
        items_ref = getattr(dataset, "items")
        base_indices.sort(key=lambda idx: float(items_ref[idx].sort_length), reverse=True)
    if dist_info is not None and dist_info.distributed:
        local_indices = base_indices[dist_info.rank :: dist_info.world_size]
    else:
        local_indices = base_indices
    sub_ds = torch.utils.data.Subset(dataset, local_indices)

    loader = DataLoader(
        sub_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_p0_asr,
        pin_memory=True,
    )
    tick_hz = float(model.cfg.audio.tick_hz)
    local_triples: List[tuple] = []
    t0 = time.perf_counter()
    offset = 0
    for batch in loader:
        user_mel = batch["user_mel"].to(device, non_blocking=True)
        audio_lens = batch["audio_lens"].to(device, non_blocking=True)
        max_sec = float(audio_lens.max().item()) / max(tick_hz, 1.0)
        batch_max_tok = min(96, max(32, int(math.ceil(max_sec * 7.0)) + 24))
        preds = model.generate_text(user_mel, audio_lens, prompt_text=ASR_PROMPT, max_new_tokens=batch_max_tok)
        b_refs = batch["texts"]
        for j in range(len(preds)):
            g_idx = local_indices[offset + j]
            local_triples.append((g_idx, b_refs[j], preds[j]))
        offset += len(preds)

    if dist_info is not None and dist_info.distributed:
        all_triples = gather_list_across_ranks(local_triples, dist_info)
        all_triples.sort(key=lambda x: x[0])
    else:
        all_triples = local_triples

    refs = [t[1] for t in all_triples]
    hyps = [t[2] for t in all_triples]
    elapsed = time.perf_counter() - t0
    wer = compute_wer_list(refs, hyps)
    samples = [{"ref": refs[i], "hyp": normalize_english_text(hyps[i])} for i in range(min(5, len(refs)))]
    return {"wer": round(wer * 100.0, 2), "n": len(refs), "sec": round(elapsed, 1), "samples": samples}


@torch.no_grad()
def evaluate_voicebench_openbookqa(
    model: QwenEncoderFreeModel,
    voicebench_dir: str,
    mvn,
    audio_cfg: AudioConfig,
    device: torch.device,
    max_samples: int = 455,
    batch_size: int = 16,
    vocos_dir: Optional[str] = None,
    dist_info: Optional[DistInfo] = None,
) -> Optional[Dict[str, object]]:
    rows = load_voicebench_subset(
        voicebench_dir, "openbookqa", mvn=mvn, cfg=audio_cfg, max_items=max_samples, vocos_dir=vocos_dir
    )
    if not rows:
        return None
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: int(rows[i]["user_mel"].size(0)), reverse=True)
    if dist_info is not None and dist_info.distributed:
        local_idx = order[dist_info.rank :: dist_info.world_size]
    else:
        local_idx = order
    vb_bsz = max(1, min(16, int(batch_size)))
    local_hits: List[int] = []
    for st in range(0, len(local_idx), vb_bsz):
        chunk = [rows[i] for i in local_idx[st : st + vb_bsz]]
        mels = [r["user_mel"] for r in chunk]
        max_k = max(int(m.size(0)) for m in mels)
        pf, n_mels = int(mels[0].size(1)), int(mels[0].size(2))
        padded = torch.zeros((len(chunk), max_k, pf, n_mels), dtype=mels[0].dtype)
        alens = torch.zeros((len(chunk),), dtype=torch.long)
        for bi, m in enumerate(mels):
            k = int(m.size(0))
            padded[bi, :k] = m
            alens[bi] = k
        preds = model.generate_text(
            padded.to(device, non_blocking=True),
            alens.to(device, non_blocking=True),
            prompt_text=SPOKEN_QA_PROMPT,
            max_new_tokens=24,
        )
        for pred, r in zip(preds, chunk):
            m_ans = re.search(r"\b([A-D])\b", pred.upper())
            ans = m_ans.group(1) if m_ans else ""
            ref = str(r["reference"]).strip().upper()[:1]
            local_hits.append(1 if ans == ref else 0)
    all_hits = gather_list_across_ranks(local_hits, dist_info) if (dist_info and dist_info.distributed) else local_hits
    correct = sum(all_hits)
    return {"openbookqa_acc": round(100.0 * correct / max(1, len(all_hits)), 2), "n": len(all_hits)}


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-3 Route-B: Pure Encoder-Free Qwen2.5 +/- JEPA +/- VAP")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/pxieaf/home2/hf_cache/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
    )
    parser.add_argument("--data-root", type=str, default="/home/pxieaf/home2/jepa_duplex_data")
    parser.add_argument("--vocos-dir", type=str, default="/home/pxieaf/home2/jepa_duplex_data/vocos_24khz")
    parser.add_argument(
        "--audio-preset",
        choices=list(AUDIO_PRESETS),
        default="24k_80ms",
        help="24k_80ms (legacy 12.5Hz), 16k_40ms (scaled 25Hz native 16kHz), vocos24k_43ms (unified ASR<->TTS)",
    )
    parser.add_argument(
        "--musan-split-mode",
        choices=["disjoint", "shared_legacy"],
        default="disjoint",
        help="disjoint = strictly separate file-level MUSAN pools for train (85%) vs eval (15%)",
    )
    parser.add_argument(
        "--train-splits",
        type=str,
        default="train-clean-100",
        help="Comma-separated LibriSpeech splits (e.g. train-clean-100,train-clean-360,train-other-500)",
    )
    parser.add_argument(
        "--train-manifest",
        type=str,
        default="",
        help="Optional comma-separated JSONL manifests for labeled training (e.g. GigaSpeech-M/XL)",
    )
    parser.add_argument(
        "--extra-test-manifests",
        type=str,
        default="",
        help="Optional comma-separated name=path.jsonl pairs for extra out-of-domain evaluation (e.g. gigaspeech_test=/path/gs_test.jsonl)",
    )
    parser.add_argument("--train-subset-frac", type=float, default=1.0, help="Deterministic labeled subset fraction (e.g. 0.2 = 20h of train-clean-100)")
    parser.add_argument("--train-subset-seed", type=int, default=2026, help="Fixed seed for deterministic labeled/unlabeled split")
    parser.add_argument("--unlabeled-include-remainder", action="store_true", help="Include the unused (1-frac) remainder of train-splits as strictly unlabeled audio-only data (text stripped)")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--aux-mode", choices=["none", "jepa", "vap"], required=True)
    parser.add_argument(
        "--jepa-predictor-mode",
        choices=["mlp", "upper_llm", "mid_linear", "upper_mlp"],
        default="mlp",
        help="Tap x readout: mlp = mid/MLP, upper_llm = top/linear, mid_linear = mid/linear, upper_mlp = top/MLP",
    )
    parser.add_argument(
        "--jepa-loss-type",
        choices=["mse", "cosine"],
        default="mse",
        help="mse = mean squared error over d; cosine = scale-invariant (1 - cos_sim)",
    )
    parser.add_argument(
        "--jepa-noisy-only",
        action="store_true",
        help="Apply Clean-Target JEPA strictly on noisy batch items (0 interference on clean speech)",
    )
    parser.add_argument(
        "--jepa-masked-only",
        action="store_true",
        help="For Delta=0 Masked Denoising JEPA, compute loss strictly on masked audio ticks",
    )
    parser.add_argument(
        "--jepa-ema-align-prefix",
        action="store_true",
        help="Prepend prompt prefix embeddings to EMA teacher so attention sink & RoPE positions match online stream",
    )
    parser.add_argument("--jepa-horizons", type=str, default="1,2,3,4", help="Comma-separated JEPA horizons (ticks; 0 = same-step denoising)")
    parser.add_argument("--jepa-ema-decay", type=float, default=0.996)
    parser.add_argument("--lora-end-layer", type=int, default=-1, help="-1 = all layers (Mel-LLM)")
    parser.add_argument("--jepa-layer", type=int, default=-1, help="EMA shallow depth (-1 = round(2/3 * num_layers))")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lambda-aux", type=float, default=0.5)
    parser.add_argument("--aux-warmup-steps", type=int, default=200)
    parser.add_argument("--aux-cosine-decay", action="store_true", help="Cosine-anneal aux loss weight in second half (legacy floor 5%)")
    parser.add_argument(
        "--aux-decay-start-frac",
        type=float,
        default=0.0,
        help="Global progress fraction where P0 aux cosine decay to 0.0 begins (requires --aux-exit-frac > 0)",
    )
    parser.add_argument(
        "--aux-exit-frac",
        type=float,
        default=0.0,
        help="Global progress fraction where P0 aux weight reaches EXACT 0.0 and disables JEPA completely (0 = off)",
    )
    parser.add_argument("--audio-mask-ratio", type=float, default=0.0, help="Deterministic temporal tick mask ratio (e.g. 0.20 for P1)")
    parser.add_argument("--audio-mask-max-span", type=int, default=3, help="Max contiguous masked ticks per span (1..max_span)")
    parser.add_argument("--unlabeled-splits", type=str, default="", help="Comma-separated LibriSpeech splits used STRICTLY as unlabeled audio-only JEPA data (transcripts stripped)")
    parser.add_argument("--unlabeled-manifest", type=str, default="", help="Comma-separated JSONL manifests (e.g. Libri-Light 5k/50k h, GigaSpeech XL) used STRICTLY as unlabeled audio-only JEPA data (transcripts stripped)")
    parser.add_argument("--lambda-unlab", type=float, default=0.0, help="Weight of unlabeled audio-only JEPA loss during joint semi-supervised training")
    parser.add_argument("--unlab-steps-per-opt", type=int, default=1, help="Number of unlabeled micro-batches per labeled micro-batch in joint training")
    parser.add_argument("--unlab-p-noise", type=float, default=0.5, help="MUSAN noise probability on unlabeled JEPA audio")
    parser.add_argument("--unlab-mask-ratio", type=float, default=0.0, help="Temporal tick mask ratio applied ONLY to unlabeled JEPA audio")
    parser.add_argument("--unlab-mask-max-span", type=int, default=3, help="Max contiguous masked ticks on unlabeled JEPA audio")
    parser.add_argument("--unlab-var-reg", type=float, default=0.05, help="VICReg temporal std hinge weight on unlabeled JEPA to prevent collapse")
    parser.add_argument("--unlab-pretrain-epochs", type=float, default=0.0, help="Run pure audio-only unlabeled JEPA pretraining epochs BEFORE labeled ASR")
    parser.add_argument("--unlab-pretrain-lr-proj", type=float, default=1e-3, help="Audio projector LR during pure unlabeled JEPA pretraining")
    parser.add_argument("--unlab-pretrain-lr-lora", type=float, default=3e-4, help="Shallow LoRA / predictor LR during pure unlabeled JEPA pretraining")
    parser.add_argument("--unlab-pretrain-only-jepa", action="store_true", help="Disable JEPA during labeled ASR epochs after pure unlabeled pretraining (pure Mel-LLM FT)")
    parser.add_argument(
        "--jepa-start-epoch",
        type=int,
        default=1,
        help="Delay JEPA/VAP activation until this 1-indexed epoch (hard-syncs EMA onto clean-aligned weights right before activation)",
    )
    parser.add_argument("--noise-start-epoch", type=int, default=3, help="Clean-only epochs before enabling MUSAN")
    parser.add_argument("--p-noise", type=float, default=0.5)
    parser.add_argument("--snr-min", type=float, default=0.0)
    parser.add_argument("--snr-max", type=float, default=20.0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--dev-max-samples", type=int, default=400)
    parser.add_argument("--dev-other-max-samples", type=int, default=0, help="If >0, also evaluate dev-other and select best ckpt by avg(dev-clean, dev-other)")
    parser.add_argument("--lr-proj", type=float, default=1e-3)
    parser.add_argument("--lr-lora", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-checkpointing", action="store_true", help="Enable activation checkpointing for 3B/4B/7B/8B models")
    parser.add_argument("--grad-diag-every", type=int, default=250, help="Log exact in-training (R, C, clip) every N opt steps (0=off)")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--ckpt", type=str, default=None, help="Inference checkpoint to load (for eval-only or weights-only warm-start)")
    parser.add_argument(
        "--resume-ckpt",
        type=str,
        default=None,
        help="Full training-state checkpoint (resume_state.pt) to resume weights, AdamW moments, LR schedule, epoch, step, and RNG",
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=0,
        help="Stop cleanly after finishing this 1-indexed epoch while keeping full --epochs LR schedule (0 = run all epochs)",
    )
    parser.add_argument("--skip-final-test", action="store_true", help="Skip 5-benchmark final test (useful when building a shared warm-start ckpt)")
    args = parser.parse_args()
    dist_info = init_distributed()
    try:
        _run_main(args, dist_info)
    finally:
        cleanup_distributed()


def _run_main(args: argparse.Namespace, dist_info: DistInfo) -> None:
    set_seed(args.seed)
    if dist_info.is_main:
        os.makedirs(args.out_dir, exist_ok=True)
        if not args.eval_only:
            with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as cf:
                json.dump({**vars(args), "world_size": dist_info.world_size}, cf, indent=2)
    dist_barrier(dist_info)
    device = dist_info.device

    audio_cfg = AudioConfig.from_preset(args.audio_preset)
    vocos_dir_opt = args.vocos_dir if audio_cfg.use_vocos_extractor else None
    libri_root = os.path.join(args.data_root, "librispeech")
    musan_root = os.path.join(args.data_root, "musan")
    vb_root = os.path.join(args.data_root, "voicebench")

    splits = [s.strip() for s in args.train_splits.split(",") if s.strip()]
    train_manifests = [m.strip() for m in args.train_manifest.split(",") if m.strip()]
    all_train_items: List[UtteranceItem] = []
    if splits:
        all_train_items.extend(load_librispeech_splits(libri_root, splits))
    if train_manifests:
        all_train_items.extend(load_jsonl_manifests(train_manifests, strip_text=False))
    if not all_train_items:
        raise RuntimeError("No labeled training items found: set --train-splits and/or --train-manifest")

    remainder_items: List[UtteranceItem] = []
    if 0.0 < args.train_subset_frac < 1.0:
        idx_order = list(range(len(all_train_items)))
        random.Random(args.train_subset_seed).shuffle(idx_order)
        n_keep = max(1, int(round(len(all_train_items) * args.train_subset_frac)))
        train_items = [all_train_items[i] for i in idx_order[:n_keep]]
        remainder_items = [all_train_items[i] for i in idx_order[n_keep:]]
    else:
        train_items = all_train_items

    unlab_splits = [s.strip() for s in args.unlabeled_splits.split(",") if s.strip()]
    unlab_manifests = [m.strip() for m in args.unlabeled_manifest.split(",") if m.strip()]
    unlab_items: List[UtteranceItem] = []
    if unlab_splits:
        raw_unlab = load_librispeech_splits(libri_root, unlab_splits)
        unlab_items.extend(
            UtteranceItem(
                audio_path=it.audio_path,
                text="",
                utt_id=it.utt_id,
                byte_size=it.byte_size,
                start_sec=it.start_sec,
                dur_sec=it.dur_sec,
            )
            for it in raw_unlab
        )
    if unlab_manifests:
        unlab_items.extend(load_jsonl_manifests(unlab_manifests, strip_text=True))
    if args.unlabeled_include_remainder and remainder_items:
        unlab_items.extend(
            UtteranceItem(
                audio_path=it.audio_path,
                text="",
                utt_id=it.utt_id,
                byte_size=it.byte_size,
                start_sec=it.start_sec,
                dur_sec=it.dur_sec,
            )
            for it in remainder_items
        )
    if unlab_items:
        assert all(it.text == "" for it in unlab_items), "Unlabeled items MUST have strictly empty text=''!"
        lab_ids = {it.utt_id for it in train_items}
        unlab_ids = {it.utt_id for it in unlab_items}
        assert lab_ids.isdisjoint(unlab_ids), f"Overlap between labeled and unlabeled sets: {len(lab_ids & unlab_ids)}"

    lt_fallback = os.path.join(args.data_root, "libritts_r")
    try:
        dev_clean_items = load_librispeech_manifest(libri_root, "dev-clean")
    except FileNotFoundError:
        dev_clean_items = load_jsonl_manifest(os.path.join(lt_fallback, "manifest_dev-clean.jsonl"))
    dev_other_items = []
    if args.dev_other_max_samples > 0:
        try:
            dev_other_items = load_librispeech_manifest(libri_root, "dev-other")
        except Exception as exc:
            if dist_info.is_main:
                print(f"[WARN] dev-other unavailable ({exc}); falling back to dev-clean only.", flush=True)
    try:
        test_clean_items = load_librispeech_manifest(libri_root, "test-clean")
    except FileNotFoundError:
        test_clean_items = load_jsonl_manifest(os.path.join(lt_fallback, "manifest_test-clean.jsonl"))
    try:
        test_other_items = load_librispeech_manifest(libri_root, "test-other")
    except FileNotFoundError:
        test_other_items = test_clean_items

    mvn_fname = "mvn_librispeech_100.npz" if args.audio_preset == "24k_80ms" else f"mvn_librispeech_{args.audio_preset}.npz"
    mvn_path = os.path.join(args.data_root, mvn_fname)
    min_std_val = 0.25 if audio_cfg.use_vocos_extractor else 0.5
    if dist_info.is_main:
        mvn = fit_or_load_librispeech_mvn(
            mvn_path, train_items, cfg=audio_cfg, min_std=min_std_val, vocos_dir=vocos_dir_opt
        )
    dist_barrier(dist_info)
    if not dist_info.is_main:
        mvn = fit_or_load_librispeech_mvn(
            mvn_path, train_items, cfg=audio_cfg, min_std=min_std_val, vocos_dir=vocos_dir_opt
        )

    if args.musan_split_mode == "disjoint":
        train_noise_pool = MusanNoisePool(musan_root, target_sr=audio_cfg.sample_rate, split="train")
        eval_noise_pool = MusanNoisePool(musan_root, target_sr=audio_cfg.sample_rate, split="eval")
        if len(train_noise_pool) > 1 and len(eval_noise_pool) > 1:
            assert set(train_noise_pool.files).isdisjoint(set(eval_noise_pool.files)), "MUSAN train/eval overlap!"
    else:
        train_noise_pool = MusanNoisePool(musan_root, target_sr=audio_cfg.sample_rate, split="all")
        eval_noise_pool = train_noise_pool

    if dist_info.is_main:
        print(
            f"[P0-3-V2:{args.aux_mode}] world_size={dist_info.world_size} preset={args.audio_preset}({audio_cfg.tick_hz:.2f}Hz,{audio_cfg.n_mels}bin) "
            f"splits={splits} manifests={len(train_manifests)} train={len(train_items)} "
            f"unlab={len(unlab_items)} (splits={unlab_splits}, manifests={len(unlab_manifests)}) "
            f"dev={len(dev_clean_items)} test_clean={len(test_clean_items)} test_other={len(test_other_items)} | "
            f"musan(mode={args.musan_split_mode}, train={len(train_noise_pool)}, eval={len(eval_noise_pool)})",
            flush=True,
        )

    horizons_tuple = tuple(int(x.strip()) for x in args.jepa_horizons.split(",") if x.strip())
    cfg = QwenP0Config(
        model_path=args.model_path,
        audio=audio_cfg,
        lora_end_layer=args.lora_end_layer,
        jepa_layer=args.jepa_layer,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        aux_mode=args.aux_mode,
        jepa_predictor_mode=args.jepa_predictor_mode,
        jepa_loss_type=args.jepa_loss_type,
        jepa_noisy_only=args.jepa_noisy_only,
        jepa_masked_only=args.jepa_masked_only,
        jepa_ema_align_prefix=args.jepa_ema_align_prefix,
        jepa_horizons=horizons_tuple,
        jepa_ema_decay=args.jepa_ema_decay,
        lambda_aux=args.lambda_aux,
        aux_warmup_steps=args.aux_warmup_steps,
        grad_checkpointing=args.grad_checkpointing,
    )
    model = QwenEncoderFreeModel(cfg).to(device)
    resume_payload: Optional[Dict[str, object]] = None
    resume_has_ema = False
    if args.resume_ckpt is not None:
        resume_payload = torch.load(args.resume_ckpt, map_location="cpu")
        resume_has_ema = model.load_resume_weights(resume_payload["weights"])
        if args.aux_mode == "jepa" and not resume_has_ema:
            # Immediately align clean EMA teacher to the resumed clean-aligned shallow weights!
            model.update_jepa_ema(decay=0.0)
    elif args.ckpt is not None:
        model.load_inference_state_dict(torch.load(args.ckpt, map_location=device))
        if args.aux_mode == "jepa":
            # Immediately align clean EMA teacher to the warm-started shallow weights!
            model.update_jepa_ema(decay=0.0)
    broadcast_trainable_and_ema(model, dist_info)
    # Re-seed AFTER building auxiliary modules so LoRA dropout & noise sampling are deterministic!
    set_seed(args.seed + 1000 + dist_info.rank)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    if dist_info.is_main:
        print(
            f"[P0-3-V2:{args.aux_mode}:{args.jepa_predictor_mode}] device={device} world={dist_info.world_size} | "
            f"trainable={n_train/1e6:.2f}M / total={n_total/1e6:.2f}M | LoRA=L0..L{model.lora_end_layer-1}(r={args.lora_rank}) | "
            f"EMA=L0..L{model.jepa_layer-1} | horizons={horizons_tuple} | grad_ckpt={args.grad_checkpointing} | "
            f"min_audio_scale={model.min_audio_scale:.4f}",
            flush=True,
        )

    dev_clean_ds = P0ASRDataset(dev_clean_items, mvn=mvn, cfg=audio_cfg, p_noise=0.0, vocos_dir=vocos_dir_opt)
    dev_other_ds = (
        P0ASRDataset(dev_other_items, mvn=mvn, cfg=audio_cfg, p_noise=0.0, vocos_dir=vocos_dir_opt)
        if dev_other_items
        else None
    )
    test_clean_ds = P0ASRDataset(test_clean_items, mvn=mvn, cfg=audio_cfg, p_noise=0.0, vocos_dir=vocos_dir_opt)
    test_other_ds = P0ASRDataset(test_other_items, mvn=mvn, cfg=audio_cfg, p_noise=0.0, vocos_dir=vocos_dir_opt)
    test_noisy5_ds = P0ASRDataset(
        test_clean_items, mvn=mvn, cfg=audio_cfg, noise_pool=eval_noise_pool, fixed_eval_snr_db=5.0, vocos_dir=vocos_dir_opt
    )
    test_noisy0_ds = P0ASRDataset(
        test_clean_items, mvn=mvn, cfg=audio_cfg, noise_pool=eval_noise_pool, fixed_eval_snr_db=0.0, vocos_dir=vocos_dir_opt
    )

    metrics_file = Path(args.out_dir) / "metrics.jsonl"

    if not args.eval_only:
        # Optional Stage-0 / Bridge: Pure Audio-Only Unlabeled JEPA Pretraining (ZERO text transcripts!)
        unlab_ds: Optional[P0ASRDataset] = None
        unlab_sampler: Optional[LengthBucketBatchSampler] = None
        if unlab_items:
            unlab_ds = P0ASRDataset(
                unlab_items,
                mvn=mvn,
                cfg=audio_cfg,
                noise_pool=train_noise_pool,
                p_noise=args.unlab_p_noise,
                snr_range=(args.snr_min, args.snr_max),
                train_seed=args.seed + 5000,
                audio_mask_ratio=args.unlab_mask_ratio,
                audio_mask_max_span=args.unlab_mask_max_span,
                vocos_dir=vocos_dir_opt,
            )
            unlab_sampler = LengthBucketBatchSampler(
                lengths=[it.sort_length for it in unlab_items],
                batch_size=args.batch_size,
                drop_last=True,
                seed=args.seed + 5000,
                rank=dist_info.rank,
                world_size=dist_info.world_size,
            )

        did_unlab_pretrain = False
        if args.unlab_pretrain_epochs > 0.0 and unlab_ds is not None and unlab_sampler is not None:
            assert args.aux_mode == "jepa", "--unlab-pretrain-epochs requires --aux-mode jepa"
            model.update_jepa_ema(decay=0.0)
            inner_layers_pt = model._inner_transformer().layers
            frozen_upper_params: List[torch.nn.Parameter] = []
            if not model._jepa_uses_top:
                for i in range(model.jepa_layer, model.num_layers):
                    for p in inner_layers_pt[i].parameters():
                        if p.requires_grad:
                            p.requires_grad = False
                            frozen_upper_params.append(p)

            pt_steps_per_ep = max(1, len(unlab_sampler) // args.grad_accum)
            pt_total_steps = max(1, int(round(args.unlab_pretrain_epochs * pt_steps_per_ep)))
            pt_warmup = max(50, min(300, int(0.08 * pt_total_steps)))
            pt_opt = torch.optim.AdamW(
                model.trainable_param_groups(lr_proj=args.unlab_pretrain_lr_proj, lr_lora=args.unlab_pretrain_lr_lora),
                betas=(0.9, 0.95),
            )

            def pt_lr_lambda(step_idx: int) -> float:
                if step_idx < pt_warmup:
                    return float(step_idx + 1) / float(pt_warmup)
                prog = (step_idx - pt_warmup) / max(1, pt_total_steps - pt_warmup)
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            pt_sched = torch.optim.lr_scheduler.LambdaLR(pt_opt, pt_lr_lambda)
            pt_trainable = [p for p in model.parameters() if p.requires_grad]
            if dist_info.is_main:
                print(
                    f"[UNLAB-PRETRAIN] Starting {args.unlab_pretrain_epochs} ep ({pt_total_steps} opt steps, world={dist_info.world_size}) "
                    f"on splits={unlab_splits} manifests={len(unlab_manifests)} | p_noise={args.unlab_p_noise} "
                    f"mask={args.unlab_mask_ratio} var_reg={args.unlab_var_reg} | frozen_upper={len(frozen_upper_params)} tensors",
                    flush=True,
                )
            pt_step = 0
            pt_ep = 0
            t_pt = time.perf_counter()
            model.train()
            pt_opt.zero_grad(set_to_none=True)
            acc_j = acc_v = acc_c = acc_os = acc_ts = 0.0
            mc = 0
            while pt_step < pt_total_steps:
                pt_ep += 1
                unlab_ds.set_epoch(pt_ep)
                unlab_sampler.set_epoch(pt_ep)
                pt_loader = DataLoader(
                    unlab_ds,
                    batch_sampler=unlab_sampler,
                    num_workers=args.num_workers,
                    collate_fn=collate_p0_asr,
                    pin_memory=True,
                )
                for ubatch in pt_loader:
                    uout = model.forward_unlabeled_jepa(
                        user_mel=ubatch["user_mel"].to(device, non_blocking=True),
                        clean_mel=ubatch["clean_mel"].to(device, non_blocking=True),
                        audio_valid_mask=ubatch["audio_valid_mask"].to(device, non_blocking=True),
                        audio_masked_mask=ubatch["audio_masked_mask"].to(device, non_blocking=True),
                        is_noisy=ubatch["is_noisy"].to(device, non_blocking=True),
                        var_reg_weight=args.unlab_var_reg,
                    )
                    (uout["loss_total"] / float(args.grad_accum)).backward()
                    acc_j += float(uout["loss_jepa"].item())
                    acc_v += float(uout["loss_var"].item())
                    acc_c += float(uout["jepa_cos_sim"].item())
                    acc_os += float(uout["online_std"].item())
                    acc_ts += float(uout["jepa_target_std"].item())
                    mc += 1
                    if mc == args.grad_accum:
                        allreduce_trainable_grads(pt_trainable, dist_info)
                        torch.nn.utils.clip_grad_norm_(pt_trainable, max_norm=1.0)
                        pt_opt.step()
                        pt_sched.step()
                        pt_opt.zero_grad(set_to_none=True)
                        model.update_jepa_ema()
                        pt_step += 1
                        if dist_info.is_main and (pt_step == 1 or pt_step % 50 == 0 or pt_step == pt_total_steps):
                            vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                            prec = {
                                "type": "unlab_pretrain",
                                "epoch": pt_ep,
                                "step": pt_step,
                                "total_steps": pt_total_steps,
                                "loss_jepa": round(acc_j / mc, 4),
                                "loss_var": round(acc_v / mc, 4),
                                "jepa_cos": round(acc_c / mc, 4),
                                "online_std": round(acc_os / mc, 4),
                                "target_std": round(acc_ts / mc, 4),
                                "lr_proj": round(pt_sched.get_last_lr()[0], 6),
                                "peak_vram_gb": round(vram_gb, 2),
                                "elapsed_s": round(time.perf_counter() - t_pt, 1),
                            }
                            print(json.dumps(prec), flush=True)
                            with metrics_file.open("a", encoding="utf-8") as mf:
                                mf.write(json.dumps(prec) + "\n")
                        acc_j = acc_v = acc_c = acc_os = acc_ts = 0.0
                        mc = 0
                        if pt_step >= pt_total_steps:
                            break
            for p in frozen_upper_params:
                p.requires_grad = True
            if dist_info.is_main:
                torch.save(model.export_inference_state_dict(), os.path.join(args.out_dir, "after_unlab_pretrain.pt"))
                print(f"[UNLAB-PRETRAIN] Completed {pt_step} steps in {time.perf_counter()-t_pt:.1f}s -> entering labeled ASR!", flush=True)
            dist_barrier(dist_info)
            did_unlab_pretrain = True

        train_ds = P0ASRDataset(
            train_items,
            mvn=mvn,
            cfg=audio_cfg,
            noise_pool=train_noise_pool,
            p_noise=0.0,
            snr_range=(args.snr_min, args.snr_max),
            train_seed=args.seed,
            audio_mask_ratio=args.audio_mask_ratio,
            audio_mask_max_span=args.audio_mask_max_span,
            vocos_dir=vocos_dir_opt,
        )
        sampler = LengthBucketBatchSampler(
            lengths=[it.sort_length for it in train_items],
            batch_size=args.batch_size,
            drop_last=True,
            seed=args.seed,
            rank=dist_info.rank,
            world_size=dist_info.world_size,
        )
        steps_per_epoch = max(1, len(sampler) // args.grad_accum)
        total_opt_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
        warmup_steps = max(50, int(0.05 * total_opt_steps))

        param_groups = model.trainable_param_groups(lr_proj=args.lr_proj, lr_lora=args.lr_lora)
        base_lrs = [float(g["lr"]) for g in param_groups]
        if resume_payload is not None and "optimizer" in resume_payload and not did_unlab_pretrain:
            saved_opt = resume_payload["optimizer"]
            n_saved = len(saved_opt["param_groups"])
            if n_saved == len(param_groups):
                opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
                opt.load_state_dict(saved_opt)
            elif n_saved == 2 and len(param_groups) == 3:
                # Lossless Stage-1 (none: [proj, lora]) -> Stage-2 (jepa/vap: [proj, lora, aux]) branching!
                opt = torch.optim.AdamW(param_groups[:2], betas=(0.9, 0.95))
                opt.load_state_dict(saved_opt)
                opt.add_param_group(param_groups[2])
            else:
                raise RuntimeError(
                    f"Cannot resume optimizer with {n_saved} saved param groups into {len(param_groups)} model groups"
                )
            # Reset group LRs to base_lrs before creating LambdaLR so sched.base_lrs matches config exactly
            for grp, blr in zip(opt.param_groups, base_lrs):
                grp["lr"] = blr
        else:
            opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

        def lr_lambda(step_idx: int) -> float:
            if step_idx < warmup_steps:
                return float(step_idx + 1) / float(warmup_steps)
            progress = (step_idx - warmup_steps) / max(1, total_opt_steps - warmup_steps)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        best_dev_wer = float("inf")
        opt_step = 0
        jepa_active_steps = 0
        start_epoch = 1
        jepa_ema_snapped = args.jepa_start_epoch <= 1
        if resume_payload is not None:
            start_epoch = int(resume_payload["epoch"]) + 1
            opt_step = int(resume_payload["opt_step"])
            resumed_from_aux = str(resume_payload.get("aux_mode", "none"))
            jepa_active_steps = 0 if resumed_from_aux == "none" else int(resume_payload.get("jepa_active_steps", 0))
            best_dev_wer = float(resume_payload.get("best_dev_wer", float("inf")))
            if args.aux_mode == "jepa":
                jepa_ema_snapped = resume_has_ema or (start_epoch >= args.jepa_start_epoch)
            # Position LR scheduler at exact resumed opt_step along the full --epochs cosine curve
            sched.last_epoch = opt_step
            resumed_lrs = [blr * lr_lambda(opt_step) for blr in base_lrs]
            for grp, rlr in zip(opt.param_groups, resumed_lrs):
                grp["lr"] = rlr
            sched._last_lr = resumed_lrs
            if dist_info.is_main and not os.path.exists(os.path.join(args.out_dir, "best_inference.pt")):
                torch.save(model.export_inference_state_dict(), os.path.join(args.out_dir, "best_inference.pt"))
            if dev_other_ds is not None and not os.path.exists(os.path.join(args.out_dir, "best_inference.pt")):
                best_dev_wer = float("inf")
            # Restore exact Stage-1 end-of-epoch CPU & CUDA RNG states on single-GPU; offset per-rank in DDP
            if not dist_info.distributed:
                if "rng_cpu" in resume_payload and resume_payload["rng_cpu"] is not None:
                    torch.set_rng_state(resume_payload["rng_cpu"])
                if (
                    torch.cuda.is_available()
                    and "rng_cuda" in resume_payload
                    and resume_payload["rng_cuda"] is not None
                ):
                    torch.cuda.set_rng_state(resume_payload["rng_cuda"])
            if dist_info.is_main:
                print(
                    f"[P0-3-V2:{args.aux_mode}:{args.jepa_predictor_mode}] RESUMED from {args.resume_ckpt} | "
                    f"start_epoch={start_epoch} opt_step={opt_step}/{total_opt_steps} "
                    f"jepa_active_steps={jepa_active_steps} lr_proj={resumed_lrs[0]:.6f} lr_lora={resumed_lrs[1]:.6f} "
                    f"best_dev_wer={best_dev_wer:.2f} has_ema={resume_has_ema}",
                    flush=True,
                )
        all_trainable_params = [p for p in model.parameters() if p.requires_grad]
        resume_start_step = opt_step
        end_epoch = min(args.epochs, args.stop_after_epoch) if args.stop_after_epoch > 0 else args.epochs
        t_start = time.perf_counter()

        # Pre-group trainable parameters for exact in-training (R, C) gradient telemetry
        inner_layers = model._inner_transformer().layers
        diag_groups: Dict[str, List[torch.nn.Parameter]] = {
            "proj_ln": [p for p in list(model.audio_proj.parameters()) + list(model.audio_norm.parameters()) if p.requires_grad],
            "audio_scale": [model.audio_scale] if model.audio_scale.requires_grad else [],
            "shallow_lora": [
                p for i in range(model.jepa_layer) for p in inner_layers[i].parameters() if p.requires_grad
            ],
            "upper_lora": [
                p for i in range(model.jepa_layer, model.num_layers) for p in inner_layers[i].parameters() if p.requires_grad
            ],
        }
        diag_flat_params: List[torch.nn.Parameter] = []
        diag_slices: Dict[str, tuple] = {}
        for gname, plist in diag_groups.items():
            st_i = len(diag_flat_params)
            diag_flat_params.extend(plist)
            diag_slices[gname] = (st_i, len(diag_flat_params))

        pred_cache: Dict[str, torch.Tensor] = {}
        pred_hook_handle = None
        if dist_info.is_main and args.aux_mode == "jepa" and model.jepa_predictor is not None and args.grad_diag_every > 0:
            def _cap_pred(_m: torch.nn.Module, _inp: tuple, out_p: torch.Tensor) -> None:
                pred_cache["pred"] = out_p
            pred_hook_handle = model.jepa_predictor.register_forward_hook(_cap_pred)

        # Cyclic unlabeled iterator for Joint Semi-Supervised training (100h labeled ASR + 360h unlabeled JEPA)
        unlab_cycle_epoch = 0
        unlab_iter = None

        def _next_unlab_batch() -> Dict[str, object]:
            nonlocal unlab_cycle_epoch, unlab_iter
            assert unlab_ds is not None and unlab_sampler is not None
            while True:
                if unlab_iter is None:
                    unlab_cycle_epoch += 1
                    unlab_ds.set_epoch(unlab_cycle_epoch)
                    unlab_sampler.set_epoch(unlab_cycle_epoch)
                    unlab_iter = iter(
                        DataLoader(
                            unlab_ds,
                            batch_sampler=unlab_sampler,
                            num_workers=max(2, args.num_workers // 2),
                            collate_fn=collate_p0_asr,
                            pin_memory=True,
                        )
                    )
                try:
                    return next(unlab_iter)
                except StopIteration:
                    unlab_iter = None

        for epoch in range(start_epoch, end_epoch + 1):
            # Clean-first curriculum: pure clean speech until noise_start_epoch, then MUSAN mixing
            cur_p_noise = 0.0 if epoch < args.noise_start_epoch else args.p_noise
            train_ds.p_noise = cur_p_noise
            train_ds.set_epoch(epoch)
            sampler.set_epoch(epoch)

            if args.aux_mode == "jepa" and epoch >= args.jepa_start_epoch and not jepa_ema_snapped:
                # Snap EMA teacher cleanly onto the phonetically-aligned Epoch-(start-1) shallow layers
                model.update_jepa_ema(decay=0.0)
                jepa_ema_snapped = True
                if dist_info.is_main:
                    print(
                        f"[P0-3-V2:{args.aux_mode}:{args.jepa_predictor_mode}] Epoch {epoch} step {opt_step}: "
                        f"Hard-synced clean EMA teacher onto aligned L0..L{model.jepa_layer-1} and activated JEPA!",
                        flush=True,
                    )

            train_loader = DataLoader(
                train_ds,
                batch_sampler=sampler,
                num_workers=args.num_workers,
                collate_fn=collate_p0_asr,
                pin_memory=True,
            )

            model.train()
            opt.zero_grad(set_to_none=True)
            accum_text = 0.0
            accum_aux = 0.0
            accum_cos = 0.0
            accum_std = 0.0
            accum_unlab = 0.0
            accum_ucos = 0.0
            accum_ustd = 0.0
            unlab_micro = 0
            micro_count = 0
            acc_gj_vecs: Optional[Dict[str, torch.Tensor]] = None

            for batch in train_loader:
                aux_active = (
                    args.aux_mode != "none"
                    and epoch >= args.jepa_start_epoch
                    and not (did_unlab_pretrain and args.unlab_pretrain_only_jepa)
                )
                if aux_active:
                    global_prog = float(opt_step) / float(max(1, total_opt_steps))
                    if args.aux_exit_frac > 0.0 and global_prog >= args.aux_exit_frac:
                        aux_scale = 0.0
                    else:
                        aux_scale = min(1.0, float(jepa_active_steps + 1) / float(max(1, args.aux_warmup_steps)))
                        if args.aux_exit_frac > 0.0 and global_prog > args.aux_decay_start_frac:
                            decay_t = (global_prog - args.aux_decay_start_frac) / max(
                                1e-6, args.aux_exit_frac - args.aux_decay_start_frac
                            )
                            aux_scale *= 0.5 * (1.0 + math.cos(math.pi * min(1.0, decay_t)))
                        elif args.aux_cosine_decay and opt_step > total_opt_steps // 2:
                            prog = float(opt_step - total_opt_steps // 2) / float(max(1, total_opt_steps - total_opt_steps // 2))
                            aux_scale *= 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                else:
                    aux_scale = 0.0

                lab_aux_scale = aux_scale if args.lambda_aux > 0.0 else 0.0
                run_unlab_step = (
                    unlab_ds is not None
                    and args.aux_mode == "jepa"
                    and args.lambda_unlab > 0.0
                    and aux_active
                    and aux_scale > 0.0
                )

                next_step = opt_step + 1
                next_jepa_step = jepa_active_steps + 1
                do_grad_diag = (
                    pred_hook_handle is not None
                    and aux_active
                    and lab_aux_scale > 0.0
                    and not run_unlab_step
                    and (
                        next_step in (10, 50)
                        or next_jepa_step in (10, 50, 200, 600)
                        or next_step % args.grad_diag_every == 0
                    )
                )
                if do_grad_diag and micro_count == 0:
                    acc_gj_vecs = {
                        gname: torch.zeros(sum(p.numel() for p in plist), device=device, dtype=torch.float32)
                        for gname, plist in diag_groups.items()
                    }
                pred_cache.clear()
                out = model.forward_train(
                    user_mel=batch["user_mel"].to(device, non_blocking=True),
                    clean_mel=batch["clean_mel"].to(device, non_blocking=True),
                    audio_lens=batch["audio_lens"].to(device, non_blocking=True),
                    audio_valid_mask=batch["audio_valid_mask"].to(device, non_blocking=True),
                    texts=batch["texts"],
                    vad_ticks=batch["vad_ticks"].to(device, non_blocking=True),
                    aux_weight_scale=lab_aux_scale,
                    audio_masked_mask=batch["audio_masked_mask"].to(device, non_blocking=True),
                    is_noisy=batch["is_noisy"].to(device, non_blocking=True),
                )
                if do_grad_diag and acc_gj_vecs is not None and "pred" in pred_cache:
                    pred_t = pred_cache["pred"]
                    if pred_t.requires_grad:
                        g_pred = torch.autograd.grad(
                            out["loss_total"] / float(args.grad_accum),
                            pred_t,
                            retain_graph=True,
                            allow_unused=True,
                        )[0]
                        if g_pred is not None:
                            gj_all = torch.autograd.grad(
                                pred_t,
                                diag_flat_params,
                                grad_outputs=g_pred,
                                retain_graph=True,
                                allow_unused=True,
                            )
                            for gname, (st_i, ed_i) in diag_slices.items():
                                plist = diag_groups[gname]
                                if not plist:
                                    continue
                                vec = torch.cat(
                                    [
                                        g.detach().float().reshape(-1)
                                        if g is not None
                                        else torch.zeros(p.numel(), device=device, dtype=torch.float32)
                                        for p, g in zip(plist, gj_all[st_i:ed_i])
                                    ]
                                )
                                acc_gj_vecs[gname].add_(vec)
                pred_cache.clear()
                (out["loss_total"] / float(args.grad_accum)).backward()

                if run_unlab_step:
                    n_u = max(1, int(args.unlab_steps_per_opt))
                    u_scale = (args.lambda_unlab * aux_scale) / float(args.grad_accum * n_u)
                    for _ in range(n_u):
                        ubatch = _next_unlab_batch()
                        uout = model.forward_unlabeled_jepa(
                            user_mel=ubatch["user_mel"].to(device, non_blocking=True),
                            clean_mel=ubatch["clean_mel"].to(device, non_blocking=True),
                            audio_valid_mask=ubatch["audio_valid_mask"].to(device, non_blocking=True),
                            audio_masked_mask=ubatch["audio_masked_mask"].to(device, non_blocking=True),
                            is_noisy=ubatch["is_noisy"].to(device, non_blocking=True),
                            var_reg_weight=args.unlab_var_reg,
                        )
                        (u_scale * uout["loss_total"]).backward()
                        accum_unlab += float(uout["loss_jepa"].item())
                        accum_ucos += float(uout["jepa_cos_sim"].item())
                        accum_ustd += float(uout["online_std"].item())
                        unlab_micro += 1

                accum_text += float(out["loss_text"].item())
                accum_aux += float(out["loss_aux"].item())
                accum_cos += float(out["jepa_cos_sim"].item())
                accum_std += float(out["jepa_target_std"].item())
                micro_count += 1

                if micro_count == args.grad_accum:
                    grad_diag_rec: Optional[Dict[str, object]] = None
                    if acc_gj_vecs is not None and dist_info.is_main:
                        gd: Dict[str, object] = {}
                        for gname, plist in diag_groups.items():
                            if not plist:
                                continue
                            vtot = torch.cat(
                                [
                                    p.grad.detach().float().reshape(-1)
                                    if p.grad is not None
                                    else torch.zeros(p.numel(), device=device, dtype=torch.float32)
                                    for p in plist
                                ]
                            )
                            vj = acc_gj_vecs[gname]
                            vt = vtot - vj
                            nt, nj = float(vt.norm().item()), float(vj.norm().item())
                            c_val = float(torch.dot(vt, vj).item() / (nt * nj)) if (nt > 1e-12 and nj > 1e-12) else 0.0
                            gd[gname] = {
                                "R": round(nj / max(nt, 1e-12), 5),
                                "C": round(c_val, 5),
                                "norm_t": round(nt, 4),
                                "norm_j": round(nj, 4),
                            }
                        grad_diag_rec = gd
                        acc_gj_vecs = None

                    allreduce_trainable_grads(all_trainable_params, dist_info)
                    raw_gnorm = float(
                        torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0).item()
                    )
                    if grad_diag_rec is not None and dist_info.is_main:
                        diag_out = {
                            "type": "grad_diag",
                            "aux_mode": args.aux_mode,
                            "jepa_predictor_mode": args.jepa_predictor_mode,
                            "epoch": epoch,
                            "step": opt_step + 1,
                            "eff_lambda": round(args.lambda_aux * aux_scale, 5),
                            "raw_grad_norm": round(raw_gnorm, 4),
                            "clip_factor": round(min(1.0, 1.0 / max(raw_gnorm, 1e-12)), 4),
                            "groups": grad_diag_rec,
                        }
                        print(json.dumps(diag_out), flush=True)
                        with metrics_file.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(diag_out) + "\n")

                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    if aux_active and aux_scale > 0.0:
                        model.update_jepa_ema()
                        jepa_active_steps += 1
                    opt_step += 1

                    if dist_info.is_main and (
                        opt_step == 1
                        or opt_step == resume_start_step + 1
                        or opt_step % 50 == 0
                        or opt_step == total_opt_steps
                    ):
                        vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                        rec = {
                            "type": "train",
                            "aux_mode": args.aux_mode,
                            "jepa_predictor_mode": args.jepa_predictor_mode,
                            "epoch": epoch,
                            "p_noise": cur_p_noise,
                            "step": opt_step,
                            "total_steps": total_opt_steps,
                            "aux_scale": round(aux_scale, 4),
                            "loss_text": round(accum_text / micro_count, 4),
                            "loss_aux": round(accum_aux / micro_count, 4),
                            "jepa_cos": round(accum_cos / micro_count, 4),
                            "jepa_std": round(accum_std / micro_count, 4),
                            "loss_unlab": round(accum_unlab / max(1, unlab_micro), 4) if unlab_micro > 0 else 0.0,
                            "unlab_cos": round(accum_ucos / max(1, unlab_micro), 4) if unlab_micro > 0 else 0.0,
                            "unlab_std": round(accum_ustd / max(1, unlab_micro), 4) if unlab_micro > 0 else 0.0,
                            "lr_proj": round(sched.get_last_lr()[0], 6),
                            "peak_vram_gb": round(vram_gb, 2),
                            "elapsed_s": round(time.perf_counter() - t_start, 1),
                        }
                        print(json.dumps(rec), flush=True)
                        with metrics_file.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(rec) + "\n")

                    accum_text = accum_aux = accum_cos = accum_std = 0.0
                    accum_unlab = accum_ucos = accum_ustd = 0.0
                    unlab_micro = 0
                    micro_count = 0

                    if args.max_steps > 0 and opt_step >= args.max_steps:
                        break

            dev_res = evaluate_asr_split(
                model,
                dev_clean_ds,
                batch_size=args.eval_batch_size,
                device=device,
                max_samples=args.dev_max_samples if args.max_steps == 0 else min(32, args.dev_max_samples),
                num_workers=args.num_workers,
                dist_info=dist_info,
            )
            sel_wer = float(dev_res["wer"])
            extra_dev: Dict[str, object] = {}
            if dev_other_ds is not None:
                dev_o_res = evaluate_asr_split(
                    model,
                    dev_other_ds,
                    batch_size=args.eval_batch_size,
                    device=device,
                    max_samples=args.dev_other_max_samples if args.max_steps == 0 else min(32, args.dev_other_max_samples),
                    num_workers=args.num_workers,
                    dist_info=dist_info,
                )
                sel_wer = 0.5 * (float(dev_res["wer"]) + float(dev_o_res["wer"]))
                extra_dev = {"dev_other_wer": float(dev_o_res["wer"]), "dev_avg_wer": round(sel_wer, 2)}
            best_ckpt_p = os.path.join(args.out_dir, "best_inference.pt")
            is_new_best = (sel_wer < best_dev_wer) or (not os.path.exists(best_ckpt_p))
            if sel_wer < best_dev_wer:
                best_dev_wer = sel_wer

            if dist_info.is_main:
                layer_stats = model.layer_lora_norm_summary()
                dev_rec = {
                    "type": "dev_eval",
                    "aux_mode": args.aux_mode,
                    "jepa_predictor_mode": args.jepa_predictor_mode,
                    "epoch": epoch,
                    "step": opt_step,
                    **layer_stats,
                    **dev_res,
                    **extra_dev,
                }
                print(json.dumps(dev_rec), flush=True)
                with metrics_file.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(dev_rec) + "\n")

                if is_new_best:
                    torch.save(model.export_inference_state_dict(), os.path.join(args.out_dir, "best_inference.pt"))
                torch.save(model.export_inference_state_dict(), os.path.join(args.out_dir, "last_inference.pt"))

                # Save lossless full training-state checkpoint (weights + AdamW + LR step + RNG) for exact branching/resumption
                resume_out = {
                    "weights": model.export_resume_weights(),
                    "optimizer": opt.state_dict(),
                    "epoch": epoch,
                    "opt_step": opt_step,
                    "jepa_active_steps": jepa_active_steps,
                    "best_dev_wer": best_dev_wer,
                    "total_opt_steps": total_opt_steps,
                    "warmup_steps": warmup_steps,
                    "aux_mode": args.aux_mode,
                    "jepa_predictor_mode": args.jepa_predictor_mode,
                    "audio_preset": args.audio_preset,
                    "world_size": dist_info.world_size,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state().cpu() if torch.cuda.is_available() else None,
                }
                resume_tmp = os.path.join(args.out_dir, "resume_state.pt.tmp")
                resume_dst = os.path.join(args.out_dir, "resume_state.pt")
                torch.save(resume_out, resume_tmp)
                os.replace(resume_tmp, resume_dst)
            dist_barrier(dist_info)

            if args.max_steps > 0 and opt_step >= args.max_steps:
                break

        if pred_hook_handle is not None:
            pred_hook_handle.remove()

    stopped_early = (not args.eval_only) and args.stop_after_epoch > 0 and args.stop_after_epoch < args.epochs
    if (args.skip_final_test or stopped_early) and not args.eval_only:
        if dist_info.is_main:
            print(
                f"[P0-3-V2:{args.aux_mode}] Checkpoint ready at {os.path.join(args.out_dir, 'resume_state.pt')} "
                f"(stopped_early={stopped_early}); skipping final test.",
                flush=True,
            )
        return

    best_ckpt = os.path.join(args.out_dir, "best_inference.pt")
    if not args.eval_only and os.path.exists(best_ckpt):
        model.load_inference_state_dict(torch.load(best_ckpt, map_location=device))
    dist_barrier(dist_info)

    eval_cap = 64 if args.max_steps > 0 else None
    summary: Dict[str, object] = {
        "aux_mode": args.aux_mode,
        "jepa_predictor_mode": args.jepa_predictor_mode,
        "audio_preset": args.audio_preset,
        "musan_split_mode": args.musan_split_mode,
        "world_size": dist_info.world_size,
        "model_path": args.model_path,
        "splits": splits,
        "train_manifests": train_manifests,
        "unlab_splits": unlab_splits,
        "unlab_manifests": unlab_manifests,
    }
    summary["test_clean"] = evaluate_asr_split(
        model, test_clean_ds, batch_size=args.eval_batch_size, device=device, max_samples=eval_cap, num_workers=args.num_workers, dist_info=dist_info
    )
    summary["test_other"] = evaluate_asr_split(
        model, test_other_ds, batch_size=args.eval_batch_size, device=device, max_samples=eval_cap, num_workers=args.num_workers, dist_info=dist_info
    )
    summary["test_clean_snr5"] = evaluate_asr_split(
        model, test_noisy5_ds, batch_size=args.eval_batch_size, device=device, max_samples=eval_cap, num_workers=args.num_workers, dist_info=dist_info
    )
    summary["test_clean_snr0"] = evaluate_asr_split(
        model, test_noisy0_ds, batch_size=args.eval_batch_size, device=device, max_samples=eval_cap, num_workers=args.num_workers, dist_info=dist_info
    )
    if args.extra_test_manifests.strip():
        for spec in args.extra_test_manifests.split(","):
            spec = spec.strip()
            if "=" not in spec:
                continue
            ename, epath = spec.split("=", 1)
            eitems = load_jsonl_manifest(epath.strip(), strip_text=False)
            eds = P0ASRDataset(eitems, mvn=mvn, cfg=audio_cfg, p_noise=0.0, vocos_dir=vocos_dir_opt)
            summary[ename.strip()] = evaluate_asr_split(
                model, eds, batch_size=args.eval_batch_size, device=device, max_samples=eval_cap, num_workers=args.num_workers, dist_info=dist_info
            )
    vb_res = evaluate_voicebench_openbookqa(
        model,
        vb_root,
        mvn=mvn,
        audio_cfg=audio_cfg,
        device=device,
        max_samples=64 if args.max_steps > 0 else 455,
        batch_size=args.eval_batch_size,
        vocos_dir=vocos_dir_opt,
        dist_info=dist_info,
    )
    if vb_res is not None:
        summary["voicebench"] = vb_res

    if dist_info.is_main:
        summary_path = os.path.join(args.out_dir, "eval_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[P0-3-V2:{args.aux_mode}] FINAL SUMMARY -> {summary_path}\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
