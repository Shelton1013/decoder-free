#!/usr/bin/env python3
"""Standalone Ground-Truth Dataset `Whisper-large-v3` WER Floor Evaluator (Libriheavy / LibriTTS-R).

Directly evaluates real human audio segments from Libriheavy (either raw official Lhotse
`libriheavy_cuts_{test_clean,test_other,dev,small,medium,large}.jsonl.gz` + `--librilight-root`
OR a prepared zero-copy JSONL manifest, OR `LibriTTS-R`) using local `Whisper-large-v3`.

Why this matters:
  - Our TTS evaluation uses `Whisper-large-v3` to transcribe synthesized speech and compare against
    dataset reference transcripts.
  - Even on 100% real human ground-truth audio, `Whisper-large-v3` has a non-zero recognition WER
    floor (and on `Libriheavy`, automatic book forced-alignment introduces slight boundary/archaic
    spelling noise). Measuring this directly quantifies the exact oracle WER lower bound!
  - Optional `--include-vocos-resyn` (`--vocos-dir`) also measures `16kHz -> 24kHz -> Vocos 100-bin Mel
    -> Vocos waveform -> Whisper-large-v3` copy-synthesis WER ceiling.

Supports both Single-GPU (`python3`) and Multi-GPU parallel sharding (`torchrun --nproc_per_node=8`).

Usage Examples:
  # 1. Test Libriheavy official test_clean directly from Lhotse .jsonl.gz (8x H200 sharded):
  PYTHONPATH=src torchrun --nproc_per_node=8 scripts/eval_gt_whisper_wer.py \
    --cuts-jsonl /data/jepa_duplex_data/libriheavy_cuts/libriheavy_cuts_test_clean.jsonl.gz \
    --librilight-root /data/jepa_duplex_data/libri_light \
    --whisper-dir /data/models/whisper-large-v3 \
    --out-json runs/gt_whisper_floor_libriheavy_test_clean.json

  # 2. Sample 2,000 utterances uniformly from prepared 50,000h manifest (+ Vocos copy-synthesis check):
  PYTHONPATH=src torchrun --nproc_per_node=8 scripts/eval_gt_whisper_wer.py \
    --manifest /data/jepa_duplex_data/manifests/libriheavy_50kh_tts.jsonl \
    --max-samples 2000 \
    --whisper-dir /data/models/whisper-large-v3 \
    --include-vocos-resyn --vocos-dir /data/jepa_duplex_data/vocos_24khz \
    --out-json runs/gt_whisper_floor_libriheavy_50kh_sample2000.json

  # 3. Test LibriTTS-R test-clean (for direct oracle baseline comparison):
  PYTHONPATH=src torchrun --nproc_per_node=8 scripts/eval_gt_whisper_wer.py \
    --libritts-root /data/jepa_duplex_data/libritts_r --split test-clean \
    --whisper-dir /data/models/whisper-large-v3 \
    --out-json runs/gt_whisper_floor_libritts_r_test_clean.json
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
if (REPO_ROOT / ".pydeps").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pydeps"))

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from jepa_duplex.data_p0 import normalize_english_text, resample_to_24k
from jepa_duplex.data_p0_tts import (
    VocosMelHelper,
    load_libritts_r_manifest,
    read_tts_audio_segment,
)
from jepa_duplex.dist_utils import (
    DistInfo,
    cleanup_distributed,
    dist_barrier,
    gather_list_across_ranks,
    init_distributed,
)


_KNOWN_PREFIXES = (
    "download/librilight/",
    "./download/librilight/",
    "librilight/",
    "./librilight/",
    "download/",
    "./download/",
)


@dataclass
class EvalAudioRecord:
    utt_id: str
    wav_path: str
    start_sec: float
    dur_sec: float
    text: str


def resolve_hf_snapshot_dir(path_str: str) -> str:
    if not path_str or not os.path.isdir(path_str):
        return path_str
    if os.path.isfile(os.path.join(path_str, "config.json")):
        return path_str
    for cand_root in (Path(path_str), Path(path_str) / "snapshots"):
        if cand_root.is_dir():
            snaps = sorted(p for p in cand_root.iterdir() if p.is_dir() and (p / "config.json").is_file())
            if snaps:
                return str(snaps[-1])
    return path_str


def _open_maybe_gz(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _resolve_lh_audio_path(raw_source: str, librilight_root: str, cache: Dict[str, Optional[str]]) -> Optional[str]:
    src = raw_source.strip()
    if not src:
        return None
    if src in cache:
        return cache[src]

    root = os.path.abspath(librilight_root) if librilight_root else ""
    candidates: List[str] = []
    if os.path.isabs(src):
        candidates.append(src)
    if root:
        candidates.append(os.path.join(root, src))
        for pref in _KNOWN_PREFIXES:
            if src.startswith(pref):
                candidates.append(os.path.join(root, src[len(pref) :]))
        parts = src.replace("\\", "/").split("/")
        for split_tag in ("small", "medium", "large", "dev", "test_clean", "test_other"):
            if split_tag in parts:
                idx = parts.index(split_tag)
                candidates.append(os.path.join(root, *parts[idx:]))
                if os.path.basename(root) == split_tag and idx + 1 < len(parts):
                    candidates.append(os.path.join(root, *parts[idx + 1 :]))
    else:
        candidates.append(os.path.abspath(src))

    resolved = next((c for c in candidates if os.path.isfile(c)), None)
    cache[src] = resolved
    return resolved


_UNICODE_PUNC_TABLE = str.maketrans("’‘，。；？！（）：-《》、“”【】", "'',.;?!(): <>/\"\"[]")


def _clean_lh_book_text(s: str) -> str:
    s = s.translate(_UNICODE_PUNC_TABLE)
    s = re.sub(r"\[\s*\d+\s*\]", " ", s)
    return " ".join(s.split()).strip()


def _parse_lhotse_cut(cut: Dict[str, object], librilight_root: str, cache: Dict[str, Optional[str]]) -> Optional[EvalAudioRecord]:
    rec = cut.get("recording")
    if not isinstance(rec, dict):
        return None
    sources = rec.get("sources")
    if not isinstance(sources, list) or not sources or not isinstance(sources[0], dict):
        return None
    raw_src = str(sources[0].get("source", "")).strip()
    wav_path = _resolve_lh_audio_path(raw_src, librilight_root, cache)
    if wav_path is None:
        return None

    sups = cut.get("supervisions")
    sup = sups[0] if (isinstance(sups, list) and sups and isinstance(sups[0], dict)) else {}
    cut_start = float(cut.get("start", 0.0) or 0.0)
    cut_dur = float(cut.get("duration", 0.0) or 0.0)
    sup_start = float(sup.get("start", 0.0) or 0.0)
    sup_dur = float(sup.get("duration", cut_dur) or cut_dur)

    if sup_start >= 0.0:
        start_sec = max(0.0, cut_start + sup_start)
        rem_cut = max(0.0, cut_dur - sup_start) if cut_dur > sup_start else sup_dur
        dur_sec = min(rem_cut, sup_dur) if sup_dur > 0.0 else rem_cut
    else:
        start_sec = max(0.0, cut_start)
        adj_sup = max(0.0, sup_dur + sup_start)
        dur_sec = min(cut_dur, adj_sup) if (cut_dur > 0.0 and adj_sup > 0.0) else max(cut_dur, sup_dur)

    # In official k2-fsa/libriheavy: `custom.texts[0]` is the ground-truth Gutenberg book text
    # (`texts[1]` is the noisy pre-alignment ASR hypothesis and must NOT be used as ground truth);
    # in Stage-2 extracted Lhotse manifests, `sup["text"]` holds the ground-truth text.
    custom = sup.get("custom") if isinstance(sup.get("custom"), dict) else {}
    ctexts = custom.get("texts") if isinstance(custom, dict) else None
    raw_gt = ""
    if isinstance(ctexts, list) and len(ctexts) >= 1 and str(ctexts[0]).strip():
        raw_gt = str(ctexts[0]).strip()
    elif sup.get("text") is not None and str(sup.get("text")).strip():
        raw_gt = str(sup.get("text")).strip()
    text = _clean_lh_book_text(raw_gt)
    if not text or not normalize_english_text(text) or dur_sec <= 0.1:
        return None

    uid = str(cut.get("id") or sup.get("id") or f"{Path(wav_path).stem}_{int(round(start_sec * 100)):07d}")
    return EvalAudioRecord(utt_id=uid, wav_path=wav_path, start_sec=start_sec, dur_sec=dur_sec, text=text)


def load_eval_records(args: argparse.Namespace) -> List[EvalAudioRecord]:
    rng = random.Random(args.seed)
    records: List[EvalAudioRecord] = []

    if args.cuts_jsonl.strip():
        cut_files: List[str] = []
        for p in [x.strip() for x in args.cuts_jsonl.split(",") if x.strip()]:
            m = sorted(glob.glob(p))
            cut_files.extend(m if m else [p])
        cache: Dict[str, Optional[str]] = {}
        seen_valid = 0
        for cf in cut_files:
            if not os.path.isfile(cf):
                raise FileNotFoundError(f"Lhotse cuts file not found: {cf}")
            with _open_maybe_gz(cf) as fin:
                for line_i, raw in enumerate(fin, start=1):
                    if args.max_scan_lines > 0 and line_i > args.max_scan_lines:
                        break
                    s = raw.strip()
                    if not s:
                        continue
                    rec = _parse_lhotse_cut(json.loads(s), args.librilight_root, cache)
                    if rec is None:
                        continue
                    if rec.dur_sec < args.min_sec or (args.max_sec > 0.0 and rec.dur_sec > args.max_sec):
                        continue
                    seen_valid += 1
                    if args.max_samples <= 0:
                        records.append(rec)
                    elif len(records) < args.max_samples:
                        records.append(rec)
                    else:
                        j = rng.randrange(seen_valid)
                        if j < args.max_samples:
                            records[j] = rec
    elif args.manifest.strip():
        mp = os.path.abspath(args.manifest.strip())
        if not os.path.isfile(mp):
            raise FileNotFoundError(f"Manifest not found: {mp}")
        base_dir = Path(mp).parent
        idx_p = mp + ".idx.npz"
        # Fast O(1) random sampling when companion .idx.npz exists (e.g. 50,000h manifest!)
        if os.path.isfile(idx_p) and args.max_samples > 0:
            z = np.load(idx_p, allow_pickle=False)
            offsets = z["line_offsets"]
            durs = z["dur_secs"]
            mask = durs >= float(args.min_sec)
            if args.max_sec > 0.0:
                mask &= durs <= float(args.max_sec)
            cand_idx = np.nonzero(mask)[0]
            np_rng = np.random.default_rng(args.seed)
            if len(cand_idx) > args.max_samples:
                chosen = np.sort(np_rng.choice(cand_idx, size=args.max_samples, replace=False))
            else:
                chosen = cand_idx
            with open(mp, "rb") as fb:
                for gi in chosen:
                    fb.seek(int(offsets[int(gi)]))
                    d = json.loads(fb.readline().decode("utf-8"))
                    ap = str(d.get("wav_path") or d.get("audio_path") or "")
                    if not os.path.isabs(ap):
                        ap = str((base_dir / ap).resolve())
                    txt = str(d.get("text", "")).strip()
                    if not txt or not os.path.isfile(ap):
                        continue
                    dur_s = float(d.get("dur_sec", 0.0) or 0.0)
                    if dur_s <= 0.0:
                        bsize = int(d.get("byte_size", 0) or os.path.getsize(ap))
                        dur_s = max(0.1, float(max(0, bsize - 44)) / 48_000.0)
                    records.append(
                        EvalAudioRecord(
                            utt_id=str(d.get("utt_id", f"utt_{int(gi):08d}")),
                            wav_path=ap,
                            start_sec=float(d.get("start_sec", 0.0) or 0.0),
                            dur_sec=dur_s,
                            text=txt,
                        )
                    )
        else:
            seen_valid = 0
            with open(mp, "r", encoding="utf-8") as fin:
                for line_i, raw in enumerate(fin, start=1):
                    if args.max_scan_lines > 0 and line_i > args.max_scan_lines:
                        break
                    s = raw.strip()
                    if not s:
                        continue
                    d = json.loads(s)
                    ap = str(d.get("wav_path") or d.get("audio_path") or "")
                    if not ap:
                        continue
                    if not os.path.isabs(ap):
                        ap = str((base_dir / ap).resolve())
                    if not os.path.isfile(ap):
                        continue
                    txt = str(d.get("text", "")).strip()
                    if not txt or not normalize_english_text(txt):
                        continue
                    st_s = float(d.get("start_sec", 0.0) or 0.0)
                    dur_s = float(d.get("dur_sec", 0.0) or 0.0)
                    if dur_s <= 0.0:
                        bsize = int(d.get("byte_size", 0) or os.path.getsize(ap))
                        dur_s = max(0.1, float(max(0, bsize - 44)) / 48_000.0)
                    if dur_s < args.min_sec or (args.max_sec > 0.0 and dur_s > args.max_sec):
                        continue
                    rec = EvalAudioRecord(
                        utt_id=str(d.get("utt_id", f"utt_{line_i:08d}")),
                        wav_path=ap,
                        start_sec=st_s,
                        dur_sec=dur_s,
                        text=txt,
                    )
                    seen_valid += 1
                    if args.max_samples <= 0:
                        records.append(rec)
                    elif len(records) < args.max_samples:
                        records.append(rec)
                    else:
                        j = rng.randrange(seen_valid)
                        if j < args.max_samples:
                            records[j] = rec
    elif args.libritts_root.strip():
        items = load_libritts_r_manifest(args.libritts_root.strip(), args.split.strip())
        filtered = [
            EvalAudioRecord(
                utt_id=it.utt_id,
                wav_path=it.wav_path,
                start_sec=it.start_sec,
                dur_sec=it.est_dur_sec,
                text=it.text,
            )
            for it in items
            if it.est_dur_sec >= args.min_sec and (args.max_sec <= 0.0 or it.est_dur_sec <= args.max_sec)
        ]
        if args.max_samples > 0 and len(filtered) > args.max_samples:
            records = rng.sample(filtered, args.max_samples)
        else:
            records = filtered
    else:
        raise ValueError("Please specify one of `--cuts-jsonl`, `--manifest`, or `--libritts-root`.")

    if not records:
        raise RuntimeError("0 valid audio records matched! Check audio root paths and duration filters.")
    return records


def word_edit_distance(ref_words: List[str], hyp_words: List[str]) -> int:
    dp = list(range(len(hyp_words) + 1))
    for i in range(1, len(ref_words) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(hyp_words) + 1):
            cur = dp[j]
            dp[j] = prev if ref_words[i - 1] == hyp_words[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def compute_wer_stats(refs: List[str], hyps: List[str]) -> Dict[str, object]:
    norm_refs = [normalize_english_text(r) for r in refs]
    norm_hyps = [normalize_english_text(h) for h in hyps]
    total_err, total_words = 0, 0
    for r, h in zip(norm_refs, norm_hyps):
        rw, hw = r.split(), h.split()
        total_words += max(len(rw), 1)
        total_err += word_edit_distance(rw, hw)
    wer_pct = round(100.0 * float(total_err) / max(1, total_words), 2)
    out: Dict[str, object] = {
        "wer": wer_pct,
        "n_utterances": len(refs),
        "total_ref_words": total_words,
        "total_word_errors": total_err,
    }
    try:
        import jiwer

        m = jiwer.process_words(norm_refs, norm_hyps)
        out["wer"] = round(float(m.wer) * 100.0, 2)
        out["substitutions"] = int(m.substitutions)
        out["deletions"] = int(m.deletions)
        out["insertions"] = int(m.insertions)
    except Exception:
        pass
    return out


def summarize_predictions(rows: List[Tuple[str, float, str, str]]) -> Dict[str, object]:
    """`rows`: list of `(utt_id, dur_sec, norm_ref, norm_hyp)`."""
    refs_all = [r[2] for r in rows]
    hyps_all = [r[3] for r in rows]
    overall = compute_wer_stats(refs_all, hyps_all)

    buckets: Dict[str, object] = {}
    wer_4_10s, n_4_10s = -1.0, 0
    for bname, lo_s, hi_s in (
        ("0_4s", 0.0, 4.0),
        ("mel_llm_4_10s", 4.0, 10.0),
        ("10_20s", 10.0, 20.0),
        ("20s_plus", 20.0, 9999.0),
    ):
        sub = [r for r in rows if lo_s <= r[1] < hi_s]
        if sub:
            st = compute_wer_stats([x[2] for x in sub], [x[3] for x in sub])
            buckets[bname] = st
            if bname == "mel_llm_4_10s":
                wer_4_10s = float(st["wer"])  # type: ignore[arg-type]
                n_4_10s = int(st["n_utterances"])  # type: ignore[arg-type]

    # Top worst-WER examples for error-source inspection (alignment noise vs Whisper error)
    scored = []
    for uid, dur_s, nr, nh in rows:
        rw, hw = nr.split(), nh.split()
        ed = word_edit_distance(rw, hw)
        u_wer = round(100.0 * ed / max(1, len(rw)), 2)
        if ed > 0:
            scored.append({"utt_id": uid, "dur_sec": round(dur_s, 2), "utt_wer": u_wer, "word_errors": ed, "ref": nr, "hyp": nh})
    scored.sort(key=lambda d: (float(d["word_errors"]), float(d["utt_wer"])), reverse=True)  # type: ignore[arg-type]

    return {
        "wer_4_10s": wer_4_10s,
        "n_4_10s": n_4_10s,
        "wer_all": overall["wer"],
        "overall": overall,
        "length_buckets": buckets,
        "top_error_examples": scored[:15],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone Ground-Truth Audio Whisper-large-v3 WER Floor Evaluator")
    parser.add_argument("--cuts-jsonl", type=str, default="", help="Official libriheavy_cuts_*.jsonl[.gz] path(s) (comma-separated or glob)")
    parser.add_argument("--librilight-root", type=str, default="/data/jepa_duplex_data/libri_light", help="Root dir of Libri-Light audio for --cuts-jsonl")
    parser.add_argument("--manifest", type=str, default="", help="Prepared zero-copy TTS/ASR JSONL manifest path")
    parser.add_argument("--libritts-root", type=str, default="", help="Optional LibriTTS-R root dir for direct comparison")
    parser.add_argument("--split", type=str, default="test-clean", help="LibriTTS-R split name when --libritts-root is used")

    parser.add_argument("--whisper-dir", type=str, required=True, help="Local path to openai/whisper-large-v3")
    parser.add_argument("--out-json", type=str, default="runs/gt_whisper_wer_summary.json", help="Output JSON report path")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-GPU Whisper batch size")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = evaluate all; >0 = uniform deterministic sample of N utterances")
    parser.add_argument("--max-scan-lines", type=int, default=0, help="Optional cap on lines scanned when streaming unindexed multi-GB .jsonl.gz (0 = full scan)")
    parser.add_argument("--min-sec", type=float, default=0.5, help="Minimum segment duration (s)")
    parser.add_argument("--max-sec", type=float, default=30.0, help="Maximum segment duration (s; Whisper native window is 30s)")

    parser.add_argument("--include-vocos-resyn", action="store_true", help="Also evaluate 24kHz Vocos Mel copy-synthesis WER ceiling")
    parser.add_argument("--vocos-dir", type=str, default="/data/jepa_duplex_data/vocos_24khz", help="Path to vocos_24khz (used when --include-vocos-resyn)")
    parser.add_argument("--patch-frames", type=int, default=4, help="Patch frames for Vocos copy-synthesis padding alignment")
    parser.add_argument("--device", type=str, default="", help="Device when running without torchrun (default cuda:0)")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    is_torchrun = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    dist_info = init_distributed() if is_torchrun else None
    try:
        _run_eval(args, dist_info)
    finally:
        if dist_info is not None:
            cleanup_distributed()


def _run_eval(args: argparse.Namespace, dist_info: Optional[DistInfo]) -> None:
    is_main = True if dist_info is None else dist_info.is_main
    rank = 0 if dist_info is None else dist_info.rank
    world_size = 1 if dist_info is None else dist_info.world_size

    if dist_info is not None:
        device = dist_info.device
    elif args.device.strip():
        device = torch.device(args.device.strip())
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t_start = time.perf_counter()
    records = load_eval_records(args)
    if is_main:
        print(
            f"[GT-Whisper-WER] Loaded {len(records):,} ground-truth utterances | world_size={world_size} | "
            f"batch_size={args.batch_size} | vocos_resyn={args.include_vocos_resyn}",
            flush=True,
        )

    w_snap = resolve_hf_snapshot_dir(args.whisper_dir)
    w_proc = AutoProcessor.from_pretrained(w_snap, local_files_only=True)
    w_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        whisper = AutoModelForSpeechSeq2Seq.from_pretrained(w_snap, dtype=w_dtype, local_files_only=True).to(device).eval()
    except TypeError:
        whisper = AutoModelForSpeechSeq2Seq.from_pretrained(w_snap, torch_dtype=w_dtype, local_files_only=True).to(device).eval()

    vocos = (
        VocosMelHelper(args.vocos_dir, device=device, patch_frames=args.patch_frames)
        if args.include_vocos_resyn
        else None
    )

    my_indices = list(range(rank, len(records), world_size))
    local_gt_rows: List[Tuple[int, str, float, str, str]] = []
    local_resyn_rows: List[Tuple[int, str, float, str, str]] = []

    @torch.no_grad()
    def _transcribe_16k_batch(wavs_16k: List[np.ndarray]) -> List[str]:
        inp = w_proc(wavs_16k, sampling_rate=16_000, return_tensors="pt")
        feats = inp.input_features.to(device, dtype=w_dtype)
        gen_ids = whisper.generate(feats, language="en", task="transcribe", max_new_tokens=128)
        decoded = w_proc.batch_decode(gen_ids, skip_special_tokens=True)
        return [normalize_english_text(t) for t in decoded]

    bsz = max(1, int(args.batch_size))
    for st in range(0, len(my_indices), bsz):
        batch_idx = my_indices[st : st + bsz]
        wavs_16k: List[np.ndarray] = []
        resyn_16k: List[np.ndarray] = []
        valid_meta: List[Tuple[int, EvalAudioRecord, float]] = []

        for gi in batch_idx:
            rec = records[gi]
            wav_raw, sr = read_tts_audio_segment(rec.wav_path, rec.start_sec, rec.dur_sec)
            if wav_raw.ndim > 1:
                wav_raw = wav_raw.mean(axis=-1)
            actual_dur = len(wav_raw) / float(max(sr, 1))
            w16 = resample_to_24k(wav_raw, sr, 16_000)
            if len(w16) < 1600:
                w16 = np.pad(w16, (0, 1600 - len(w16)))
            wavs_16k.append(w16)
            valid_meta.append((gi, rec, actual_dur if actual_dur > 0.05 else rec.dur_sec))

            if vocos is not None:
                w24 = resample_to_24k(wav_raw, sr, 24_000)
                max_t = max(20, int(round(32.0 * 24_000 / (256 * args.patch_frames))))
                patches = vocos.wav_to_patches(w24, max_ticks=max_t)
                wav_rec_24k = np.clip(vocos.patches_to_wav(torch.from_numpy(patches).to(device)).cpu().numpy(), -0.99, 0.99)
                resyn_16k.append(resample_to_24k(wav_rec_24k, 24_000, 16_000))

        hyps_gt = _transcribe_16k_batch(wavs_16k)
        for (gi, rec, dur_s), hyp in zip(valid_meta, hyps_gt):
            local_gt_rows.append((gi, rec.utt_id, dur_s, normalize_english_text(rec.text), hyp))

        if vocos is not None and resyn_16k:
            hyps_resyn = _transcribe_16k_batch(resyn_16k)
            for (gi, rec, dur_s), hyp_r in zip(valid_meta, hyps_resyn):
                local_resyn_rows.append((gi, rec.utt_id, dur_s, normalize_english_text(rec.text), hyp_r))

        done = min(len(my_indices), st + bsz)
        if is_main and (done % max(bsz * 10, 50) < bsz or done == len(my_indices)):
            print(f"  [rank0] {done}/{len(my_indices)} utterances transcribed ({time.perf_counter()-t_start:.1f}s)", flush=True)

    if dist_info is not None and dist_info.distributed:
        all_gt = gather_list_across_ranks(local_gt_rows, dist_info)
        all_resyn = gather_list_across_ranks(local_resyn_rows, dist_info) if vocos is not None else []
        dist_barrier(dist_info)
    else:
        all_gt = local_gt_rows
        all_resyn = local_resyn_rows

    if not is_main:
        return

    all_gt.sort(key=lambda r: r[0])
    gt_summary = summarize_predictions([(r[1], r[2], r[3], r[4]) for r in all_gt])

    report: Dict[str, object] = {
        "source": args.cuts_jsonl or args.manifest or f"{args.libritts_root}:{args.split}",
        "whisper_dir": w_snap,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "ground_truth_human_audio": gt_summary,
    }
    if vocos is not None and all_resyn:
        all_resyn.sort(key=lambda r: r[0])
        report["vocos_24khz_copy_synthesis"] = summarize_predictions([(r[1], r[2], r[3], r[4]) for r in all_resyn])

    out_p = os.path.abspath(args.out_json)
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print(f"[GT Whisper-large-v3 WER Floor Summary] -> {out_p}")
    print(f"  Source                  : {report['source']}")
    print(f"  GT [4s, 10s] WER (%)    : {gt_summary['wer_4_10s']}%  (N={gt_summary['n_4_10s']})")
    print(f"  GT Full-Length WER (%)  : {gt_summary['wer_all']}%  (N={gt_summary['overall']['n_utterances']})")  # type: ignore[index]
    if "vocos_24khz_copy_synthesis" in report:
        vs = report["vocos_24khz_copy_synthesis"]  # type: ignore[assignment]
        print(f"  Vocos Copy-Syn [4,10s]  : {vs['wer_4_10s']}%  (N={vs['n_4_10s']})")  # type: ignore[index]
        print(f"  Vocos Copy-Syn All WER  : {vs['wer_all']}%")  # type: ignore[index]
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
