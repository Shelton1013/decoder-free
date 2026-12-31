#!/usr/bin/env python3
"""Zero-Copy Libriheavy 50,000h (`5whour`) TTS Manifest & Binary CSR Index Builder.

Converts official `k2-fsa / pkufool/libriheavy` Lhotse cut manifests (`libriheavy_cuts_{small,medium,large,dev,test_clean,test_other}.jsonl.gz`)
plus Meta `Libri-Light` long `.flac` chapter recordings into:
  1. Zero-copy `O(1)` `SoundFile.seek` TTS JSONL manifest (`{wav_path, start_sec, dur_sec, text, speaker_id, utt_id}`),
     duplicating **0 bytes** of the ~3.1 TB Libri-Light audio on disk;
  2. Precomputed binary NumPy byte-offset + CSR same-speaker & `[1.2s, 4.5s]` short-prompt index (`<out>.idx.npz`),
     keeping host RAM `< 300 MB` across all `~13.5M` (`50,000h`) utterances under 8-GPU `torchrun`;
  3. Optional speaker-balanced `T0` warmup subset JSONL (`--out-t0-jsonl`, e.g. `1,000h`) for fast Stage-0
     24 kHz Vocos `pf=4` ASR backbone alignment before Stage-3 TTS.

Runs in a single streaming `O(1)`-RAM pass with directory/file existence caching (`~60k` unique `.flac` checks
instead of `13.5M` `stat()` syscalls). Does NOT download any data automatically.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


_UNICODE_PUNC_TABLE = str.maketrans("’‘，。；？！（）：-《》、“”【】", "'',.;?!(): <>/\"\"[]")


def clean_libriheavy_book_text(s: str) -> str:
    """Clean official Libriheavy `custom.texts[0]` book transcript (normalize quotes & strip `[193]` page/footnote tags)."""
    s = s.translate(_UNICODE_PUNC_TABLE)
    s = re.sub(r"\[\s*\d+\s*\]", " ", s)
    return " ".join(s.split()).strip()


def normalize_english_text(text: str) -> str:
    """Standard lowercase English normalization matching `jepa_duplex.data_p0.normalize_english_text`."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_tts_jsonl_index_standalone(
    jsonl_path: str,
    idx_path: Optional[str] = None,
    short_lo_sec: float = 1.2,
    short_hi_sec: float = 4.5,
) -> str:
    """Pure-NumPy `<jsonl>.idx.npz` builder (works even on cluster login nodes without `torch` installed)."""
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot index missing JSONL manifest: {p}")
    out_idx = idx_path or (str(p) + ".idx.npz")

    offsets_list: List[int] = []
    durs_list: List[float] = []
    item_spk_list: List[int] = []
    spk_name_to_id: Dict[str, int] = {}
    spk_buckets: List[List[int]] = []
    spk_short_buckets: List[List[int]] = []

    with p.open("rb") as fb:
        while True:
            pos = fb.tell()
            raw_line = fb.readline()
            if not raw_line:
                break
            s = raw_line.strip()
            if not s:
                continue
            d = json.loads(s.decode("utf-8"))
            txt = str(d.get("text", "")).strip()
            if not txt:
                continue
            dur_s = float(d.get("dur_sec", 0.0) or 0.0)
            if dur_s <= 0.0:
                bsize = int(d.get("byte_size", 0) or 0)
                dur_s = max(0.1, float(max(0, bsize - 44)) / 48_000.0) if bsize > 0 else 4.0
            uid = str(d.get("utt_id", f"utt_{len(offsets_list):08d}"))
            spk = str(d.get("speaker_id", "")).strip()
            if not spk:
                spk = uid.split("_")[0] if "_" in uid else "spk0"

            sid = spk_name_to_id.get(spk)
            if sid is None:
                sid = len(spk_name_to_id)
                spk_name_to_id[spk] = sid
                spk_buckets.append([])
                spk_short_buckets.append([])

            cur_i = len(offsets_list)
            offsets_list.append(pos)
            durs_list.append(dur_s)
            item_spk_list.append(sid)
            spk_buckets[sid].append(cur_i)
            if short_lo_sec <= dur_s <= short_hi_sec:
                spk_short_buckets[sid].append(cur_i)

    if not offsets_list:
        raise RuntimeError(f"Found 0 valid TTS records while indexing {p}")

    n_spks = len(spk_buckets)
    spk_offsets = np.zeros(n_spks + 1, dtype=np.int64)
    spk_short_offsets = np.zeros(n_spks + 1, dtype=np.int64)
    for sid in range(n_spks):
        spk_offsets[sid + 1] = spk_offsets[sid] + len(spk_buckets[sid])
        spk_short_offsets[sid + 1] = spk_short_offsets[sid] + len(spk_short_buckets[sid])

    spk_indices = np.empty(int(spk_offsets[-1]), dtype=np.int32)
    spk_short_indices = np.empty(int(spk_short_offsets[-1]), dtype=np.int32)
    for sid in range(n_spks):
        a, b = int(spk_offsets[sid]), int(spk_offsets[sid + 1])
        if b > a:
            spk_indices[a:b] = spk_buckets[sid]
        sa, sb = int(spk_short_offsets[sid]), int(spk_short_offsets[sid + 1])
        if sb > sa:
            spk_short_indices[sa:sb] = spk_short_buckets[sid]

    tmp_out = out_idx + ".tmp.npz"
    np.savez(
        tmp_out,
        line_offsets=np.asarray(offsets_list, dtype=np.int64),
        dur_secs=np.asarray(durs_list, dtype=np.float32),
        item_spk_id=np.asarray(item_spk_list, dtype=np.int32),
        spk_offsets=spk_offsets,
        spk_indices=spk_indices,
        spk_short_offsets=spk_short_offsets,
        spk_short_indices=spk_short_indices,
    )
    os.replace(tmp_out, out_idx)
    return out_idx


_KNOWN_PREFIXES = (
    "download/librilight/",
    "./download/librilight/",
    "librilight/",
    "./librilight/",
    "download/",
    "./download/",
)


def open_text_maybe_gz(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def resolve_libriheavy_audio_path(
    raw_source: str,
    librilight_root: str,
    exists_cache: Optional[Dict[str, Optional[str]]] = None,
    verify_exists: bool = True,
) -> Optional[str]:
    """Resolve Lhotse `recording.sources[0].source` against `--librilight-root` with O(1) file-level caching."""
    src = raw_source.strip()
    if not src:
        return None
    if exists_cache is not None and src in exists_cache:
        return exists_cache[src]

    root = os.path.abspath(librilight_root) if librilight_root else ""
    candidates: List[str] = []
    if os.path.isabs(src):
        candidates.append(src)
    if root:
        candidates.append(os.path.join(root, src))
        for pref in _KNOWN_PREFIXES:
            if src.startswith(pref):
                stripped = src[len(pref) :]
                candidates.append(os.path.join(root, stripped))
        # Also handle when `--librilight-root` points directly to `.../libri_light/large`
        parts = src.replace("\\", "/").split("/")
        for split_tag in ("small", "medium", "large", "dev", "test_clean", "test_other"):
            if split_tag in parts:
                idx = parts.index(split_tag)
                candidates.append(os.path.join(root, *parts[idx:]))
                if os.path.basename(root) == split_tag and idx + 1 < len(parts):
                    candidates.append(os.path.join(root, *parts[idx + 1 :]))
    else:
        candidates.append(os.path.abspath(src))

    resolved: Optional[str] = None
    if not verify_exists:
        resolved = candidates[1] if (len(candidates) > 1 and not os.path.isabs(src)) else candidates[0]
    else:
        for cand in candidates:
            if os.path.isfile(cand):
                resolved = cand
                break

    if exists_cache is not None:
        exists_cache[src] = resolved
    return resolved


def extract_lhotse_cut_fields(
    cut: Dict[str, object],
    text_style: str = "punctuated",
) -> Optional[Tuple[str, str, str, float, float, str]]:
    """Extract `(raw_audio_source, utt_id, speaker_id, start_sec, dur_sec, text)` from a Lhotse cut dict."""
    rec = cut.get("recording")
    if not isinstance(rec, dict):
        return None
    sources = rec.get("sources")
    if not isinstance(sources, list) or not sources:
        return None
    src0 = sources[0]
    if not isinstance(src0, dict):
        return None
    raw_source = str(src0.get("source", "")).strip()
    if not raw_source:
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

    if dur_sec <= 0.05:
        return None

    # Official k2-fsa/libriheavy schema:
    #   - Raw cuts (`libriheavy_cuts_*.jsonl.gz`): `sup["text"]` is None;
    #     `sup["custom"]["texts"][0]` is the TRUE Gutenberg book transcript (with casing & punctuation),
    #     while `sup["custom"]["texts"][1]` is the noisy pre-alignment Zipformer ASR hypothesis (DO NOT USE!).
    #   - Stage-2 extracted cuts (`cases_and_punc/lhotse/*.jsonl.gz`): `custom` is deleted and `sup["text"]` holds the text.
    custom = sup.get("custom") if isinstance(sup.get("custom"), dict) else {}
    ctexts = custom.get("texts") if isinstance(custom, dict) else None
    raw_gt_text = ""
    if isinstance(ctexts, list) and len(ctexts) >= 1 and str(ctexts[0]).strip():
        raw_gt_text = str(ctexts[0]).strip()
    elif sup.get("text") is not None and str(sup.get("text")).strip():
        raw_gt_text = str(sup.get("text")).strip()

    text = clean_libriheavy_book_text(raw_gt_text)
    if text_style == "uppercase":
        text = normalize_english_text(text).upper()
    if not text:
        return None

    utt_id = str(cut.get("id") or sup.get("id") or "").strip()
    speaker_id = str(sup.get("speaker") or "").strip()
    if not speaker_id:
        # Libri-Light layout: .../{small|medium|large}/<speaker_id>/<book_id>/<chapter>.flac
        parts = raw_source.replace("\\", "/").split("/")
        speaker_id = parts[-3] if len(parts) >= 3 else "spk0"
    if not utt_id:
        stem = Path(raw_source).stem
        utt_id = f"{speaker_id}_{stem}_{int(round(start_sec * 100)):07d}"

    return raw_source, utt_id, speaker_id, round(start_sec, 4), round(dur_sec, 4), text


def expand_input_paths(spec: str) -> List[str]:
    paths: List[str] = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        matched = sorted(glob.glob(part))
        if matched:
            paths.extend(matched)
        else:
            paths.append(part)
    return paths


def run_lhotse_prep(args: argparse.Namespace) -> None:
    cut_files = expand_input_paths(args.cuts_jsonl)
    if not cut_files:
        raise ValueError("No `--cuts-jsonl` files specified.")
    for cf in cut_files:
        if not os.path.isfile(cf):
            raise FileNotFoundError(f"Libriheavy Lhotse cuts file not found: {cf}")

    out_p = Path(os.path.abspath(args.out_jsonl))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    idx_out_p = str(out_p) + ".idx.npz"
    stats_out_p = str(out_p) + ".stats.json"

    t0_fh = None
    t0_keep_prob = 0.0
    if args.out_t0_jsonl.strip() and args.t0_hours > 0.0:
        t0_p = Path(os.path.abspath(args.out_t0_jsonl))
        t0_p.parent.mkdir(parents=True, exist_ok=True)
        t0_fh = open(str(t0_p) + ".tmp", "w", encoding="utf-8")
        est_total_h = args.max_hours if args.max_hours > 0.0 else args.expected_total_hours
        t0_keep_prob = min(1.0, (args.t0_hours * 1.15) / max(1.0, est_total_h))

    unlab_fh = None
    if args.out_unlabeled_jsonl.strip():
        unlab_p = Path(os.path.abspath(args.out_unlabeled_jsonl))
        unlab_p.parent.mkdir(parents=True, exist_ok=True)
        unlab_fh = open(str(unlab_p) + ".tmp", "w", encoding="utf-8")

    exists_cache: Dict[str, Optional[str]] = {}
    offsets_list: List[int] = []
    durs_list: List[float] = []
    item_spk_list: List[int] = []
    spk_name_to_id: Dict[str, int] = {}
    spk_buckets: List[List[int]] = []
    spk_short_buckets: List[List[int]] = []

    counts = {
        "raw_lines": 0,
        "kept": 0,
        "filtered_missing_audio": 0,
        "filtered_duration": 0,
        "filtered_empty_or_cps": 0,
        "filtered_parse": 0,
        "t0_kept": 0,
    }
    kept_sec = 0.0
    t0_sec = 0.0
    max_sec_cap = args.max_hours * 3600.0 if args.max_hours > 0.0 else 0.0
    t0_max_sec_cap = args.t0_hours * 3600.0 if args.t0_hours > 0.0 else 0.0
    t_start = time.perf_counter()

    tmp_jsonl = str(out_p) + ".tmp"
    with open(tmp_jsonl, "wb") as out_fb:
        for cf in cut_files:
            print(f"[Libriheavy-Prep] Streaming {cf} ...", flush=True)
            with open_text_maybe_gz(cf) as fin:
                for raw_line in fin:
                    s = raw_line.strip()
                    if not s:
                        continue
                    counts["raw_lines"] += 1
                    try:
                        cut = json.loads(s)
                    except Exception:
                        counts["filtered_parse"] += 1
                        continue

                    parsed = extract_lhotse_cut_fields(cut, text_style=args.text_style)
                    if parsed is None:
                        counts["filtered_parse"] += 1
                        continue
                    raw_src, utt_id, speaker_id, start_sec, dur_sec, text = parsed

                    if dur_sec < args.min_sec or dur_sec > args.max_sec:
                        counts["filtered_duration"] += 1
                        continue

                    norm_t = normalize_english_text(text)
                    cps = float(len(norm_t)) / max(dur_sec, 0.1)
                    if len(norm_t) < 2 or cps < args.min_cps or cps > args.max_cps:
                        counts["filtered_empty_or_cps"] += 1
                        continue

                    wav_path = resolve_libriheavy_audio_path(
                        raw_src,
                        args.librilight_root,
                        exists_cache=exists_cache,
                        verify_exists=not args.skip_exists_check,
                    )
                    if wav_path is None:
                        counts["filtered_missing_audio"] += 1
                        continue

                    rec_obj = {
                        "wav_path": wav_path,
                        "text": text,
                        "speaker_id": speaker_id,
                        "utt_id": utt_id,
                        "start_sec": start_sec,
                        "dur_sec": dur_sec,
                    }
                    pos = out_fb.tell()
                    encoded = (json.dumps(rec_obj, ensure_ascii=False) + "\n").encode("utf-8")
                    out_fb.write(encoded)

                    sid = spk_name_to_id.get(speaker_id)
                    if sid is None:
                        sid = len(spk_name_to_id)
                        spk_name_to_id[speaker_id] = sid
                        spk_buckets.append([])
                        spk_short_buckets.append([])

                    cur_idx = len(offsets_list)
                    offsets_list.append(pos)
                    durs_list.append(dur_sec)
                    item_spk_list.append(sid)
                    spk_buckets[sid].append(cur_idx)
                    if 1.2 <= dur_sec <= 4.5:
                        spk_short_buckets[sid].append(cur_idx)

                    counts["kept"] += 1
                    kept_sec += dur_sec

                    if t0_fh is not None and t0_sec < t0_max_sec_cap:
                        hval = (zlib.crc32(utt_id.encode("utf-8")) & 0xFFFFFFFF) / 4294967296.0
                        if hval <= t0_keep_prob:
                            t0_rec = {
                                "audio_path": wav_path,
                                "text": text,
                                "utt_id": utt_id,
                                "start_sec": start_sec,
                                "dur_sec": dur_sec,
                            }
                            t0_fh.write(json.dumps(t0_rec, ensure_ascii=False) + "\n")
                            t0_sec += dur_sec
                            counts["t0_kept"] += 1

                    if unlab_fh is not None:
                        unlab_rec = {
                            "audio_path": wav_path,
                            "text": "",
                            "utt_id": utt_id,
                            "start_sec": start_sec,
                            "dur_sec": dur_sec,
                        }
                        unlab_fh.write(json.dumps(unlab_rec, ensure_ascii=False) + "\n")

                    if counts["kept"] % 500_000 == 0:
                        el = time.perf_counter() - t_start
                        print(
                            f"  [Progress] kept={counts['kept']:,} ({kept_sec/3600.0:,.1f}h) | "
                            f"spks={len(spk_buckets):,} | unique_flacs={len(exists_cache):,} | {el:.1f}s",
                            flush=True,
                        )

                    if max_sec_cap > 0.0 and kept_sec >= max_sec_cap:
                        break
            if max_sec_cap > 0.0 and kept_sec >= max_sec_cap:
                break

    if t0_fh is not None:
        t0_fh.close()
        os.replace(str(os.path.abspath(args.out_t0_jsonl)) + ".tmp", os.path.abspath(args.out_t0_jsonl))
    if unlab_fh is not None:
        unlab_fh.close()
        os.replace(str(os.path.abspath(args.out_unlabeled_jsonl)) + ".tmp", os.path.abspath(args.out_unlabeled_jsonl))

    if counts["kept"] == 0:
        if os.path.exists(tmp_jsonl):
            os.remove(tmp_jsonl)
        raise RuntimeError(
            f"0 valid utterances kept! stats={json.dumps(counts)} "
            f"(Check `--librilight-root {args.librilight_root}` or pass `--skip-exists-check` for dry-run)."
        )

    os.replace(tmp_jsonl, str(out_p))

    # Persist binary CSR speaker + byte-offset index `.idx.npz` directly from our single pass!
    n_spks = len(spk_buckets)
    spk_offsets = np.zeros(n_spks + 1, dtype=np.int64)
    spk_short_offsets = np.zeros(n_spks + 1, dtype=np.int64)
    spks_with_short = 0
    for sid in range(n_spks):
        spk_offsets[sid + 1] = spk_offsets[sid] + len(spk_buckets[sid])
        spk_short_offsets[sid + 1] = spk_short_offsets[sid] + len(spk_short_buckets[sid])
        if spk_short_buckets[sid]:
            spks_with_short += 1

    spk_indices = np.empty(int(spk_offsets[-1]), dtype=np.int32)
    spk_short_indices = np.empty(int(spk_short_offsets[-1]), dtype=np.int32)
    for sid in range(n_spks):
        a, b = int(spk_offsets[sid]), int(spk_offsets[sid + 1])
        if b > a:
            spk_indices[a:b] = spk_buckets[sid]
        sa, sb = int(spk_short_offsets[sid]), int(spk_short_offsets[sid + 1])
        if sb > sa:
            spk_short_indices[sa:sb] = spk_short_buckets[sid]

    tmp_idx = idx_out_p + ".tmp.npz"
    np.savez(
        tmp_idx,
        line_offsets=np.asarray(offsets_list, dtype=np.int64),
        dur_secs=np.asarray(durs_list, dtype=np.float32),
        item_spk_id=np.asarray(item_spk_list, dtype=np.int32),
        spk_offsets=spk_offsets,
        spk_indices=spk_indices,
        spk_short_offsets=spk_short_offsets,
        spk_short_indices=spk_short_indices,
    )
    os.replace(tmp_idx, idx_out_p)

    stats = {
        "out_jsonl": str(out_p),
        "out_idx_npz": idx_out_p,
        "idx_size_mb": round(os.path.getsize(idx_out_p) / (1024 * 1024), 2),
        "cuts_files": cut_files,
        "librilight_root": os.path.abspath(args.librilight_root) if args.librilight_root else "",
        "kept_hours": round(kept_sec / 3600.0, 2),
        "kept_utterances": counts["kept"],
        "num_speakers": n_spks,
        "speakers_with_short_1p2_4p5s_ref": spks_with_short,
        "t0_subset_jsonl": os.path.abspath(args.out_t0_jsonl) if args.out_t0_jsonl.strip() else "",
        "t0_subset_hours": round(t0_sec / 3600.0, 2),
        "counts": counts,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    with open(stats_out_p, "w", encoding="utf-8") as sfh:
        json.dump(stats, sfh, indent=2, ensure_ascii=False)
    print(f"[Libriheavy-Prep DONE]\n{json.dumps(stats, indent=2, ensure_ascii=False)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Copy Libriheavy 50,000h TTS Manifest & CSR Index Builder")
    parser.add_argument(
        "--mode",
        choices=["lhotse_cuts", "index_only"],
        default="lhotse_cuts",
        help="'lhotse_cuts': parse official libriheavy_cuts_*.jsonl[.gz]; 'index_only': build .idx.npz for an existing JSONL",
    )
    parser.add_argument(
        "--cuts-jsonl",
        type=str,
        default="",
        help="Comma-separated or glob path(s) to official libriheavy_cuts_{small,medium,large}.jsonl.gz",
    )
    parser.add_argument(
        "--librilight-root",
        type=str,
        default="/data/jepa_duplex_data/libri_light",
        help="Root directory containing extracted Libri-Light {small,medium,large}/<spk>/<book>/*.flac",
    )
    parser.add_argument(
        "--out-jsonl",
        type=str,
        required=True,
        help="Output zero-copy TTS JSONL manifest path (companion .idx.npz is written alongside it)",
    )
    parser.add_argument(
        "--out-t0-jsonl",
        type=str,
        default="",
        help="Optional speaker-stratified subset JSONL for fast Stage-0 (T0) 24kHz Vocos ASR warmup",
    )
    parser.add_argument("--t0-hours", type=float, default=1000.0, help="Target hours for --out-t0-jsonl (default 1000h)")
    parser.add_argument("--expected-total-hours", type=float, default=50000.0, help="Expected input hours for T0 stream sampling")
    parser.add_argument(
        "--out-unlabeled-jsonl",
        type=str,
        default="",
        help="Optional pure-audio unlabeled JSONL (`text=''`) for Stage-0 unlabeled Mid-JEPA pretraining",
    )
    parser.add_argument("--text-style", choices=["punctuated", "uppercase"], default="punctuated")
    parser.add_argument("--min-sec", type=float, default=1.2, help="Minimum segment duration in seconds")
    parser.add_argument("--max-sec", type=float, default=16.0, help="Maximum segment duration in seconds")
    parser.add_argument("--min-cps", type=float, default=3.0, help="Minimum normalized chars/sec filter")
    parser.add_argument("--max-cps", type=float, default=32.0, help="Maximum normalized chars/sec filter")
    parser.add_argument("--max-hours", type=float, default=0.0, help="0 = full 50,000h; >0 = cap total output hours")
    parser.add_argument("--skip-exists-check", action="store_true", help="Skip os.path.isfile verification on audio paths")
    args = parser.parse_args()

    if args.mode == "index_only":
        t0 = time.perf_counter()
        idx_p = build_tts_jsonl_index_standalone(args.out_jsonl)
        print(f"[Index-Only DONE] Built {idx_p} ({os.path.getsize(idx_p)/(1024*1024):.2f} MB) in {time.perf_counter()-t0:.1f}s")
        return

    run_lhotse_prep(args)


if __name__ == "__main__":
    main()
