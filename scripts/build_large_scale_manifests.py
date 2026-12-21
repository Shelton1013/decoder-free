#!/usr/bin/env python3
"""Zero-copy JSONL manifest builder for massive audio corpora (Libri-Light, GigaSpeech, Folder).

Never re-encodes or duplicates audio files on disk: inspects headers (`sf.info`) or metadata JSONs
in seconds and emits `{audio_path, start_sec, dur_sec, text, utt_id}` JSONL lines ready for O(1)
`soundfile.SoundFile.seek()` streaming in `run_p0_3_qwen_jepa.py`.

Examples:
  # 1. Libri-Light medium (5,193h audiobooks -> 6-15s speech slices, strictly unlabeled text="")
  python scripts/build_large_scale_manifests.py \
      --mode librilight \
      --input-root /data/libri_light/medium \
      --out-jsonl /data/manifests/librilight_medium_unlab.jsonl \
      --min-sec 4.0 --target-sec 12.0 --max-sec 16.0

  # 2. GigaSpeech JSON metadata (M=1,000h / L=2,500h / XL=10,000h -> labeled or unlabeled)
  python scripts/build_large_scale_manifests.py \
      --mode gigaspeech \
      --input-root /data/gigaspeech \
      --gigaspeech-subset XL \
      --strip-text \
      --out-jsonl /data/manifests/gigaspeech_xl_unlab.jsonl

  # 3. GigaSpeech HuggingFace Arrow/Parquet shards (exported or cached)
  python scripts/build_large_scale_manifests.py \
      --mode hf_parquet \
      --input-root /data/gigaspeech_hf \
      --audio-out-dir /data/gigaspeech_hf_wavs \
      --out-jsonl /data/manifests/gigaspeech_hf.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import soundfile as sf

_GIGA_TAGS_RE = re.compile(r"<[A-Z_]+>")


def clean_gigaspeech_text(raw: str) -> str:
    txt = _GIGA_TAGS_RE.sub(" ", raw)
    txt = txt.lower()
    txt = re.sub(r"[^a-z0-9'\s]", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def slice_vad_intervals(
    voice_activity: List[Tuple[float, float]],
    total_dur: float,
    min_sec: float,
    target_sec: float,
    max_sec: float,
) -> List[Tuple[float, float]]:
    """Merge Libri-Light VAD intervals `[(start, end), ...]` into clean [min_sec, max_sec] chunks."""
    chunks: List[Tuple[float, float]] = []
    cur_st = -1.0
    cur_ed = -1.0

    for st, ed in voice_activity:
        st = max(0.0, float(st))
        ed = min(total_dur, float(ed))
        if ed <= st:
            continue
        # Sub-divide any single continuous speech block longer than max_sec
        while (ed - st) > max_sec:
            if cur_st >= 0.0 and (cur_ed - cur_st) >= min_sec:
                chunks.append((cur_st, cur_ed - cur_st))
                cur_st, cur_ed = -1.0, -1.0
            chunks.append((st, target_sec))
            st += target_sec
        if cur_st < 0.0:
            cur_st, cur_ed = st, ed
        elif (ed - cur_st) <= max_sec and (st - cur_ed) <= 1.2:
            cur_ed = ed
            if (cur_ed - cur_st) >= target_sec:
                chunks.append((cur_st, cur_ed - cur_st))
                cur_st, cur_ed = -1.0, -1.0
        else:
            if (cur_ed - cur_st) >= min_sec:
                chunks.append((cur_st, cur_ed - cur_st))
            cur_st, cur_ed = st, ed

    if cur_st >= 0.0 and (cur_ed - cur_st) >= min_sec:
        chunks.append((cur_st, cur_ed - cur_st))
    return chunks


def slice_uniform_intervals(
    total_dur: float,
    min_sec: float,
    target_sec: float,
    max_sec: float,
) -> List[Tuple[float, float]]:
    chunks: List[Tuple[float, float]] = []
    t = 0.0
    while (total_dur - t) >= min_sec:
        rem = total_dur - t
        if rem <= max_sec:
            chunks.append((t, rem))
            break
        chunks.append((t, target_sec))
        t += target_sec
    return chunks


def build_librilight_manifest(
    input_root: str,
    out_jsonl: str,
    min_sec: float = 4.0,
    target_sec: float = 12.0,
    max_sec: float = 16.0,
    max_hours: float = 0.0,
) -> Dict[str, float]:
    """Scan Libri-Light `.flac` files (using companion `.json` VAD if present) into zero-copy JSONL."""
    root = Path(input_root)
    audio_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".flac", ".wav", ".ogg")
    )
    if not audio_files:
        raise RuntimeError(f"Found 0 audio files under {root}")

    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    n_chunks = 0
    total_sec = 0.0
    vad_used = 0
    max_sec_budget = max_hours * 3600.0 if max_hours > 0.0 else 0.0

    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        for af in audio_files:
            try:
                info = sf.info(str(af))
                dur = float(info.duration)
            except Exception:
                continue
            if dur < min_sec:
                continue

            json_meta = af.with_suffix(".json")
            intervals: List[Tuple[float, float]] = []
            if json_meta.exists():
                try:
                    meta = json.loads(json_meta.read_text(encoding="utf-8"))
                    va = meta.get("voice_activity")
                    if isinstance(va, list) and va:
                        intervals = slice_vad_intervals(
                            [(float(x[0]), float(x[1])) for x in va],
                            total_dur=dur,
                            min_sec=min_sec,
                            target_sec=target_sec,
                            max_sec=max_sec,
                        )
                        if intervals:
                            vad_used += 1
                except Exception:
                    intervals = []
            if not intervals:
                intervals = slice_uniform_intervals(dur, min_sec=min_sec, target_sec=target_sec, max_sec=max_sec)

            stem = af.stem
            for c_idx, (st_s, d_s) in enumerate(intervals):
                rec = {
                    "utt_id": f"ll_{stem}_{c_idx:05d}",
                    "audio_path": str(af.resolve()),
                    "start_sec": round(st_s, 3),
                    "dur_sec": round(d_s, 3),
                    "text": "",
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_chunks += 1
                total_sec += d_s
                if max_sec_budget > 0.0 and total_sec >= max_sec_budget:
                    break
            if max_sec_budget > 0.0 and total_sec >= max_sec_budget:
                break

    stats = {
        "files_scanned": len(audio_files),
        "vad_files_used": vad_used,
        "chunks_written": n_chunks,
        "hours": round(total_sec / 3600.0, 2),
    }
    print(f"[build_librilight_manifest] -> {out_jsonl}: {json.dumps(stats)}", flush=True)
    return stats


def build_gigaspeech_json_manifest(
    input_root: str,
    out_jsonl: str,
    subset: str = "M",
    split_tag: str = "train",
    strip_text: bool = False,
    min_sec: float = 1.5,
    max_sec: float = 20.0,
    max_hours: float = 0.0,
) -> Dict[str, float]:
    """Parse official `GigaSpeech.json` into zero-copy segment seek JSONL."""
    root = Path(input_root)
    meta_path = root / "GigaSpeech.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"GigaSpeech.json not found under {root}")

    subset_tag = f"{{{subset}}}" if not subset.startswith("{") else subset
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)

    n_segs = 0
    total_sec = 0.0
    max_sec_budget = max_hours * 3600.0 if max_hours > 0.0 else 0.0

    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        for aud in meta.get("audios", []):
            rel_path = aud.get("path", "")
            full_path = root / rel_path
            if not full_path.exists():
                continue
            for seg in aud.get("segments", []):
                subsets = seg.get("subsets", [])
                if split_tag == "train" and subset_tag not in subsets:
                    continue
                if split_tag in ("DEV", "TEST") and f"{{{split_tag}}}" not in subsets:
                    continue
                st = float(seg.get("begin_time", 0.0))
                ed = float(seg.get("end_time", 0.0))
                dur = ed - st
                if dur < min_sec or dur > max_sec:
                    continue
                raw_text = str(seg.get("text_tn", seg.get("text", "")))
                if "<NOISE>" in raw_text or "<MUSIC>" in raw_text:
                    if not strip_text:
                        continue
                txt = "" if strip_text else clean_gigaspeech_text(raw_text)
                if not strip_text and not txt:
                    continue
                rec = {
                    "utt_id": str(seg.get("sid", f"gs_{n_segs:08d}")),
                    "audio_path": str(full_path.resolve()),
                    "start_sec": round(st, 3),
                    "dur_sec": round(dur, 3),
                    "text": txt,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_segs += 1
                total_sec += dur
                if max_sec_budget > 0.0 and total_sec >= max_sec_budget:
                    break
            if max_sec_budget > 0.0 and total_sec >= max_sec_budget:
                break

    stats = {"segments_written": n_segs, "hours": round(total_sec / 3600.0, 2)}
    print(f"[build_gigaspeech_json_manifest] -> {out_jsonl}: {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-copy JSONL manifests for Libri-Light & GigaSpeech")
    parser.add_argument("--mode", choices=["librilight", "gigaspeech"], required=True)
    parser.add_argument("--input-root", type=str, required=True)
    parser.add_argument("--out-jsonl", type=str, required=True)
    parser.add_argument("--gigaspeech-subset", type=str, default="M", help="XS, S, M, L, XL, DEV, TEST")
    parser.add_argument("--gigaspeech-split", choices=["train", "DEV", "TEST"], default="train")
    parser.add_argument("--strip-text", action="store_true", help="Force text='' for strictly unlabeled JEPA")
    parser.add_argument("--min-sec", type=float, default=3.0)
    parser.add_argument("--target-sec", type=float, default=12.0)
    parser.add_argument("--max-sec", type=float, default=16.0)
    parser.add_argument("--max-hours", type=float, default=0.0, help="Optional cap in hours (0 = all)")
    args = parser.parse_args()

    if args.mode == "librilight":
        build_librilight_manifest(
            input_root=args.input_root,
            out_jsonl=args.out_jsonl,
            min_sec=args.min_sec,
            target_sec=args.target_sec,
            max_sec=args.max_sec,
            max_hours=args.max_hours,
        )
    elif args.mode == "gigaspeech":
        build_gigaspeech_json_manifest(
            input_root=args.input_root,
            out_jsonl=args.out_jsonl,
            subset=args.gigaspeech_subset,
            split_tag=args.gigaspeech_split,
            strip_text=args.strip_text,
            min_sec=args.min_sec,
            max_sec=args.max_sec,
            max_hours=args.max_hours,
        )


if __name__ == "__main__":
    main()
