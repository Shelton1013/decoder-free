#!/usr/bin/env python3
"""One-click HuggingFace model & VoiceBench downloader for new GPU servers.

Pre-downloads all pretrained weights into local directories so multi-GPU `torchrun` jobs run
100% offline with zero HuggingFace Hub rate-limiting or race conditions:
  1. LLM Backbone (default: Qwen/Qwen3-Omni-30B-A3B-Instruct; auto-strips audio_tower/visual/talker into pure Thinker!)
  2. Vocos-24kHz frozen vocoder (`charactr/vocos-mel-24khz` -> `$DATA_ROOT/vocos_24khz`)
  3. Whisper-large-v3 TTS intelligibility evaluator (`openai/whisper-large-v3` -> `$MODEL_ROOT/whisper-large-v3`)
  4. VoiceBench Spoken QA (`hlt-lab/voicebench` openbookqa -> `$DATA_ROOT/voicebench/openbookqa`)

Usage:
  python3 scripts/download_models.py \
      --model-root /data/models \
      --data-root /data/jepa_duplex_data \
      --llms Qwen/Qwen3-Omni-30B-A3B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from huggingface_hub import snapshot_download

from extract_omni_backbone import extract_omni_thinker


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-download LLM backbones, Vocos-24kHz, Whisper-large-v3 & VoiceBench")
    parser.add_argument("--model-root", type=str, default="/data/models")
    parser.add_argument("--data-root", type=str, default="/data/jepa_duplex_data")
    parser.add_argument(
        "--llms",
        type=str,
        default="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        help="Comma-separated HuggingFace LLM/Omni repo IDs (Omni models auto-export encoder-deleted Thinker!)",
    )
    parser.add_argument(
        "--delete-raw-omni-after-extract",
        action="store_true",
        help="Remove raw Omni download directory after extracting pure encoder-free Thinker to save ~65 GB disk",
    )
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--skip-voicebench", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.model_root, exist_ok=True)
    os.makedirs(args.data_root, exist_ok=True)

    for repo_id in [x.strip() for x in args.llms.split(",") if x.strip()]:
        local_name = repo_id.split("/")[-1]
        dst = os.path.join(args.model_root, local_name)
        print(f"[1/4] Downloading LLM {repo_id} -> {dst} ...", flush=True)
        snapshot_download(repo_id=repo_id, local_dir=dst)
        cfg_p = os.path.join(dst, "config.json")
        if os.path.isfile(cfg_p):
            raw_cfg = json.load(open(cfg_p, "r", encoding="utf-8"))
            if "thinker_config" in raw_cfg or "omni" in str(raw_cfg.get("model_type", "")).lower():
                thinker_dst = os.path.join(args.model_root, f"{local_name}-Thinker-NoEncoder")
                print(
                    f"[1b/4] Detected Qwen-Omni checkpoint! Stripping audio_tower/visual/talker -> {thinker_dst} ...",
                    flush=True,
                )
                extract_omni_thinker(dst, thinker_dst)
                if args.delete_raw_omni_after_extract:
                    import shutil

                    shutil.rmtree(dst, ignore_errors=True)
                    print(f"[1c/4] Removed raw Omni folder {dst} to save disk space.", flush=True)

    vocos_dst = os.path.join(args.data_root, "vocos_24khz")
    print(f"[2/4] Downloading Vocos-24kHz (charactr/vocos-mel-24khz) -> {vocos_dst} ...", flush=True)
    snapshot_download(
        repo_id="charactr/vocos-mel-24khz",
        local_dir=vocos_dst,
        allow_patterns=["config.yaml", "pytorch_model.bin", "*.json", "*.safetensors"],
    )

    if not args.skip_whisper:
        whisper_dst = os.path.join(args.model_root, "whisper-large-v3")
        print(f"[3/4] Downloading Whisper-large-v3 (openai/whisper-large-v3) -> {whisper_dst} ...", flush=True)
        snapshot_download(
            repo_id="openai/whisper-large-v3",
            local_dir=whisper_dst,
            ignore_patterns=["*.msgpack", "*.h5", "flax_model*"],
        )

    if not args.skip_voicebench:
        vb_dst = os.path.join(args.data_root, "voicebench")
        print(f"[4/4] Downloading VoiceBench openbookqa (hlt-lab/voicebench) -> {vb_dst} ...", flush=True)
        try:
            snapshot_download(
                repo_id="hlt-lab/voicebench",
                repo_type="dataset",
                local_dir=vb_dst,
                allow_patterns=["openbookqa/*.parquet", "sd-qa/*.parquet"],
            )
        except Exception as exc:
            print(f"[WARN] Optional VoiceBench download skipped ({exc}).", flush=True)

    # Ensure NLTK Punkt/averaged_perceptron_tagger are cached if g2p_en is installed
    try:
        import nltk  # type: ignore[import-not-found]

        nltk.download("averaged_perceptron_tagger_eng", quiet=True)
        nltk.download("cmudict", quiet=True)
    except Exception:
        pass

    print(f"[DONE] All models ready under {Path(args.model_root).resolve()} and {Path(args.data_root).resolve()}!", flush=True)


if __name__ == "__main__":
    main()
