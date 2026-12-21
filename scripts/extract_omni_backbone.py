#!/usr/bin/env python3
"""Physically strip Audio/Vision Encoders & Talker from Qwen3-Omni / Qwen2.5-Omni into a pure CausalLM.

Why this exists (Mel-LLM principle on Qwen3-Omni / Qwen2.5-Omni):
  `Qwen/Qwen3-Omni-30B-A3B-Instruct` and `Qwen/Qwen2.5-Omni-3B / 7B` contain:
    1. `thinker.audio_tower.*`  (Whisper-style speech encoder -> DELETED 100%)
    2. `thinker.visual.*`       (ViT vision encoder -> DELETED 100%)
    3. `talker.*` / `code2wav.*` (RVQ speech codec talker -> DELETED 100%)
    4. `thinker.model.*` + `thinker.lm_head.*` (Multimodal-pretrained LLM/MoE Decoder -> KEPT 100%)

This script streams `.safetensors` shards one by one (< 4 GB CPU RAM even for 30B-A3B!), deletes
all encoder & talker weights on disk, remaps `thinker.model.* -> model.*` and `thinker.lm_head.* -> lm_head.*`,
and writes a standard standalone `Qwen3MoeForCausalLM` (for Qwen3-Omni) or `Qwen2ForCausalLM`
(for Qwen2.5-Omni) checkpoint ready for `--model-path` in `run_p0_3_qwen_jepa.py` & `run_p0_2_qwen_tts.py`.

Usage:
  python3 scripts/extract_omni_backbone.py \
      --src-model Qwen/Qwen3-Omni-30B-A3B-Instruct \
      --out-dir /data/models/Qwen3-Omni-30B-A3B-Thinker-NoEncoder
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List

from safetensors import safe_open
from safetensors.torch import save_file


_FORBIDDEN_SUBSTRINGS = (
    "audio_tower",
    "audio_embed",
    "multi_modal_projector",
    "visual",
    "vision_tower",
    "talker",
    "code2wav",
    "token2wav",
)

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "generation_config.json",
)


def _convert_omni_config(raw_cfg: Dict[str, object]) -> Dict[str, object]:
    """Extract `thinker_config.text_config` into a standard `AutoModelForCausalLM` config.json."""
    if "thinker_config" in raw_cfg and isinstance(raw_cfg["thinker_config"], dict):
        thinker_cfg = raw_cfg["thinker_config"]
        text_cfg = dict(thinker_cfg.get("text_config", thinker_cfg))  # type: ignore[arg-type]
    elif "text_config" in raw_cfg and isinstance(raw_cfg["text_config"], dict):
        text_cfg = dict(raw_cfg["text_config"])
    else:
        raise ValueError(f"Expected Qwen-Omni config with `thinker_config.text_config`, got keys: {list(raw_cfg.keys())[:15]}")

    orig_mtype = str(text_cfg.get("model_type", "")).lower()
    top_mtype = str(raw_cfg.get("model_type", "")).lower()
    has_moe = int(text_cfg.get("num_experts", 0) or 0) > 1 or "moe" in orig_mtype
    if has_moe or "qwen3" in top_mtype or "qwen3" in orig_mtype:
        if has_moe:
            text_cfg["model_type"] = "qwen3_moe"
            text_cfg["architectures"] = ["Qwen3MoeForCausalLM"]
        else:
            text_cfg["model_type"] = "qwen3"
            text_cfg["architectures"] = ["Qwen3ForCausalLM"]
    else:
        text_cfg["model_type"] = "qwen2"
        text_cfg["architectures"] = ["Qwen2ForCausalLM"]

    # On 1D text + 1D audio sequences, M-RoPE (`temporal == height == width == pos`) is mathematically
    # identical to standard 1D RoPE; strip multimodal `mrope_section` so standard Qwen2/Qwen3Moe loads cleanly.
    rs = text_cfg.get("rope_scaling")
    if isinstance(rs, dict):
        rs_clean = {k: v for k, v in rs.items() if k not in ("mrope_section", "mrope_interleaved", "interleaved")}
        if rs_clean.get("rope_type", rs_clean.get("type")) in ("default", "mrope", None) and "factor" not in rs_clean:
            text_cfg.pop("rope_scaling", None)
        else:
            text_cfg["rope_scaling"] = rs_clean

    text_cfg.setdefault("torch_dtype", raw_cfg.get("torch_dtype", "bfloat16"))
    text_cfg.setdefault("tie_word_embeddings", False)
    return text_cfg


def _remap_key(k: str) -> str | None:
    low = k.lower()
    if any(bad in low for bad in _FORBIDDEN_SUBSTRINGS):
        return None
    for prefix, target in (
        ("thinker.model.language_model.", "model."),
        ("thinker.language_model.model.", "model."),
        ("thinker.language_model.lm_head.", "lm_head."),
        ("thinker.model.", "model."),
        ("thinker.lm_head.", "lm_head."),
        ("language_model.model.", "model."),
        ("language_model.lm_head.", "lm_head."),
        ("model.language_model.", "model."),
    ):
        if k.startswith(prefix):
            return target + k[len(prefix) :]
    if k.startswith(("model.embed_tokens.", "model.layers.", "model.norm.", "lm_head.")):
        return k
    return None


def extract_omni_thinker(src_model: str, out_dir: str, hf_cache: str | None = None) -> Dict[str, object]:
    src_path = Path(src_model)
    if not src_path.is_dir():
        from huggingface_hub import snapshot_download

        print(f"[ExtractOmni] Downloading `{src_model}` from HuggingFace Hub (skipping talker/code2wav if separate)...", flush=True)
        dl_dir = snapshot_download(repo_id=src_model, cache_dir=hf_cache)
        src_path = Path(dl_dir)

    cfg_file = src_path / "config.json"
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Missing config.json in {src_path}")
    raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    out_cfg = _convert_omni_config(raw_cfg)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    shard_files = sorted(glob.glob(str(src_path / "*.safetensors")))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors shards found in {src_path}")

    weight_map: Dict[str, str] = {}
    total_bytes = 0
    kept_tensors = 0
    dropped_tensors = 0
    out_shard_idx = 0
    seen_new_keys = set()

    for sf_in in shard_files:
        tensors_to_save = {}
        with safe_open(sf_in, framework="pt", device="cpu") as f:
            for orig_k in f.keys():
                new_k = _remap_key(orig_k)
                if new_k is None:
                    dropped_tensors += 1
                    continue
                t = f.get_tensor(orig_k)
                tensors_to_save[new_k] = t
                seen_new_keys.add(new_k)
                kept_tensors += 1
                total_bytes += t.numel() * t.element_size()

        if tensors_to_save:
            out_shard_idx += 1
            tmp_name = f"_part_{out_shard_idx:05d}.safetensors"
            save_file(tensors_to_save, str(out_path / tmp_name), metadata={"format": "pt"})
            for nk in tensors_to_save.keys():
                weight_map[nk] = tmp_name

    if kept_tensors == 0 or "model.embed_tokens.weight" not in seen_new_keys:
        raise RuntimeError(f"Extraction failed: kept={kept_tensors}, embed_tokens present={'model.embed_tokens.weight' in seen_new_keys}")

    if "lm_head.weight" not in seen_new_keys:
        out_cfg["tie_word_embeddings"] = True
    else:
        out_cfg["tie_word_embeddings"] = False

    # Rename temporary shards to standard HuggingFace `model-XXXXX-of-YYYYY.safetensors`
    n_out_shards = out_shard_idx
    final_weight_map: Dict[str, str] = {}
    for idx in range(1, n_out_shards + 1):
        old_n = f"_part_{idx:05d}.safetensors"
        new_n = "model.safetensors" if n_out_shards == 1 else f"model-{idx:05d}-of-{n_out_shards:05d}.safetensors"
        os.replace(out_path / old_n, out_path / new_n)
        for k, v in weight_map.items():
            if v == old_n:
                final_weight_map[k] = new_n

    if n_out_shards > 1:
        index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": final_weight_map}
        (out_path / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")

    (out_path / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    for tf in _TOKENIZER_FILES:
        src_tf = src_path / tf
        if src_tf.is_file():
            shutil.copy2(src_tf, out_path / tf)

    # Final safety audit: verify ZERO audio/vision/talker tensors survived
    assert all(not any(b in k.lower() for b in _FORBIDDEN_SUBSTRINGS) for k in final_weight_map.keys())
    summary = {
        "source": str(src_model),
        "out_dir": str(out_path.resolve()),
        "model_type": out_cfg["model_type"],
        "architectures": out_cfg["architectures"],
        "kept_decoder_tensors": kept_tensors,
        "deleted_encoder_talker_tensors": dropped_tensors,
        "out_shards": n_out_shards,
        "size_gb": round(total_bytes / 1e9, 2),
    }
    print(f"[ExtractOmni] SUCCESS -> {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Strip Audio/Vision Encoders & Talker from Qwen3-Omni / Qwen2.5-Omni")
    parser.add_argument(
        "--src-model",
        type=str,
        default="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        help="Local directory or HuggingFace repo ID (e.g. Qwen/Qwen3-Omni-30B-A3B-Instruct or Qwen/Qwen2.5-Omni-3B)",
    )
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--hf-cache", type=str, default=None)
    args = parser.parse_args()
    extract_omni_thinker(args.src_model, args.out_dir, hf_cache=args.hf_cache)


if __name__ == "__main__":
    main()
