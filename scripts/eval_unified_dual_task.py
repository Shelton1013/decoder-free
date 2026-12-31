#!/usr/bin/env python3
"""Evaluate ONE Single Merged Unified Checkpoint on BOTH Tasks (Zero Adapter Switching!):
  - Task A (ASR via Shared 2-Layer MLP + Merged Single-Weight Omni LLM + Frozen LM Head):
      * LibriSpeech test-clean (16k -> 24k Vocos 100-bin)
      * LibriSpeech test-other
      * MUSAN Noisy SNR 5 dB & SNR 0 dB (disjoint eval noise pool)
      * LibriTTS-R 24kHz test-clean ASR
  - Task B (Zero-Shot TTS via THE EXACT SAME Merged Omni LLM + TrueMELLEHead + StopHead + Frozen Vocos):
      * LibriTTS-R test-clean (250-item & [4s, 10s] Whisper-large-v3 WER, hit_max_ticks_rate, rep_4gram_rate)
      * Optional WavLM-base-plus-sv SIM-o / SIM-r & offline UTMOSv2!

Proves 100% single-weight unification: calls `model.merge_for_single_weight_inference()` BEFORE running
either evaluation so `W_final = W_0 + LoRA_ASR + LoRA_2` is literally a plain vanilla Transformer with
ZERO PEFT adapters, ZERO JEPA parameters, and ZERO CTC parameters!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from jepa_duplex.config import AudioConfig
from jepa_duplex.data_p0 import (
    MusanNoisePool,
    P0ASRDataset,
    collate_p0_asr,
    load_jsonl_manifest,
    load_librispeech_manifest,
    normalize_english_text,
)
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
from jepa_duplex.qwen_p0_tts import QwenCodecFreeTTSModel, QwenTTSConfig


def compute_wer_list(refs: List[str], hyps: List[str]) -> float:
    norm_refs = [normalize_english_text(r) for r in refs]
    norm_hyps = [normalize_english_text(h) for h in hyps]
    import jiwer

    return float(jiwer.wer(norm_refs, norm_hyps))


@torch.no_grad()
def eval_asr_on_unified_model(
    model: QwenCodecFreeTTSModel,
    dataset: P0ASRDataset,
    batch_size: int,
    device: torch.device,
    dist_info: DistInfo,
    max_samples: Optional[int] = None,
) -> Dict[str, object]:
    model.eval()
    total_n = min(len(dataset), max_samples) if max_samples is not None else len(dataset)
    indices = list(range(total_n))
    rank_indices = indices[dist_info.rank :: dist_info.world_size] if dist_info.distributed else indices
    sub_ds = torch.utils.data.Subset(dataset, rank_indices)
    loader = DataLoader(sub_ds, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_p0_asr)

    tick_hz = 24000.0 / (256.0 * float(model.cfg.patch_frames))
    local_triples = []
    t0 = time.perf_counter()
    offset = 0
    for batch in loader:
        user_mel = batch["user_mel"].to(device, non_blocking=True)
        audio_lens = batch["audio_lens"].to(device, non_blocking=True)
        max_sec = float(audio_lens.max().item()) / max(tick_hz, 1.0)
        max_tok = min(96, max(32, int(math.ceil(max_sec * 7.0)) + 24))
        preds = model.generate_asr_text(user_mel, audio_lens, max_new_tokens=max_tok)
        for j, pred in enumerate(preds):
            g_idx = rank_indices[offset + j]
            local_triples.append((g_idx, batch["texts"][j], pred))
        offset += len(preds)

    if dist_info.distributed:
        all_triples = gather_list_across_ranks(local_triples, dist_info)
        all_triples.sort(key=lambda x: x[0])
    else:
        all_triples = local_triples

    refs = [t[1] for t in all_triples]
    hyps = [t[2] for t in all_triples]
    wer = round(compute_wer_list(refs, hyps) * 100.0, 2)
    return {
        "wer": wer,
        "n": len(refs),
        "sec": round(time.perf_counter() - t0, 1),
        "samples": [{"ref": refs[i], "hyp": normalize_english_text(hyps[i])} for i in range(min(3, len(refs)))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-Merged-Checkpoint Dual-Task (ASR + Zero-Shot TTS) Evaluator")
    parser.add_argument("--run-dir", type=str, required=True, help="Stage-B Unified Dual-Task output directory")
    parser.add_argument("--ckpt-name", type=str, default="best_tts.pt")
    parser.add_argument("--data-root", type=str, default="/home/pxieaf/home2/jepa_duplex_data")
    parser.add_argument("--vocos-dir", type=str, default="/home/pxieaf/home2/jepa_duplex_data/vocos_24khz")
    parser.add_argument("--whisper-dir", type=str, default="/home/pxieaf/home2/hf_cache/hub/models--openai--whisper-large-v3/snapshots")
    parser.add_argument("--tts-eval-samples", type=int, default=250)
    parser.add_argument("--asr-max-samples", type=int, default=0, help="0 = full LibriSpeech test splits")
    parser.add_argument("--asr-batch-size", type=int, default=24)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    dist_info = init_distributed()
    try:
        with open(os.path.join(args.run_dir, "config.json"), "r", encoding="utf-8") as f:
            rcfg = json.load(f)
        horizons_tuple = tuple(int(x.strip()) for x in str(rcfg.get("jepa_horizons", "0,1,2,4,8")).split(",") if x.strip())
        cfg = QwenTTSConfig(
            model_path=rcfg["model_path"],
            patch_frames=int(rcfg.get("patch_frames", 4)),
            head_type=rcfg.get("head_type", "melle"),
            lora_rank=int(rcfg.get("lora_rank", 64)),
            lora_alpha=int(rcfg.get("lora_alpha", 128)),
            prompt_order=rcfg.get("prompt_order", "melle_icl"),
            sys_proj_type=rcfg.get("sys_proj_type", "mlp2"),
            use_g2p=bool(rcfg.get("use_g2p", True)),
            stop_tail_ticks=int(rcfg.get("stop_tail_ticks", 2)),
            prenet_layers=3 if rcfg.get("head_type", "melle") == "melle" else 2,
            prenet_dropout=float(rcfg.get("prenet_dropout", 0.0)),
            melle_dropout=float(rcfg.get("melle_dropout", 0.5)),
            ar_input_mode=rcfg.get("ar_input_mode", "haar_coarse"),
            enable_ctc=False,
            enable_jepa=False,
            jepa_horizons=horizons_tuple,
            init_asr_lora_ckpt=rcfg.get("init_asr_lora_ckpt", ""),
            merge_asr_lora_init=bool(rcfg.get("merge_asr_lora_init", False)),
            merge_asr_lora_alpha=int(rcfg.get("merge_asr_lora_alpha", 0)),
            asr_loss_verbatim=bool(rcfg.get("asr_loss_verbatim", True)),
        )
        device = dist_info.device
        model = QwenCodecFreeTTSModel(cfg).to(device)
        ckpt_path = os.path.join(args.run_dir, args.ckpt_name)
        sd = torch.load(ckpt_path, map_location="cpu")
        weights = sd["weights"] if isinstance(sd, dict) and "weights" in sd else sd
        model.load_state_dict(weights, strict=False)

        # Fuse Stage-B LoRA_2 permanently into base_llm (`W_final = W_0 + LoRA_ASR + LoRA_2`)!
        model.merge_for_single_weight_inference()
        has_any_lora = any("lora_" in n for n, _ in model.named_parameters())
        assert not has_any_lora, "Expected ZERO PEFT LoRA parameters remaining after merge_for_single_weight_inference()!"
        if dist_info.is_main:
            print(
                f"[Unified-DualTask-Eval] Merged W_final = W_0 + LoRA_ASR + LoRA_2 into ONE pure Transformer (remaining_lora_params=0) from {ckpt_path}",
                flush=True,
            )

        libritts_root = os.path.join(args.data_root, "libritts_r")
        mvn = fit_or_load_vocos_mvn(
            os.path.join(libritts_root, "mvn_libritts_r_vocos100.npz"),
            load_libritts_r_manifest(libritts_root, "test-clean"),
            args.vocos_dir,
        )

        # 1. Task A: ASR Benchmarks on THE Merged Model
        audio_cfg = AudioConfig.from_preset("vocos24k_43ms")
        libri_root = os.path.join(args.data_root, "librispeech")
        musan_eval = MusanNoisePool(os.path.join(args.data_root, "musan"), target_sr=24_000, split="eval")
        cap = args.asr_max_samples if args.asr_max_samples > 0 else None

        tc_items = load_librispeech_manifest(libri_root, "test-clean")
        to_items = load_librispeech_manifest(libri_root, "test-other")
        lt_tc_items = load_jsonl_manifest(os.path.join(libritts_root, "manifest_test-clean.jsonl"), strip_text=False)

        asr_results = {
            "librispeech_test_clean": eval_asr_on_unified_model(
                model, P0ASRDataset(tc_items, mvn=mvn, cfg=audio_cfg, p_noise=0.0, vocos_dir=args.vocos_dir),
                args.asr_batch_size, device, dist_info, cap,
            ),
            "librispeech_test_other": eval_asr_on_unified_model(
                model, P0ASRDataset(to_items, mvn=mvn, cfg=audio_cfg, p_noise=0.0, vocos_dir=args.vocos_dir),
                args.asr_batch_size, device, dist_info, cap,
            ),
            "librispeech_noisy_5db": eval_asr_on_unified_model(
                model, P0ASRDataset(tc_items, mvn=mvn, cfg=audio_cfg, noise_pool=musan_eval, fixed_eval_snr_db=5.0, vocos_dir=args.vocos_dir),
                args.asr_batch_size, device, dist_info, cap,
            ),
            "librispeech_noisy_0db": eval_asr_on_unified_model(
                model, P0ASRDataset(tc_items, mvn=mvn, cfg=audio_cfg, noise_pool=musan_eval, fixed_eval_snr_db=0.0, vocos_dir=args.vocos_dir),
                args.asr_batch_size, device, dist_info, cap,
            ),
            "libritts_r_24k_test_clean": eval_asr_on_unified_model(
                model, P0ASRDataset(lt_tc_items, mvn=mvn, cfg=audio_cfg, p_noise=0.0, vocos_dir=args.vocos_dir),
                args.asr_batch_size, device, dist_info, cap or 500,
            ),
        }

        # 2. Task B: Zero-Shot TTS Benchmark on THE EXACT SAME In-Memory Merged Model!
        from run_p0_2_qwen_tts import WhisperEvaluator, evaluate_tts

        vocos = VocosMelHelper(args.vocos_dir, device=device, patch_frames=cfg.patch_frames)
        whisper_snap = args.whisper_dir
        if not os.path.isfile(os.path.join(whisper_snap, "config.json")):
            snaps = sorted(p for p in Path(whisper_snap).iterdir() if p.is_dir() and (p / "config.json").is_file())
            whisper_snap = str(snaps[0])
        whisper_eval = WhisperEvaluator(whisper_snap, device=device)

        max_eval_ticks = max(120, int(round(20.5 * 24_000 / (256 * cfg.patch_frames))))
        tts_test_ds = P0TTSDataset(
            load_libritts_r_manifest(libritts_root, "test-clean"),
            args.vocos_dir,
            mvn,
            max_target_ticks=max_eval_ticks,
            deterministic_eval=True,
            patch_frames=cfg.patch_frames,
            full_ref_utterance=(cfg.prompt_order == "melle_icl"),
        )
        tts_results = evaluate_tts(
            model,
            tts_test_ds,
            vocos,
            mvn,
            device,
            out_wav_dir=os.path.join(args.run_dir, "samples", "unified_dual_task_eval"),
            n_samples=args.tts_eval_samples,
            step_list=(1,),
            stop_threshold=float(rcfg.get("stop_threshold", 0.5)),
            whisper_eval=whisper_eval,
            dist_info=dist_info,
        )

        dist_barrier(dist_info)
        if dist_info.is_main:
            summary = {
                "single_merged_checkpoint": ckpt_path,
                "remaining_peft_lora_params": 0,
                "task_A_asr": asr_results,
                "task_B_zero_shot_tts": tts_results,
            }
            out_p = args.out_json.strip() or os.path.join(args.run_dir, "unified_dual_task_summary.json")
            with open(out_p, "w", encoding="utf-8") as wf:
                json.dump(summary, wf, indent=2)
            print(json.dumps({"type": "unified_dual_task_summary", **summary}), flush=True)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
