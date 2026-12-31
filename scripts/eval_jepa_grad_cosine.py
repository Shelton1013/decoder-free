#!/usr/bin/env python3
"""Measure per-layer gradient cosine similarity between L_task and L_JEPA.

Computes for every Transformer layer l in 0..N-1:
    cos(theta_l) = <grad_{theta_l} L_task, grad_{theta_l} L_JEPA> / (||g_task|| * ||g_jepa||)
    ratio_l      = ||grad_{theta_l} L_JEPA|| / (||grad_{theta_l} L_task|| + eps)

Directly tests whether Arm B (mlp), Arm C (upper_llm), Arm D (mid_linear), or
Arm E (upper_mlp) produces gradient synergy (>0), orthogonality (~0), or
gradient conflict (<0) across shallow-mid vs upper LLM layers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from jepa_duplex.config import AudioConfig
from jepa_duplex.data_p0 import (
    MusanNoisePool,
    P0ASRDataset,
    collate_p0_asr,
    fit_or_load_librispeech_mvn,
    load_librispeech_manifest,
)
from jepa_duplex.data_p0_tts import (
    P0TTSDataset,
    collate_p0_tts,
    fit_or_load_vocos_mvn,
    load_libritts_r_manifest,
)
from jepa_duplex.qwen_p0_asr import QwenEncoderFreeModel, QwenP0Config
from jepa_duplex.qwen_p0_tts import QwenCodecFreeTTSModel, QwenTTSConfig


def _flatten_grads(params: List[torch.nn.Parameter], grads: tuple) -> torch.Tensor:
    parts = []
    for p, g in zip(params, grads):
        if g is None:
            parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            parts.append(g.detach().float().reshape(-1))
    return torch.cat(parts) if parts else torch.zeros(1)


def measure_layer_grad_cosine(
    model: torch.nn.Module,
    inner_layers: torch.nn.ModuleList,
    loss_task: torch.Tensor,
    loss_jepa: torch.Tensor,
) -> List[Dict[str, float]]:
    """Compute exact per-layer cosine similarity & norm ratio between two scalar losses."""
    layer_params: List[List[torch.nn.Parameter]] = []
    flat_params: List[torch.nn.Parameter] = []
    offsets: List[int] = [0]
    for layer in inner_layers:
        ps = [p for p in layer.parameters() if p.requires_grad]
        layer_params.append(ps)
        flat_params.extend(ps)
        offsets.append(len(flat_params))

    g_task_all = torch.autograd.grad(loss_task, flat_params, retain_graph=True, allow_unused=True)
    g_jepa_all = torch.autograd.grad(loss_jepa, flat_params, retain_graph=False, allow_unused=True)

    rows: List[Dict[str, float]] = []
    for l_idx, ps in enumerate(layer_params):
        st, ed = offsets[l_idx], offsets[l_idx + 1]
        vt = _flatten_grads(ps, g_task_all[st:ed])
        vj = _flatten_grads(ps, g_jepa_all[st:ed])
        nt = float(vt.norm().item())
        nj = float(vj.norm().item())
        cos = float(torch.dot(vt, vj).item() / (nt * nj)) if (nt > 1e-12 and nj > 1e-12) else 0.0
        rows.append(
            {
                "layer": l_idx,
                "cos": cos,
                "norm_task": nt,
                "norm_jepa": nj,
                "ratio_jepa_to_task": nj / max(nt, 1e-12),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-layer gradient cosine similarity probe (L_task vs L_JEPA)")
    parser.add_argument("--task", choices=["asr", "tts"], required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--ckpt", type=str, default="", help="Optional inference checkpoint to load before probing")
    parser.add_argument(
        "--jepa-predictor-mode",
        choices=["mlp", "upper_llm", "mid_linear", "upper_mlp"],
        required=True,
    )
    parser.add_argument("--jepa-layer", type=int, default=-1)
    parser.add_argument("--data-root", type=str, default="/home/pxieaf/home2/jepa_duplex_data")
    parser.add_argument("--vocos-dir", type=str, default="/home/pxieaf/home2/jepa_duplex_data/vocos_24khz")
    parser.add_argument("--p-noise", type=float, default=0.5, help="ASR MUSAN noise probability during probing")
    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.task == "asr":
        audio_cfg = AudioConfig()
        libri_root = os.path.join(args.data_root, "librispeech")
        dev_items = load_librispeech_manifest(libri_root, "dev-clean")
        mvn = fit_or_load_librispeech_mvn(os.path.join(args.data_root, "mvn_librispeech_100.npz"), dev_items, cfg=audio_cfg)
        noise_pool = MusanNoisePool(os.path.join(args.data_root, "musan"), target_sr=audio_cfg.sample_rate)
        ds = P0ASRDataset(dev_items[: args.num_batches * args.batch_size], mvn=mvn, cfg=audio_cfg, noise_pool=noise_pool, p_noise=args.p_noise)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_p0_asr)
        cfg = QwenP0Config(
            model_path=args.model_path,
            audio=audio_cfg,
            aux_mode="jepa",
            jepa_predictor_mode=args.jepa_predictor_mode,
            jepa_layer=args.jepa_layer,
            lambda_aux=1.0,
        )
        model = QwenEncoderFreeModel(cfg).to(device)
        if args.ckpt:
            model.load_inference_state_dict(torch.load(args.ckpt, map_location=device))
            model.update_jepa_ema(decay=0.0)
        jepa_layer = model.jepa_layer
    else:
        tts_root = os.path.join(args.data_root, "libritts_r") if os.path.isdir(os.path.join(args.data_root, "libritts_r")) else args.data_root
        dev_items = load_libritts_r_manifest(tts_root, "dev-clean")
        mvn = fit_or_load_vocos_mvn(os.path.join(tts_root, "mvn_libritts_r_vocos100.npz"), dev_items, args.vocos_dir)
        ds = P0TTSDataset(dev_items[: args.num_batches * args.batch_size], args.vocos_dir, mvn, patch_frames=2, full_ref_utterance=True, deterministic_eval=True)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_p0_tts)
        cfg = QwenTTSConfig(
            model_path=args.model_path,
            head_type="melle",
            patch_frames=2,
            prompt_order="melle_icl",
            prenet_dropout=0.5,
            enable_jepa=True,
            jepa_predictor_mode=args.jepa_predictor_mode,
            jepa_layer=args.jepa_layer,
            jepa_horizons=(0, 2, 4, 8, 12),
            lambda_jepa=1.0,
        )
        model = QwenCodecFreeTTSModel(cfg).to(device)
        if args.ckpt:
            model.load_state_dict(torch.load(args.ckpt, map_location=device), strict=False)
            model.update_jepa_ema(decay=0.0)
        jepa_layer = model.jepa_layer

    model.train()
    inner_layers = model._inner_transformer().layers
    n_layers = len(inner_layers)
    layer_params = [[p for p in layer.parameters() if p.requires_grad] for layer in inner_layers]
    flat_params = [p for ps in layer_params for p in ps]
    offsets = [0]
    for ps in layer_params:
        offsets.append(offsets[-1] + len(ps))

    cache: Dict[str, torch.Tensor] = {}

    def _save_pred(_m: torch.nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        cache["pred"] = out

    assert model.jepa_predictor is not None
    handle = model.jepa_predictor.register_forward_hook(_save_pred)
    agg = {l: {"cos": [], "norm_task": [], "norm_jepa": [], "ratio": []} for l in range(n_layers)}

    try:
        for b_idx, batch in enumerate(loader):
            if b_idx >= args.num_batches:
                break
            cache.clear()
            if args.task == "asr":
                out = model.forward_train(
                    user_mel=batch["user_mel"].to(device),
                    clean_mel=batch["clean_mel"].to(device),
                    audio_lens=batch["audio_lens"].to(device),
                    audio_valid_mask=batch["audio_valid_mask"].to(device),
                    texts=batch["texts"],
                    aux_weight_scale=1.0,
                )
            else:
                out = model.forward_train(
                    texts=batch["texts"],
                    ref_mel=batch["ref_mel"].to(device),
                    ref_lens=batch["ref_lens"].to(device),
                    target_mel=batch["target_mel"].to(device),
                    target_lens=batch["target_lens"].to(device),
                    target_valid_mask=batch["target_valid_mask"].to(device),
                    target_truncated=batch["target_truncated"].to(device),
                    ref_texts=batch.get("ref_texts"),
                    ref_truncated=batch["ref_truncated"].to(device) if "ref_truncated" in batch else None,
                    jepa_weight_scale=1.0,
                )
            # Single-forward exact VJP separation (immune to dropout / stochasticity!)
            pred = cache["pred"]
            loss_total = out["loss_total"]
            g_pred = torch.autograd.grad(loss_total, pred, retain_graph=True)[0]
            gj_all = torch.autograd.grad(pred, flat_params, grad_outputs=g_pred, retain_graph=True, allow_unused=True)
            gtot_all = torch.autograd.grad(loss_total, flat_params, allow_unused=True)
            for l_idx, ps in enumerate(layer_params):
                st, ed = offsets[l_idx], offsets[l_idx + 1]
                vj = _flatten_grads(ps, gj_all[st:ed])
                vtot = _flatten_grads(ps, gtot_all[st:ed])
                vt = vtot - vj
                nt, nj = float(vt.norm().item()), float(vj.norm().item())
                cos = float(torch.dot(vt, vj).item() / (nt * nj)) if (nt > 1e-12 and nj > 1e-12) else 0.0
                agg[l_idx]["cos"].append(cos)
                agg[l_idx]["norm_task"].append(nt)
                agg[l_idx]["norm_jepa"].append(nj)
                agg[l_idx]["ratio"].append(nj / max(nt, 1e-12))
    finally:
        handle.remove()

    per_layer = []
    for l_idx in range(n_layers):
        per_layer.append(
            {
                "layer": l_idx,
                "zone": "shallow_mid" if l_idx < jepa_layer else "upper",
                "mean_cos": round(float(np.mean(agg[l_idx]["cos"])), 5),
                "mean_norm_task": round(float(np.mean(agg[l_idx]["norm_task"])), 5),
                "mean_norm_jepa": round(float(np.mean(agg[l_idx]["norm_jepa"])), 5),
                "mean_ratio": round(float(np.mean(agg[l_idx]["ratio"])), 5),
            }
        )
    sh_cos = float(np.mean([r["mean_cos"] for r in per_layer if r["zone"] == "shallow_mid"]))
    up_cos = float(np.mean([r["mean_cos"] for r in per_layer if r["zone"] == "upper"]))
    summary = {
        "task": args.task,
        "jepa_predictor_mode": args.jepa_predictor_mode,
        "jepa_layer": jepa_layer,
        "ckpt": args.ckpt,
        "mean_cos_shallow_mid": round(sh_cos, 5),
        "mean_cos_upper": round(up_cos, 5),
        "per_layer": per_layer,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
