#!/usr/bin/env python3
"""Standalone Personal Zero-Shot Codec-Free TTS Synthesis Script.

Synthesizes 24 kHz target speech from any trained `best_tts.pt` (or `last_tts.pt`) checkpoint
given a reference speaker audio clip, its reference transcript, and target text(s) to speak,
so you can directly listen to audio quality, timbre similarity, and prosody.

Automatically infers architecture hyperparameters (`head_type`, `patch_frames`, `lora_rank`,
`lora_alpha`, `use_g2p`, `ar_input_mode`, `prompt_order`, `model_path`, `vocos_dir`, `mvn_path`)
from the sibling `config.json` next to `--ckpt` (all overridable via CLI flags).

Usage Examples:
  # 1. Single-GPU synthesis (works directly on 1x H200 / A100-80G for 30B-A3B, or any GPU for 3B/7B):
  PYTHONPATH=src python3 scripts/infer_custom_tts.py \
    --ckpt runs/b_veomni_omni30b_tts585h/t3_585h_antidrift_midjepa/best_tts.pt \
    --ref-audio /path/to/reference_speaker.wav \
    --ref-text "She opened the window and looked out across the quiet garden." \
    --text "In zero-shot speech synthesis, continuous latent prediction removes discrete codec artifacts." \
    --out-wav ./demo_outputs/cloned_t3.wav

  # 2. Batch synthesis of multiple target sentences from a text file (1 model load):
  PYTHONPATH=src python3 scripts/infer_custom_tts.py \
    --ckpt runs/b_veomni_omni30b_tts585h/t3_585h_antidrift_midjepa/best_tts.pt \
    --ref-audio /path/to/reference_speaker.wav \
    --ref-text "She opened the window and looked out across the quiet garden." \
    --text-file ./my_test_sentences.txt \
    --out-dir ./demo_outputs/batch_t3
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
if (REPO_ROOT / ".pydeps").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pydeps"))

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist

from jepa_duplex.causal_mel import PerBinMVN
from jepa_duplex.data_p0 import normalize_english_text, resample_to_24k
from jepa_duplex.data_p0_tts import (
    VocosMelHelper,
    fit_or_load_vocos_mvn,
    load_libritts_r_manifest,
    read_tts_audio_segment,
)
from jepa_duplex.dist_utils import DistInfo, cleanup_distributed, dist_barrier, init_distributed
from jepa_duplex.qwen_p0_tts import QwenCodecFreeTTSModel, QwenTTSConfig, TrueMELLEHead
from jepa_duplex.veomni_accel import (
    PatchAutoModelAttnContext,
    VeOmniAccelerator,
    add_veomni_cli_args,
    apply_liger_kernels_for_model,
    load_veomni_yaml_overrides,
    resolve_best_attn_implementation,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def trim_trailing_silence_24k(wav_24k: np.ndarray, rms_thresh: float = 0.001, min_tail_sec: float = 0.35) -> np.ndarray:
    """Trim trailing digital silence (<-60 dB for >= 0.35s) while keeping natural breath decay."""
    sr = 24_000
    win = int(0.05 * sr)
    n_win = len(wav_24k) // win
    if n_win < 8:
        return wav_24k
    reshaped = wav_24k[: n_win * win].reshape(n_win, win)
    w_rms = np.sqrt(np.mean(reshaped * reshaped, axis=1))
    active = np.nonzero(w_rms >= rms_thresh)[0]
    if len(active) == 0:
        return wav_24k[: win * 4]
    last_act = int(active[-1])
    tail_silent_wins = (n_win - 1) - last_act
    if tail_silent_wins * 0.05 < min_tail_sec:
        return wav_24k
    keep_samples = min(len(wav_24k), (last_act + 4) * win)
    return wav_24k[:keep_samples]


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
    max_ticks: int,
    min_ticks: int,
    stop_threshold: float,
    temp: float,
    ref_text: str,
    dist_info: Optional[DistInfo],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Step-synchronized AR fallback when sharded across multiple GPUs via FSDP2."""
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
            m_k = model.speech_head.sample(h_k, lookback_mel=prev_lb, n_steps=1, temp=temp)
        else:
            m_k = model.speech_head.sample(h_k, n_steps=1, temp=temp)
        m_k = m_k.clamp(-5.0, 5.0)

        if stopped_at is None:
            generated.append(m_k[0])
            p_stop = float(torch.sigmoid(model.stop_head(h_k)[0, 0]).item())
            if (k + 1 >= min_ticks and p_stop >= stop_threshold) or (k + 1 >= max_ticks):
                stopped_at = k + 1
            tick_times_ms.append((time.perf_counter() - t0) * 1000.0)

        still_running = 0 if stopped_at is not None else 1
        if _sync_int_max(still_running, dist_info) == 0:
            break

        m_k_ar = model._prepare_ar_feedback_mel(m_k)
        prev_lb = m_k_ar[:, -lb_n:, :]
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

    return mel_seq, {
        "gen_ticks": len(generated),
        "median_tick_ms": round(sorted(tick_times_ms)[len(tick_times_ms) // 2], 2) if tick_times_ms else 0.0,
        "seam_jump_ratio": round(jump_ratio, 3),
    }


def resolve_mvn(args: argparse.Namespace, ckpt_cfg_dict: Dict[str, object], vocos_dir: str) -> PerBinMVN:
    candidates: List[str] = []
    if args.mvn_path.strip():
        candidates.append(args.mvn_path.strip())
    cfg_mvn = str(ckpt_cfg_dict.get("mvn_path", "")).strip()
    if cfg_mvn:
        candidates.append(cfg_mvn)

    ckpt_dir = Path(os.path.abspath(args.ckpt)).parent
    for d in (ckpt_dir, ckpt_dir.parent):
        for name in ("mvn_libriheavy_vocos100.npz", "mvn_libritts_r_vocos100.npz", "mvn_vocos100.npz"):
            candidates.append(str(d / name))

    data_root = args.data_root.strip() or str(ckpt_cfg_dict.get("data_root", "")).strip()
    if data_root:
        candidates.append(os.path.join(data_root, "mvn_libritts_r_vocos100.npz"))
        candidates.append(os.path.join(data_root, "libritts_r", "mvn_libritts_r_vocos100.npz"))

    for c in candidates:
        if c and os.path.isfile(c):
            mvn = PerBinMVN.load(c)
            return PerBinMVN(mean=mvn.mean, std=np.maximum(mvn.std, 0.25).astype(np.float32))

    if data_root and os.path.isdir(data_root):
        for split in ("dev-clean", "test-clean"):
            try:
                items = load_libritts_r_manifest(data_root, split)
                out_mvn = os.path.join(data_root, "mvn_libritts_r_vocos100.npz")
                return fit_or_load_vocos_mvn(out_mvn, items, vocos_dir)
            except Exception:
                continue

    raise FileNotFoundError(
        "Could not locate 100-bin Vocos MVN stats (`mvn_libritts_r_vocos100.npz`). "
        "Please pass `--mvn-path /path/to/mvn_libritts_r_vocos100.npz` (or `--data-root /path/to/libritts_r`)."
    )


def resolve_ref_text(ref_audio: str, ref_text_arg: str) -> str:
    txt = ref_text_arg.strip()
    if txt and os.path.isfile(txt):
        return Path(txt).read_text(encoding="utf-8").strip()
    if txt:
        return txt
    # Auto-discover LibriTTS-R sidecar `.normalized.txt` / `.txt` if omitted
    ap = Path(ref_audio)
    for cand in (ap.with_name(f"{ap.stem}.normalized.txt"), ap.with_suffix(".txt"), ap.with_name(f"{ap.stem}.original.txt")):
        if cand.is_file():
            found = cand.read_text(encoding="utf-8").strip()
            if found:
                print(f"[Infer-TTS] Auto-loaded reference transcript from sidecar {cand}: {found!r}", flush=True)
                return found
    return ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone Zero-Shot Custom TTS Synthesis (`best_tts.pt` -> `.wav`)")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained best_tts.pt (or last_tts.pt)")
    parser.add_argument("--ref-audio", type=str, required=True, help="Reference speaker audio (.wav / .flac)")
    parser.add_argument("--ref-text", type=str, default="", help="Transcript spoken in --ref-audio (or path to .txt)")
    parser.add_argument("--text", "--target-text", dest="text", type=str, default="", help="Target sentence to synthesize")
    parser.add_argument("--text-file", type=str, default="", help="Optional .txt file (one target sentence per line) for batch synthesis")
    parser.add_argument("--out-wav", type=str, default="./custom_tts_out.wav", help="Output 24 kHz .wav path (for single --text)")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory when synthesizing multiple lines via --text-file")

    # Optional path overrides (auto-inferred from sibling config.json if omitted)
    parser.add_argument("--model-path", type=str, default="", help="Path to Thinker-NoEncoder base LLM (auto-read from config.json if omitted)")
    parser.add_argument("--vocos-dir", type=str, default="", help="Path to vocos_24khz directory (auto-read from config.json if omitted)")
    parser.add_argument("--mvn-path", type=str, default="", help="Path to 100-bin Vocos MVN .npz (auto-detected if omitted)")
    parser.add_argument("--data-root", type=str, default="", help="Optional fallback LibriTTS-R directory for MVN lookup")
    parser.add_argument("--init-asr-lora-ckpt", type=str, default="", help="Override Stage-A ASR LoRA path if checkpoint used Mode-2 --merge-asr-lora-init")
    parser.add_argument("--whisper-dir", type=str, default="", help="Optional local whisper-large-v3 path to verify synthesized intelligibility")

    # Reference audio & decoding controls
    parser.add_argument("--ref-start-sec", type=float, default=0.0, help="Optional start offset (s) in --ref-audio")
    parser.add_argument("--ref-dur-sec", type=float, default=0.0, help="Optional duration (s) to slice from --ref-audio (0 = full clip)")
    parser.add_argument("--max-ref-sec", type=float, default=6.0, help="Cap reference prompt duration in seconds (default 6.0s)")
    parser.add_argument("--temp", type=float, default=0.8, help="Sampling temperature (0.8 standard; 0.0 deterministic mean)")
    parser.add_argument("--stop-threshold", type=float, default=0.5, help="StopHead probability threshold (default 0.5)")
    parser.add_argument("--max-sec", type=float, default=20.0, help="Hard maximum generated audio duration in seconds")
    parser.add_argument("--no-trim-silence", action="store_true", help="Disable automatic trimming of trailing <-60dB digital silence")
    parser.add_argument("--device", type=str, default="", help="Device for single-process mode (e.g. cuda:0)")
    parser.add_argument("--seed", type=int, default=42)
    add_veomni_cli_args(parser)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.text.strip() and not args.text_file.strip():
        parser.error("Please provide either `--text \"...\"` or `--text-file /path/to/sentences.txt`.")
    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    if not os.path.isfile(args.ref_audio):
        raise FileNotFoundError(f"Reference audio not found: {args.ref_audio}")

    vo_cfg = load_veomni_yaml_overrides(args, parser)
    is_torchrun = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    dist_info = init_distributed() if is_torchrun else None

    try:
        _run_infer(args, vo_cfg, dist_info)
    finally:
        if dist_info is not None:
            cleanup_distributed()


def _run_infer(args: argparse.Namespace, vo_cfg, dist_info: Optional[DistInfo]) -> None:
    is_main = True if dist_info is None else dist_info.is_main
    rank = 0 if dist_info is None else dist_info.rank
    set_seed(args.seed + rank)

    if dist_info is not None:
        device = dist_info.device
    elif args.device.strip():
        device = torch.device(args.device.strip())
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cfg_json_p = Path(os.path.abspath(args.ckpt)).parent / "config.json"
    d: Dict[str, object] = {}
    if cfg_json_p.is_file():
        with open(cfg_json_p, "r", encoding="utf-8") as f:
            d = json.load(f)

    model_path = args.model_path.strip() or str(d.get("model_path", "")).strip()
    if not model_path or not os.path.isdir(model_path):
        raise FileNotFoundError(
            f"Base Thinker-NoEncoder model directory not found ({model_path!r}). Please pass `--model-path /path/to/Thinker-NoEncoder`."
        )
    vocos_dir = args.vocos_dir.strip() or str(d.get("vocos_dir", "")).strip()
    if not vocos_dir or not os.path.isdir(vocos_dir):
        raise FileNotFoundError(
            f"Vocos-24kHz directory not found ({vocos_dir!r}). Please pass `--vocos-dir /path/to/vocos_24khz`."
        )

    mvn = resolve_mvn(args, d, vocos_dir)

    head_type = str(d.get("head_type", "melle"))
    pf = int(d.get("patch_frames", 4))
    lora_rank = int(d.get("lora_rank", 128))
    lora_alpha = int(d.get("lora_alpha", 256))
    use_g2p = bool(d.get("use_g2p", True))
    ar_input_mode = str(d.get("ar_input_mode", "haar_coarse"))
    sys_proj_type = str(d.get("sys_proj_type", "mlp2"))
    prompt_order = str(d.get("prompt_order", "melle_icl"))
    merge_asr_init = bool(d.get("merge_asr_lora_init", False))
    init_asr_ckpt = args.init_asr_lora_ckpt.strip() or str(d.get("init_asr_lora_ckpt", "")).strip()
    if merge_asr_init and init_asr_ckpt and not os.path.isfile(init_asr_ckpt):
        raise FileNotFoundError(
            f"Checkpoint was trained with Mode-2 (`merge_asr_lora_init=True`), requiring Stage-A ASR LoRA `{init_asr_ckpt}`. "
            f"Pass `--init-asr-lora-ckpt /path/to/best_inference.pt`."
        )

    tts_cfg = QwenTTSConfig(
        model_path=model_path,
        patch_frames=pf,
        head_type=head_type,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        sys_proj_type=sys_proj_type,
        use_g2p=use_g2p,
        prompt_order=prompt_order,
        prenet_layers=3 if head_type == "melle" else 2,
        prenet_dropout=float(d.get("prenet_dropout", 0.0)),
        ar_input_mode=ar_input_mode,
        enable_jepa=False,  # Training-only Mid-JEPA adds +0 inference parameters and +0 ms latency
        init_asr_lora_ckpt=init_asr_ckpt if merge_asr_init else "",
        merge_asr_lora_init=merge_asr_init,
        merge_asr_lora_alpha=int(d.get("merge_asr_lora_alpha", 0)),
        asr_loss_verbatim=bool(d.get("asr_loss_verbatim", False)),
    )

    ref_text = resolve_ref_text(args.ref_audio, args.ref_text)
    if prompt_order == "melle_icl" and not ref_text and is_main:
        print(
            "[WARN] `prompt_order=melle_icl` works best when `--ref-text` matches `--ref-audio`! "
            "Proceeding with empty reference text.",
            flush=True,
        )

    target_texts: List[str] = []
    if args.text.strip():
        target_texts.append(args.text.strip())
    if args.text_file.strip():
        with open(args.text_file.strip(), "r", encoding="utf-8") as tf:
            for line in tf:
                s = line.strip()
                if s and not s.startswith("#"):
                    target_texts.append(s)
    if not target_texts:
        raise ValueError("Found 0 non-empty target sentences to synthesize.")

    attn_used = resolve_best_attn_implementation(vo_cfg.attn_implementation)
    apply_liger_kernels_for_model(model_path, enabled=vo_cfg.enable_liger_kernel)

    if is_main:
        print(
            f"[Infer-TTS] Loading base={model_path}\n"
            f"            ckpt={args.ckpt} (head={head_type}, pf={pf}, g2p={use_g2p}, ar={ar_input_mode}, r={lora_rank})",
            flush=True,
        )

    accel: Optional[VeOmniAccelerator] = VeOmniAccelerator(vo_cfg, dist_info) if dist_info is not None else None
    with PatchAutoModelAttnContext(attn_used):
        base_model = QwenCodecFreeTTSModel(tts_cfg)

    sd = torch.load(args.ckpt, map_location="cpu")
    state = sd["weights"] if isinstance(sd, dict) and "weights" in sd else sd

    if accel is not None:
        wrapped = accel.prepare_model(base_model)
        if accel.fsdp_enabled:
            accel.load_plain_weights_into_fsdp2(wrapped, state)
        else:
            raw_m = wrapped.module if hasattr(wrapped, "module") else wrapped
            raw_m.load_state_dict(state, strict=False)
        model: QwenCodecFreeTTSModel = wrapped.module if hasattr(wrapped, "module") else wrapped  # type: ignore[assignment]
        dist_barrier(dist_info)  # type: ignore[arg-type]
    else:
        missing, unexpected = base_model.load_state_dict(state, strict=False)
        if unexpected and is_main:
            print(f"[WARN] Ignored {len(unexpected)} unexpected keys: {unexpected[:5]}", flush=True)
        model = base_model.to(device)
    del sd, state
    model.eval()

    vocos = VocosMelHelper(vocos_dir, device=device, patch_frames=pf)
    mvn_mean = torch.from_numpy(mvn.mean).to(device)
    mvn_std = torch.from_numpy(mvn.std).to(device)

    # Prepare normalized reference Mel patches [R, pf, 100]
    ref_wav_raw, ref_sr = read_tts_audio_segment(args.ref_audio, args.ref_start_sec, args.ref_dur_sec)
    ref_wav_24k = resample_to_24k(ref_wav_raw, ref_sr, 24_000)
    max_ref_ticks = max(16, int(round(args.max_ref_sec * 24_000 / (256 * pf))))
    ref_patches_raw, ref_was_trunc = vocos.wav_to_patches_with_flag(ref_wav_24k, max_ticks=max_ref_ticks)
    ref_norm = np.clip(mvn.normalize(ref_patches_raw), -5.0, 5.0).astype(np.float32)
    ref_mel_t = torch.from_numpy(ref_norm).to(device)
    ref_dur_used = (ref_patches_raw.shape[0] * pf * 256) / 24_000.0
    if is_main:
        trunc_note = f" (capped at --max-ref-sec={args.max_ref_sec}s)" if ref_was_trunc else ""
        print(
            f"[Infer-TTS] Reference audio: {args.ref_audio} ({ref_dur_used:.2f}s{trunc_note}, {ref_patches_raw.shape[0]} ticks) | "
            f"ref_text={ref_text!r}",
            flush=True,
        )

    # Optional Whisper sanity transcription
    w_proc, whisper_m = None, None
    if args.whisper_dir.strip() and os.path.isdir(args.whisper_dir.strip()) and is_main:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        w_dir = args.whisper_dir.strip()
        if not os.path.isfile(os.path.join(w_dir, "config.json")):
            for root_c in (Path(w_dir), Path(w_dir) / "snapshots"):
                if root_c.is_dir():
                    snaps = sorted(p for p in root_c.iterdir() if p.is_dir() and (p / "config.json").is_file())
                    if snaps:
                        w_dir = str(snaps[-1])
                        break
        w_proc = AutoProcessor.from_pretrained(w_dir, local_files_only=True)
        whisper_m = AutoModelForSpeechSeq2Seq.from_pretrained(w_dir, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()

    scale = 8.0 / float(pf)
    min_t = max(5, int(round(5 * scale)))
    hard_max_ticks = max(min_t + 5, int(round(args.max_sec * 24_000 / (256 * pf))))

    def _run_all_sentences(need_sync_ar: bool) -> None:
        for i, tgt_text in enumerate(target_texts):
            norm_t = normalize_english_text(tgt_text)
            dyn_max_t = max(int(round(35 * scale)), len(norm_t) * int(round(4 * scale)))
            max_t = min(hard_max_ticks, dyn_max_t)

            t0 = time.perf_counter()
            if need_sync_ar:
                mel_norm, st = _synthesize_mel_fsdp_synced(
                    model,
                    text=tgt_text,
                    ref_mel=ref_mel_t,
                    max_ticks=max_t,
                    min_ticks=min_t,
                    stop_threshold=args.stop_threshold,
                    temp=args.temp,
                    ref_text=ref_text,
                    dist_info=dist_info,
                )
            else:
                mel_norm, st = model.synthesize_mel(
                    text=tgt_text,
                    ref_mel=ref_mel_t,
                    n_steps=1,
                    max_ticks=max_t,
                    min_ticks=min_t,
                    stop_threshold=args.stop_threshold,
                    temp=args.temp,
                    cfg_scale=1.0,
                    ref_text=ref_text,
                )
            wall_s = time.perf_counter() - t0

            if is_main:
                mel_raw = mel_norm * mvn_std + mvn_mean
                wav_syn = np.clip(vocos.patches_to_wav(mel_raw).cpu().numpy(), -0.99, 0.99).astype(np.float32)
                wav_out = wav_syn if args.no_trim_silence else trim_trailing_silence_24k(wav_syn)
                dur_s = len(wav_out) / 24_000.0

                if len(target_texts) == 1 and not args.out_dir.strip():
                    out_p = os.path.abspath(args.out_wav)
                else:
                    base_out_dir = os.path.abspath(args.out_dir.strip() or str(Path(args.out_wav).parent))
                    stem = Path(args.out_wav).stem if args.out_wav else "tts"
                    out_p = os.path.join(base_out_dir, f"{stem}_{i:03d}.wav")

                os.makedirs(os.path.dirname(out_p), exist_ok=True)
                sf.write(out_p, wav_out, 24_000)

                hit_max = int(st["gen_ticks"]) >= max_t
                msg = (
                    f"[Saved {i+1}/{len(target_texts)}] {out_p} | dur={dur_s:.2f}s "
                    f"(ticks={st['gen_ticks']}/{max_t}, hit_max={hit_max}, tick_ms={st['median_tick_ms']}, "
                    f"rtf={wall_s/max(dur_s, 0.05):.2f}x)"
                )
                if whisper_m is not None and w_proc is not None:
                    with torch.no_grad():
                        w16 = resample_to_24k(wav_out, 24_000, 16_000)
                        inp = w_proc(w16, sampling_rate=16_000, return_tensors="pt")
                        gids = whisper_m.generate(
                            inp.input_features.to(device, dtype=torch.bfloat16),
                            language="en",
                            task="transcribe",
                            max_new_tokens=128,
                        )
                        hyp = normalize_english_text(w_proc.batch_decode(gids, skip_special_tokens=True)[0])
                    msg += f"\n    Target : {norm_t}\n    Whisper: {hyp}"
                print(msg, flush=True)

    if accel is not None and dist_info is not None:
        with accel.eval_generation_context(model) as is_unsharded:
            need_sync = bool(accel.fsdp_enabled and not is_unsharded and dist_info.distributed)
            _run_all_sentences(need_sync_ar=need_sync)
    else:
        _run_all_sentences(need_sync_ar=False)


if __name__ == "__main__":
    main()
