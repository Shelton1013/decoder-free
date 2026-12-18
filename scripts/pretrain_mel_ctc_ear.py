#!/usr/bin/env python3
"""Pretrain a fast, lightweight Mel-to-Character Perceptual CTC Ear on LibriTTS-R GT Mel.

Once trained (~3-4 minutes for 6 epochs on 33k train-clean-100 utterances), its weights
are frozen and attached SERIALLY after MeanFlow's 1-step synthesized Mel prediction
(`M_hat = eps - u_theta(eps, r=0, tau=1; h_k)`) during TTS training, forcing MeanFlow
and the LLM backbone to render intelligible speech matching the input text with zero
orthogonal-subspace loophole and zero inference overhead.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from jepa_duplex.causal_mel import PerBinMVN
from jepa_duplex.data_p0 import LengthBucketBatchSampler, normalize_english_text, resample_to_24k
from jepa_duplex.data_p0_tts import (
    LibriTTSRItem,
    VocosMelHelper,
    fit_or_load_vocos_mvn,
    load_libritts_r_manifest,
)
from jepa_duplex.mel_ctc_ear import MelCTCEar
from jepa_duplex.qwen_p0_tts import CTC_NUM_CLASSES, _CTC_ALPHABET, encode_ctc_chars

_IDX2CHAR = {i + 1: c for i, c in enumerate(_CTC_ALPHABET)}


def greedy_decode_ctc(logits_1d: torch.Tensor, valid_len: int) -> str:
    ids = logits_1d[:valid_len].argmax(dim=-1).tolist()
    out: List[str] = []
    prev = -1
    for idx in ids:
        if idx != prev and idx != 0 and idx in _IDX2CHAR:
            out.append(_IDX2CHAR[idx])
        prev = idx
    return "".join(out).strip()


class _GTMelCTCDataset(Dataset):
    def __init__(self, items: List[LibriTTSRItem], vocos_dir: str, mvn: PerBinMVN, max_ticks: int = 240):
        self.items = items
        self.vocos_dir = vocos_dir
        self.mvn = mvn
        self.max_ticks = max_ticks
        self._helper: VocosMelHelper | None = None

    def _get_helper(self) -> VocosMelHelper:
        if self._helper is None:
            self._helper = VocosMelHelper(self.vocos_dir, device=torch.device("cpu"))
        return self._helper

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        it = self.items[idx]
        helper = self._get_helper()
        wav, sr = sf.read(it.wav_path, dtype="float32")
        wav = resample_to_24k(wav, sr, helper.sample_rate)
        raw, trunc = helper.wav_to_patches_with_flag(wav, max_ticks=self.max_ticks)
        mel = np.clip(self.mvn.normalize(raw), -5.0, 5.0).astype(np.float32)
        c_ids = [] if trunc else encode_ctc_chars(it.text)
        return {
            "mel": torch.from_numpy(mel),
            "c_ids": c_ids,
            "norm_text": normalize_english_text(it.text),
        }


def _collate(batch: List[Dict[str, object]]) -> Dict[str, object] | None:
    valid = [
        b for b in batch
        if len(b["c_ids"]) > 0 and (int(b["mel"].shape[0]) * 4) >= (len(b["c_ids"]) + 4)  # type: ignore[arg-type,union-attr]
    ]
    if not valid:
        return None
    bsz = len(valid)
    klens = [int(b["mel"].shape[0]) for b in valid]  # type: ignore[union-attr]
    max_k = max(klens)
    mel_pad = torch.zeros((bsz, max_k, 8, 100), dtype=torch.float32)
    sub_mask = torch.zeros((bsz, max_k * 4), dtype=torch.bool)
    flat_c: List[int] = []
    clens: List[int] = []
    texts: List[str] = []
    for i, b in enumerate(valid):
        k = klens[i]
        mel_pad[i, :k] = b["mel"]  # type: ignore[assignment]
        sub_mask[i, : k * 4] = True
        c = b["c_ids"]  # type: ignore[assignment]
        flat_c.extend(c)  # type: ignore[arg-type]
        clens.append(len(c))  # type: ignore[arg-type]
        texts.append(str(b["norm_text"]))
    return {
        "mel": mel_pad,
        "sub_mask": sub_mask,
        "in_lens": torch.tensor([k * 4 for k in klens], dtype=torch.long),
        "tgt_lens": torch.tensor(clens, dtype=torch.long),
        "targets_1d": torch.tensor(flat_c, dtype=torch.long),
        "texts": texts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="/home/pxieaf/home2/jepa_duplex_data/libritts_r")
    parser.add_argument("--vocos-dir", type=str, default="/home/pxieaf/home2/jepa_duplex_data/vocos_24khz")
    parser.add_argument("--out-ckpt", type=str, default="/home/pxieaf/home2/jepa_duplex_data/libritts_r/mel_ctc_ear_best.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_items = load_libritts_r_manifest(args.data_root, "train-clean-100")
    dev_items = load_libritts_r_manifest(args.data_root, "dev-clean")[:512]
    mvn = fit_or_load_vocos_mvn(os.path.join(args.data_root, "mvn_libritts_r_vocos100.npz"), train_items, args.vocos_dir)

    train_ds = _GTMelCTCDataset(train_items, args.vocos_dir, mvn)
    dev_ds = _GTMelCTCDataset(dev_items, args.vocos_dir, mvn)
    sampler = LengthBucketBatchSampler([os.path.getsize(it.wav_path) for it in train_items], batch_size=args.batch_size, drop_last=True, seed=42)

    ear = MelCTCEar(n_mels=100, hidden_dim=256, num_classes=CTC_NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(ear.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = len(sampler) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=5e-5)

    n_params = sum(p.numel() for p in ear.parameters())
    print(f"[MelCTCEar] params={n_params/1e6:.2f}M | train={len(train_items)} | steps/ep={len(sampler)}", flush=True)

    best_dev = 999.0
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        sampler.set_epoch(ep)
        loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=args.num_workers, collate_fn=_collate, pin_memory=True)
        ear.train()
        tr_loss, n_b = 0.0, 0
        for batch in loader:
            if batch is None:
                continue
            mel = batch["mel"].to(device, non_blocking=True)
            # Light Mel noise augmentation so frozen ear stays robust to early MeanFlow synthesis imperfections
            mel_aug = mel + torch.randn_like(mel) * 0.10
            sub_mask = batch["sub_mask"].to(device, non_blocking=True)
            logits = ear(mel_aug, sub_mask)
            log_p = F.log_softmax(logits.float(), dim=-1).transpose(0, 1).contiguous()
            loss = F.ctc_loss(
                log_p,
                batch["targets_1d"].to(device, non_blocking=True),
                batch["in_lens"].to(device, non_blocking=True),
                batch["tgt_lens"].to(device, non_blocking=True),
                blank=0,
                reduction="mean",
                zero_infinity=True,
            )
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ear.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            n_b += 1

        ear.eval()
        dev_loader = DataLoader(dev_ds, batch_size=32, shuffle=False, num_workers=4, collate_fn=_collate)
        dv_loss, dv_n = 0.0, 0
        previews = []
        with torch.no_grad():
            for batch in dev_loader:
                if batch is None:
                    continue
                mel = batch["mel"].to(device)
                sub_mask = batch["sub_mask"].to(device)
                logits = ear(mel, sub_mask)
                log_p = F.log_softmax(logits.float(), dim=-1).transpose(0, 1).contiguous()
                loss = F.ctc_loss(log_p, batch["targets_1d"].to(device), batch["in_lens"].to(device), batch["tgt_lens"].to(device), blank=0)
                dv_loss += float(loss.item())
                dv_n += 1
                if len(previews) < 2:
                    for j in range(min(2, logits.size(0))):
                        previews.append({"ref": batch["texts"][j], "hyp": greedy_decode_ctc(logits[j], int(batch["in_lens"][j].item()))})

        avg_tr = tr_loss / max(n_b, 1)
        avg_dv = dv_loss / max(dv_n, 1)
        print(json.dumps({"ep": ep, "train_ctc": round(avg_tr, 4), "dev_ctc": round(avg_dv, 4), "elapsed_s": round(time.perf_counter() - t0, 1), "preview": previews}), flush=True)
        if avg_dv < best_dev:
            best_dev = avg_dv
            os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)
            torch.save(ear.state_dict(), args.out_ckpt)
    print(f"[MelCTCEar] DONE best_dev_ctc={best_dev:.4f} -> {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
