"""P0-2 Codec-Free Streaming TTS Dataset (LibriTTS-R 24 kHz + exact Vocos-24kHz 100-bin Mel).

Pairs every target utterance with a random 2-3 s reference Mel clip from another
utterance of the SAME speaker (zero external Speaker Encoder needed) and packs
frames into 8-frame ticks (8 x 10.67 ms = 85.33 ms, 11.72 Hz, 800-dim).
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from .causal_mel import PerBinMVN
from .data_p0 import normalize_english_text, resample_to_24k


@dataclass
class LibriTTSRItem:
    wav_path: str
    text: str
    speaker_id: str
    utt_id: str
    byte_size: int


def load_libritts_r_manifest(root_dir: str, split: str) -> List[LibriTTSRItem]:
    """Walk LibriTTS_R/{split}/<spk>/<chap>/<utt>.wav + .normalized.txt (cached to JSONL)."""
    base = Path(root_dir)
    cache_path = base / f"manifest_{split}.jsonl"
    if cache_path.exists():
        items: List[LibriTTSRItem] = []
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    items.append(LibriTTSRItem(**d))
        if items:
            return items

    candidates = [base / split, base / "LibriTTS_R" / split, base / "extracted" / "LibriTTS_R" / split]
    split_dir = next((p for p in candidates if p.is_dir()), None)
    if split_dir is None:
        raise FileNotFoundError(f"LibriTTS-R split '{split}' not found under {root_dir}")

    items = []
    for wav_path in sorted(split_dir.rglob("*.wav")):
        stem = wav_path.stem
        txt_path = wav_path.with_name(f"{stem}.normalized.txt")
        if not txt_path.exists():
            txt_path = wav_path.with_name(f"{stem}.original.txt")
        if not txt_path.exists():
            continue
        text = txt_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        # LibriTTS-R path: .../<split>/<speaker_id>/<chapter_id>/<utt>.wav
        speaker_id = wav_path.parents[1].name
        items.append(
            LibriTTSRItem(
                wav_path=str(wav_path),
                text=text,
                speaker_id=speaker_id,
                utt_id=stem,
                byte_size=wav_path.stat().st_size,
            )
        )
    if not items:
        raise RuntimeError(f"Found 0 LibriTTS-R utterances in {split_dir}")
    tmp_cache = cache_path.with_suffix(".jsonl.tmp")
    with tmp_cache.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.__dict__, ensure_ascii=False) + "\n")
    tmp_cache.replace(cache_path)
    return items


def load_libritts_r_splits(root_dir: str, splits: List[str]) -> List[LibriTTSRItem]:
    """Concatenate one or more LibriTTS-R splits (e.g. `train-clean-100,train-clean-360,train-other-500` = 585h)."""
    all_items: List[LibriTTSRItem] = []
    for sp in splits:
        sp = sp.strip()
        if sp:
            all_items.extend(load_libritts_r_manifest(root_dir, sp))
    if not all_items:
        raise RuntimeError(f"Loaded 0 LibriTTS-R items for splits={splits} under {root_dir}")
    return all_items


class VocosMelHelper:
    """Exact 24 kHz 100-bin Log-Mel extractor & waveform decoder matching charactr/vocos-mel-24khz."""

    def __init__(self, vocos_dir: str, device: torch.device = torch.device("cpu"), patch_frames: int = 8):
        from vocos import Vocos

        self.vocos = Vocos.from_hparams(os.path.join(vocos_dir, "config.yaml"))
        sd = torch.load(os.path.join(vocos_dir, "pytorch_model.bin"), map_location="cpu")
        self.vocos.load_state_dict(sd)
        self.vocos.eval()
        for p in self.vocos.parameters():
            p.requires_grad = False
        self.vocos.to(device)
        self.device = device
        self.sample_rate = 24_000
        self.hop_length = 256
        self.n_mels = 100
        self.patch_frames = int(patch_frames)  # r=8 (85.33ms, 11.72Hz) or r=2 (21.33ms, 46.88Hz Mel-LLM)

    @torch.no_grad()
    def wav_to_patches_with_flag(self, wav_1d: np.ndarray, max_ticks: int = 240) -> Tuple[np.ndarray, bool]:
        """1D 24 kHz float32 waveform -> ([K, 8, 100] patches, was_truncated)."""
        t = torch.from_numpy(wav_1d.astype(np.float32, copy=False)).unsqueeze(0).to(self.device)
        mel = self.vocos.feature_extractor(t)[0].cpu().numpy()  # [100, T_frames]
        mel = mel.T  # [T_frames, 100]
        max_frames = max_ticks * self.patch_frames
        was_truncated = bool(mel.shape[0] > max_frames)
        if was_truncated:
            mel = mel[:max_frames]
        rem = mel.shape[0] % self.patch_frames
        if rem != 0:
            pad_n = self.patch_frames - rem
            tail = np.repeat(mel[-1:, :], pad_n, axis=0)
            mel = np.concatenate([mel, tail], axis=0)
        if mel.shape[0] == 0:
            mel = np.full((self.patch_frames, self.n_mels), -11.5, dtype=np.float32)
        n_ticks = mel.shape[0] // self.patch_frames
        return mel.reshape(n_ticks, self.patch_frames, self.n_mels).astype(np.float32), was_truncated

    @torch.no_grad()
    def wav_to_patches(self, wav_1d: np.ndarray, max_ticks: int = 180) -> np.ndarray:
        """1D 24 kHz float32 waveform -> [K, 8, 100] float32 raw Vocos Log-Mel patches."""
        patches, _ = self.wav_to_patches_with_flag(wav_1d, max_ticks=max_ticks)
        return patches

    @torch.no_grad()
    def patches_to_wav(self, patches_raw: torch.Tensor) -> torch.Tensor:
        """[B, K, 8, 100] (or [K, 8, 100]) raw Vocos Log-Mel -> 24 kHz PCM [B, T]."""
        squeeze = False
        if patches_raw.ndim == 3:
            patches_raw = patches_raw.unsqueeze(0)
            squeeze = True
        bsz, k_ticks, pf, n_mels = patches_raw.shape
        mel_bmt = patches_raw.reshape(bsz, k_ticks * pf, n_mels).transpose(1, 2).to(self.device)
        wav = self.vocos.decode(mel_bmt)
        return wav[0] if squeeze else wav


def fit_or_load_vocos_mvn(
    mvn_path: str,
    items: List[LibriTTSRItem],
    vocos_dir: str,
    num_samples: int = 512,
    seed: int = 42,
    min_std: float = 0.25,
) -> PerBinMVN:
    """Compute or reload global 100-bin Per-Bin MVN stats for Vocos-24kHz Log-Mel."""
    if os.path.exists(mvn_path):
        mvn = PerBinMVN.load(mvn_path)
        return PerBinMVN(mean=mvn.mean, std=np.maximum(mvn.std, min_std).astype(np.float32))

    os.makedirs(os.path.dirname(os.path.abspath(mvn_path)), exist_ok=True)
    helper = VocosMelHelper(vocos_dir, device=torch.device("cpu"))
    rng = random.Random(seed)
    chosen = items if len(items) <= num_samples else rng.sample(items, num_samples)

    chunks: List[np.ndarray] = []
    for it in chosen:
        wav, sr = sf.read(it.wav_path, dtype="float32")
        wav = resample_to_24k(wav, sr, helper.sample_rate)
        patches = helper.wav_to_patches(wav, max_ticks=180)
        chunks.append(patches.reshape(-1, helper.n_mels).astype(np.float64))
    stacked = np.concatenate(chunks, axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = np.maximum(stacked.std(axis=0), min_std).astype(np.float32)
    mvn = PerBinMVN(mean=mean, std=std)
    mvn.save(mvn_path)
    return mvn


class P0TTSDataset(Dataset):
    """LibriTTS-R dataset yielding (text, ref_text, ref_speaker_mel [R, pf, 100], target_mel [K, pf, 100])."""

    def __init__(
        self,
        items: List[LibriTTSRItem],
        vocos_dir: str,
        mvn: PerBinMVN,
        max_target_ticks: int = 240,  # ~20.5 s at pf=8 (auto-scaled when patch_frames != 8 if desired)
        ref_ticks_range: Tuple[int, int] = (24, 36),  # 2.0 - 3.1 s reference speaker prompt (when sliced)
        deterministic_eval: bool = False,
        mel_clip: float = 5.0,
        patch_frames: int = 8,
        full_ref_utterance: bool = False,
        max_ref_sec: float = 4.8,
    ):
        self.items = items
        self.vocos_dir = vocos_dir
        self.mvn = mvn
        self.max_target_ticks = max_target_ticks
        self.ref_ticks_range = ref_ticks_range
        self.deterministic_eval = deterministic_eval
        self.mel_clip = mel_clip
        self.patch_frames = int(patch_frames)
        self.full_ref_utterance = bool(full_ref_utterance)
        self.max_ref_ticks = max(16, int(round(max_ref_sec * 24_000 / (256 * self.patch_frames))))
        self._helper: Optional[VocosMelHelper] = None

        self.spk_to_indices: Dict[str, List[int]] = {}
        self.spk_short_indices: Dict[str, List[int]] = {}
        # 24 kHz 16-bit mono WAV ~ 48,000 bytes/s -> [1.2s, 4.5s] complete utterances for exact Ref_Text alignment
        lo_bytes, hi_bytes = int(1.2 * 48_000), int(4.5 * 48_000)
        for idx, it in enumerate(items):
            self.spk_to_indices.setdefault(it.speaker_id, []).append(idx)
            if lo_bytes <= it.byte_size <= hi_bytes:
                self.spk_short_indices.setdefault(it.speaker_id, []).append(idx)

    def _get_helper(self) -> VocosMelHelper:
        if self._helper is None:
            self._helper = VocosMelHelper(
                self.vocos_dir, device=torch.device("cpu"), patch_frames=self.patch_frames
            )
        return self._helper

    def _load_norm_patches_with_flag(self, wav_path: str, max_ticks: int) -> Tuple[np.ndarray, bool]:
        helper = self._get_helper()
        wav, sr = sf.read(wav_path, dtype="float32")
        wav = resample_to_24k(wav, sr, helper.sample_rate)
        raw, was_truncated = helper.wav_to_patches_with_flag(wav, max_ticks=max_ticks)
        norm = self.mvn.normalize(raw)
        if self.mel_clip > 0:
            norm = np.clip(norm, -self.mel_clip, self.mel_clip)
        return norm.astype(np.float32), was_truncated

    def _load_norm_patches(self, wav_path: str, max_ticks: int) -> np.ndarray:
        patches, _ = self._load_norm_patches_with_flag(wav_path, max_ticks=max_ticks)
        return patches

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        it = self.items[idx]
        target_mel, was_truncated = self._load_norm_patches_with_flag(it.wav_path, max_ticks=self.max_target_ticks)

        # Pick a different utterance from the same speaker for zero-shot timbre anchoring
        same_spk = self.spk_to_indices[it.speaker_id]
        others = [j for j in same_spk if j != idx]
        ref_truncated = False

        if self.full_ref_utterance:
            short_others = [j for j in self.spk_short_indices.get(it.speaker_id, []) if j != idx]
            pool = short_others if short_others else others
            if not pool:
                ref_idx = idx
            elif self.deterministic_eval:
                if short_others:
                    ref_idx = short_others[idx % len(short_others)]
                else:
                    ref_idx = min(others, key=lambda j: self.items[j].byte_size)
            else:
                if short_others:
                    ref_idx = random.choice(short_others)
                else:
                    sorted_o = sorted(others, key=lambda j: self.items[j].byte_size)[:4]
                    ref_idx = random.choice(sorted_o)
            ref_mel, ref_truncated = self._load_norm_patches_with_flag(
                self.items[ref_idx].wav_path, max_ticks=self.max_ref_ticks
            )
        else:
            scale = max(1, 8 // self.patch_frames)
            if self.deterministic_eval:
                ref_idx = others[idx % len(others)] if others else idx
                ref_len = 32 * scale  # ~2.73 s fixed reference during eval
            else:
                ref_idx = random.choice(others) if others else idx
                ref_len = random.randint(self.ref_ticks_range[0] * scale, self.ref_ticks_range[1] * scale)

            ref_full = self._load_norm_patches(self.items[ref_idx].wav_path, max_ticks=120 * scale)
            if ref_full.shape[0] > ref_len:
                start = 0 if self.deterministic_eval else random.randint(0, ref_full.shape[0] - ref_len)
                ref_mel = ref_full[start : start + ref_len]
            else:
                ref_mel = ref_full

        ref_text = self.items[ref_idx].text
        return {
            "ref_mel": torch.from_numpy(ref_mel),
            "ref_text": ref_text,
            "norm_ref_text": normalize_english_text(ref_text),
            "ref_truncated": ref_truncated,
            "target_mel": torch.from_numpy(target_mel),
            "is_truncated": was_truncated,
            "text": it.text,
            "norm_text": normalize_english_text(it.text),
            "speaker_id": it.speaker_id,
            "utt_id": it.utt_id,
            "wav_path": it.wav_path,
        }


def collate_p0_tts(batch: List[Dict[str, object]]) -> Dict[str, object]:
    bsz = len(batch)
    ref_lens = [int(b["ref_mel"].shape[0]) for b in batch]     # type: ignore[union-attr]
    tgt_lens = [int(b["target_mel"].shape[0]) for b in batch]  # type: ignore[union-attr]
    trunc_flags = [bool(b.get("is_truncated", False)) for b in batch]
    max_r = max(ref_lens)
    max_k = max(tgt_lens)
    pf = int(batch[0]["target_mel"].shape[1])                  # type: ignore[union-attr]
    nm = int(batch[0]["target_mel"].shape[2])                  # type: ignore[union-attr]

    ref_mel = torch.zeros((bsz, max_r, pf, nm), dtype=torch.float32)
    target_mel = torch.zeros((bsz, max_k, pf, nm), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, max_k), dtype=torch.bool)

    for i, b in enumerate(batch):
        r, k = ref_lens[i], tgt_lens[i]
        ref_mel[i, :r] = b["ref_mel"]        # type: ignore[assignment]
        target_mel[i, :k] = b["target_mel"]  # type: ignore[assignment]
        valid_mask[i, :k] = True

    return {
        "ref_mel": ref_mel,
        "ref_lens": torch.tensor(ref_lens, dtype=torch.long),
        "ref_texts": [str(b.get("ref_text", "")) for b in batch],
        "ref_truncated": torch.tensor([bool(b.get("ref_truncated", False)) for b in batch], dtype=torch.bool),
        "target_mel": target_mel,
        "target_lens": torch.tensor(tgt_lens, dtype=torch.long),
        "target_valid_mask": valid_mask,
        "target_truncated": torch.tensor(trunc_flags, dtype=torch.bool),
        "texts": [str(b["text"]) for b in batch],
        "norm_texts": [str(b["norm_text"]) for b in batch],
        "speaker_ids": [str(b["speaker_id"]) for b in batch],
        "utt_ids": [str(b["utt_id"]) for b in batch],
        "wav_paths": [str(b["wav_path"]) for b in batch],
    }
