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
from typing import Dict, List, Optional, Sequence, Tuple, Union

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
    byte_size: int = 0
    start_sec: float = 0.0
    dur_sec: float = 0.0

    @property
    def est_dur_sec(self) -> float:
        if self.dur_sec > 0.0:
            return float(self.dur_sec)
        return max(0.1, float(max(0, self.byte_size - 44)) / 48_000.0)


def read_tts_audio_segment(
    wav_path: str,
    start_sec: float = 0.0,
    dur_sec: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """Read full waveform or O(1) zero-copy `(start_sec, dur_sec)` slice from `.wav` / `.flac`."""
    if dur_sec <= 0.0 and start_sec <= 0.0:
        try:
            wav, sr = sf.read(wav_path, dtype="float32")
            return wav, int(sr)
        except Exception:
            import torchaudio

            t_wav, sr = torchaudio.load(wav_path)
            return t_wav.mean(dim=0).numpy().astype(np.float32), int(sr)

    try:
        with sf.SoundFile(wav_path, "r") as f:
            sr = int(f.samplerate)
            total_frames = int(f.frames)
            start_frame = max(0, min(total_frames, int(round(start_sec * sr))))
            if dur_sec > 0.0:
                n_frames = max(1, min(total_frames - start_frame, int(round(dur_sec * sr))))
            else:
                n_frames = max(1, total_frames - start_frame)
            if n_frames <= 0 or start_frame >= total_frames:
                return np.zeros(max(1, sr // 2), dtype=np.float32), sr
            f.seek(start_frame)
            wav = f.read(n_frames, dtype="float32")
            return wav, sr
    except Exception:
        import torchaudio

        info = torchaudio.info(wav_path)
        sr = int(info.sample_rate)
        start_frame = max(0, int(round(start_sec * sr)))
        num_frames = int(round(dur_sec * sr)) if dur_sec > 0.0 else -1
        t_wav, sr = torchaudio.load(wav_path, frame_offset=start_frame, num_frames=num_frames)
        return t_wav.mean(dim=0).numpy().astype(np.float32), int(sr)


def _dict_to_tts_item(d: Dict[str, object], base_dir: Optional[Path], fallback_id: str) -> LibriTTSRItem:
    raw_ap = d.get("wav_path") or d.get("audio_path")
    if not raw_ap:
        raise KeyError(f"TTS JSONL entry missing 'wav_path'/'audio_path': {d}")
    wpath = str(raw_ap)
    if base_dir is not None and not os.path.isabs(wpath):
        wpath = str((base_dir / wpath).resolve())
    uid = str(d.get("utt_id", fallback_id))
    spk = str(d.get("speaker_id", "")).strip()
    if not spk:
        spk = uid.split("_")[0] if "_" in uid else "spk0"
    st_s = float(d.get("start_sec", 0.0) or 0.0)
    dur_s = float(d.get("dur_sec", 0.0) or 0.0)
    bsize = int(d.get("byte_size", 0) or 0)
    if bsize <= 0 and dur_s > 0.0:
        bsize = int(round(dur_s * 48_000)) + 44
    elif bsize <= 0 and os.path.exists(wpath):
        bsize = os.path.getsize(wpath)
    return LibriTTSRItem(
        wav_path=wpath,
        text=str(d.get("text", "")).strip(),
        speaker_id=spk,
        utt_id=uid,
        byte_size=bsize,
        start_sec=st_s,
        dur_sec=dur_s,
    )


def load_tts_jsonl_manifest(manifest_path: str, max_hours: float = 0.0) -> List[LibriTTSRItem]:
    """Load a TTS JSONL manifest `{wav_path|audio_path, text, speaker_id, utt_id, start_sec?, dur_sec?}`."""
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"TTS JSONL manifest not found: {p}")
    base_dir = p.parent
    items: List[LibriTTSRItem] = []
    acc_sec = 0.0
    max_sec = max_hours * 3600.0 if max_hours > 0.0 else 0.0
    with p.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            it = _dict_to_tts_item(json.loads(s), base_dir, f"{p.stem}_{idx:08d}")
            if not it.text:
                continue
            items.append(it)
            if max_sec > 0.0:
                acc_sec += it.est_dur_sec
                if acc_sec >= max_sec:
                    break
    if not items:
        raise RuntimeError(f"Loaded 0 valid TTS utterances from {p}")
    return items


def load_tts_jsonl_manifests(manifest_paths: Sequence[str], max_hours: float = 0.0) -> List[LibriTTSRItem]:
    all_items: List[LibriTTSRItem] = []
    rem_hours = max_hours
    for mp in manifest_paths:
        mp = mp.strip()
        if not mp:
            continue
        part = load_tts_jsonl_manifest(mp, max_hours=rem_hours if max_hours > 0.0 else 0.0)
        all_items.extend(part)
        if max_hours > 0.0:
            used_h = sum(it.est_dur_sec for it in part) / 3600.0
            rem_hours = max(0.0, rem_hours - used_h)
            if rem_hours <= 1e-4:
                break
    if not all_items:
        raise RuntimeError(f"Loaded 0 TTS items from manifests={manifest_paths}")
    return all_items


def build_tts_jsonl_index(
    jsonl_path: str,
    idx_path: Optional[str] = None,
    short_lo_sec: float = 1.2,
    short_hi_sec: float = 4.5,
) -> str:
    """Build compact NumPy byte-offset + CSR speaker index (`.idx.npz`, <300 MB for 50,000h / 13.5M lines)."""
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


def load_libritts_r_manifest(root_dir: str, split: str) -> List[LibriTTSRItem]:
    """Walk LibriTTS_R/{split}/<spk>/<chap>/<utt>.wav + .normalized.txt (cached to JSONL)."""
    base = Path(root_dir)
    cache_path = base / f"manifest_{split}.jsonl"
    if cache_path.exists():
        items: List[LibriTTSRItem] = []
        with cache_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if line.strip():
                    d = json.loads(line)
                    items.append(_dict_to_tts_item(d, base, f"{split}_{idx:08d}"))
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
        wav, sr = read_tts_audio_segment(it.wav_path, it.start_sec, it.dur_sec)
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
        for idx, it in enumerate(items):
            self.spk_to_indices.setdefault(it.speaker_id, []).append(idx)
            if 1.2 <= it.est_dur_sec <= 4.5:
                self.spk_short_indices.setdefault(it.speaker_id, []).append(idx)

    def _get_helper(self) -> VocosMelHelper:
        if self._helper is None:
            self._helper = VocosMelHelper(
                self.vocos_dir, device=torch.device("cpu"), patch_frames=self.patch_frames
            )
        return self._helper

    def _load_norm_patches_with_flag(
        self,
        wav_path: str,
        max_ticks: int,
        start_sec: float = 0.0,
        dur_sec: float = 0.0,
    ) -> Tuple[np.ndarray, bool]:
        helper = self._get_helper()
        wav, sr = read_tts_audio_segment(wav_path, start_sec, dur_sec)
        wav = resample_to_24k(wav, sr, helper.sample_rate)
        raw, was_truncated = helper.wav_to_patches_with_flag(wav, max_ticks=max_ticks)
        norm = self.mvn.normalize(raw)
        if self.mel_clip > 0:
            norm = np.clip(norm, -self.mel_clip, self.mel_clip)
        return norm.astype(np.float32), was_truncated

    def _load_norm_patches(
        self,
        wav_path: str,
        max_ticks: int,
        start_sec: float = 0.0,
        dur_sec: float = 0.0,
    ) -> np.ndarray:
        patches, _ = self._load_norm_patches_with_flag(wav_path, max_ticks=max_ticks, start_sec=start_sec, dur_sec=dur_sec)
        return patches

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        it = self.items[idx]
        target_mel, was_truncated = self._load_norm_patches_with_flag(
            it.wav_path, max_ticks=self.max_target_ticks, start_sec=it.start_sec, dur_sec=it.dur_sec
        )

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
                    ref_idx = min(others, key=lambda j: self.items[j].est_dur_sec)
            else:
                if short_others:
                    ref_idx = random.choice(short_others)
                else:
                    sorted_o = sorted(others, key=lambda j: self.items[j].est_dur_sec)[:4]
                    ref_idx = random.choice(sorted_o)
            ref_it = self.items[ref_idx]
            ref_mel, ref_truncated = self._load_norm_patches_with_flag(
                ref_it.wav_path, max_ticks=self.max_ref_ticks, start_sec=ref_it.start_sec, dur_sec=ref_it.dur_sec
            )
        else:
            scale = max(1, 8 // self.patch_frames)
            if self.deterministic_eval:
                ref_idx = others[idx % len(others)] if others else idx
                ref_len = 32 * scale  # ~2.73 s fixed reference during eval
            else:
                ref_idx = random.choice(others) if others else idx
                ref_len = random.randint(self.ref_ticks_range[0] * scale, self.ref_ticks_range[1] * scale)

            ref_it = self.items[ref_idx]
            ref_full = self._load_norm_patches(
                ref_it.wav_path, max_ticks=120 * scale, start_sec=ref_it.start_sec, dur_sec=ref_it.dur_sec
            )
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


class IndexedJSONLTTSDataset(Dataset):
    """Zero-CoW `<300 MB` RAM TTS Dataset for 50,000h (`~13.5M` utterances) Libriheavy scaling.

    Backed by a single JSONL manifest + binary NumPy CSR index `<manifest>.idx.npz`.
    Supports deterministic non-overlapping Virtual Epochs (`max_hours_per_epoch > 0`) so 50,000h
    can be checkpointed/evaluated cleanly every e.g. 2,500h while visiting 100% of utterances.
    """

    def __init__(
        self,
        jsonl_path: str,
        vocos_dir: str,
        mvn: PerBinMVN,
        idx_path: Optional[str] = None,
        max_target_ticks: int = 240,
        ref_ticks_range: Tuple[int, int] = (24, 36),
        deterministic_eval: bool = False,
        mel_clip: float = 5.0,
        patch_frames: int = 8,
        full_ref_utterance: bool = False,
        max_ref_sec: float = 4.8,
        max_hours_per_epoch: float = 0.0,
        seed: int = 42,
    ):
        self.jsonl_path = os.path.abspath(jsonl_path)
        self.base_dir = Path(self.jsonl_path).parent
        self.idx_path = idx_path or (self.jsonl_path + ".idx.npz")
        if not os.path.isfile(self.idx_path):
            build_tts_jsonl_index(self.jsonl_path, self.idx_path)

        z = np.load(self.idx_path, allow_pickle=False)
        self.line_offsets: np.ndarray = z["line_offsets"]
        self.dur_secs: np.ndarray = z["dur_secs"]
        self.item_spk_id: np.ndarray = z["item_spk_id"]
        self.spk_offsets: np.ndarray = z["spk_offsets"]
        self.spk_indices: np.ndarray = z["spk_indices"]
        self.spk_short_offsets: np.ndarray = z["spk_short_offsets"]
        self.spk_short_indices: np.ndarray = z["spk_short_indices"]

        self.total_size = int(self.line_offsets.shape[0])
        self.total_hours = float(np.sum(self.dur_secs, dtype=np.float64)) / 3600.0
        self.max_hours_per_epoch = float(max_hours_per_epoch)
        self.seed = int(seed)
        self.active_indices: Optional[np.ndarray] = None
        self.num_virtual_shards = 1
        if self.max_hours_per_epoch > 0.0 and self.total_hours > self.max_hours_per_epoch * 1.15:
            self.num_virtual_shards = max(1, int(round(self.total_hours / self.max_hours_per_epoch)))
            self.set_virtual_epoch(1)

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
        self._fh = None
        self._fh_pid: Optional[int] = None

    def set_virtual_epoch(self, epoch: int) -> None:
        """Select deterministic non-overlapping shard `(epoch - 1) % K` across all ranks."""
        if self.num_virtual_shards <= 1:
            self.active_indices = None
            return
        ep0 = max(0, int(epoch) - 1)
        cycle = ep0 // self.num_virtual_shards
        shard_id = ep0 % self.num_virtual_shards
        rng = np.random.default_rng(self.seed + cycle * 10007)
        perm = rng.permutation(self.total_size)
        usable = (self.total_size // self.num_virtual_shards) * self.num_virtual_shards
        self.active_indices = np.ascontiguousarray(perm[shard_id:usable:self.num_virtual_shards], dtype=np.int32)

    def estimated_token_lengths(self, tick_hz: float, max_train_ticks: int) -> List[float]:
        durs = self.dur_secs if self.active_indices is None else self.dur_secs[self.active_indices]
        est = np.minimum(np.float32(max_train_ticks), durs * np.float32(tick_hz)) + np.float32(140.0)
        return est.tolist()

    @staticmethod
    def sample_items_from_indexed_jsonl(jsonl_path: str, num_samples: int = 512, seed: int = 42) -> List[LibriTTSRItem]:
        idx_p = jsonl_path + ".idx.npz"
        if not os.path.isfile(idx_p):
            build_tts_jsonl_index(jsonl_path, idx_p)
        z = np.load(idx_p, allow_pickle=False)
        offsets = z["line_offsets"]
        n = int(offsets.shape[0])
        rng = np.random.default_rng(seed)
        chosen = np.arange(n) if n <= num_samples else np.sort(rng.choice(n, size=num_samples, replace=False))
        base_dir = Path(os.path.abspath(jsonl_path)).parent
        out: List[LibriTTSRItem] = []
        with open(jsonl_path, "rb") as fb:
            for gi in chosen:
                fb.seek(int(offsets[int(gi)]))
                d = json.loads(fb.readline().decode("utf-8"))
                out.append(_dict_to_tts_item(d, base_dir, f"utt_{int(gi):08d}"))
        return out

    def _get_fh(self):
        cur_pid = os.getpid()
        if self._fh is None or self._fh_pid != cur_pid:
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:
                    pass
            self._fh = open(self.jsonl_path, "rb")
            self._fh_pid = cur_pid
        return self._fh

    def _read_item_at(self, global_idx: int) -> LibriTTSRItem:
        fh = self._get_fh()
        fh.seek(int(self.line_offsets[global_idx]))
        d = json.loads(fh.readline().decode("utf-8"))
        return _dict_to_tts_item(d, self.base_dir, f"utt_{global_idx:08d}")

    def _get_helper(self) -> VocosMelHelper:
        if self._helper is None:
            self._helper = VocosMelHelper(
                self.vocos_dir, device=torch.device("cpu"), patch_frames=self.patch_frames
            )
        return self._helper

    def _load_norm_patches_with_flag(
        self,
        wav_path: str,
        max_ticks: int,
        start_sec: float = 0.0,
        dur_sec: float = 0.0,
    ) -> Tuple[np.ndarray, bool]:
        helper = self._get_helper()
        wav, sr = read_tts_audio_segment(wav_path, start_sec, dur_sec)
        wav = resample_to_24k(wav, sr, helper.sample_rate)
        raw, was_truncated = helper.wav_to_patches_with_flag(wav, max_ticks=max_ticks)
        norm = self.mvn.normalize(raw)
        if self.mel_clip > 0:
            norm = np.clip(norm, -self.mel_clip, self.mel_clip)
        return norm.astype(np.float32), was_truncated

    def __len__(self) -> int:
        if self.active_indices is not None:
            return int(self.active_indices.shape[0])
        return self.total_size

    def _pick_ref_global_idx(self, real_idx: int) -> int:
        sid = int(self.item_spk_id[real_idx])
        a_all, b_all = int(self.spk_offsets[sid]), int(self.spk_offsets[sid + 1])
        all_pool = self.spk_indices[a_all:b_all]

        if self.full_ref_utterance:
            sa, sb = int(self.spk_short_offsets[sid]), int(self.spk_short_offsets[sid + 1])
            short_pool = self.spk_short_indices[sa:sb]
            if sb - sa > 1 or (sb - sa == 1 and int(short_pool[0]) != real_idx):
                if self.deterministic_eval:
                    cands = [int(x) for x in short_pool if int(x) != real_idx]
                    return cands[real_idx % len(cands)]
                for _ in range(6):
                    c = int(short_pool[random.randrange(sb - sa)])
                    if c != real_idx:
                        return c
                cands = [int(x) for x in short_pool if int(x) != real_idx]
                return random.choice(cands) if cands else real_idx

        if b_all - a_all <= 1:
            return real_idx
        if self.deterministic_eval:
            pos = real_idx % (b_all - a_all - 1)
            cand = int(all_pool[pos])
            return int(all_pool[-1]) if cand == real_idx else cand

        if self.full_ref_utterance and (b_all - a_all) > 2:
            # Sample up to 8 candidates from same speaker and pick among the shortest 4
            k_draw = min(8, b_all - a_all)
            start_off = random.randrange(0, max(1, (b_all - a_all) - k_draw + 1))
            sub = [int(x) for x in all_pool[start_off : start_off + k_draw] if int(x) != real_idx]
            if sub:
                sub.sort(key=lambda j: float(self.dur_secs[j]))
                return random.choice(sub[:4])

        for _ in range(6):
            c = int(all_pool[random.randrange(b_all - a_all)])
            if c != real_idx:
                return c
        return int(all_pool[0]) if int(all_pool[0]) != real_idx else int(all_pool[-1])

    def __getitem__(self, idx: int) -> Dict[str, object]:
        real_idx = int(self.active_indices[idx]) if self.active_indices is not None else int(idx)
        it = self._read_item_at(real_idx)
        target_mel, was_truncated = self._load_norm_patches_with_flag(
            it.wav_path, max_ticks=self.max_target_ticks, start_sec=it.start_sec, dur_sec=it.dur_sec
        )

        ref_global_idx = self._pick_ref_global_idx(real_idx)
        ref_it = it if ref_global_idx == real_idx else self._read_item_at(ref_global_idx)
        ref_truncated = False

        if self.full_ref_utterance:
            ref_mel, ref_truncated = self._load_norm_patches_with_flag(
                ref_it.wav_path, max_ticks=self.max_ref_ticks, start_sec=ref_it.start_sec, dur_sec=ref_it.dur_sec
            )
        else:
            scale = max(1, 8 // self.patch_frames)
            ref_len = (
                32 * scale
                if self.deterministic_eval
                else random.randint(self.ref_ticks_range[0] * scale, self.ref_ticks_range[1] * scale)
            )
            ref_full, _ = self._load_norm_patches_with_flag(
                ref_it.wav_path, max_ticks=120 * scale, start_sec=ref_it.start_sec, dur_sec=ref_it.dur_sec
            )
            if ref_full.shape[0] > ref_len:
                start = 0 if self.deterministic_eval else random.randint(0, ref_full.shape[0] - ref_len)
                ref_mel = ref_full[start : start + ref_len]
            else:
                ref_mel = ref_full

        return {
            "ref_mel": torch.from_numpy(ref_mel),
            "ref_text": ref_it.text,
            "norm_ref_text": normalize_english_text(ref_it.text),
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
