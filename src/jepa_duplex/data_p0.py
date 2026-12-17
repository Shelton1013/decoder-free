"""P0-3 Dataset utilities: LibriSpeech (12.5 Hz 24 kHz Causal Mel), MUSAN noise mixing,
global Per-Bin MVN fitting, clean-energy VAD labels (for VAP control), and VoiceBench Spoken QA.
"""

from __future__ import annotations

import glob
import io
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from .causal_mel import CausalMelExtractorNumPy, PerBinMVN
from .config import AudioConfig


def normalize_english_text(text: str) -> str:
    """Standard lowercase English normalization for ASR WER computation."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def resample_to_24k(wav: np.ndarray, orig_sr: int, target_sr: int = 24_000) -> np.ndarray:
    """Exact rational polyphase resampling (e.g. 16 kHz -> 24 kHz uses up=3, down=2)."""
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = wav.astype(np.float32, copy=False)
    if orig_sr == target_sr:
        return wav
    g = math.gcd(orig_sr, target_sr)
    up, down = target_sr // g, orig_sr // g
    return resample_poly(wav, up, down).astype(np.float32)


def pad_or_trim_to_ticks(wav: np.ndarray, cfg: AudioConfig, max_ticks: int) -> np.ndarray:
    """Pad tail to whole 80 ms (1920-sample) tick boundary and cap at max_ticks."""
    max_samples = max_ticks * cfg.tick_samples
    if wav.shape[0] > max_samples:
        wav = wav[:max_samples]
    rem = wav.shape[0] % cfg.tick_samples
    if rem != 0:
        wav = np.pad(wav, (0, cfg.tick_samples - rem), mode="constant")
    if wav.shape[0] == 0:
        wav = np.zeros(cfg.tick_samples, dtype=np.float32)
    return wav


def compute_tick_vad(clean_wav: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Derive per-80ms-tick binary clean speech activity label {0.0, 1.0} for VAP control."""
    n_ticks = clean_wav.shape[0] // cfg.tick_samples
    frames = clean_wav[: n_ticks * cfg.tick_samples].reshape(n_ticks, cfg.tick_samples)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=-1))
    peak = max(float(np.max(rms)), 1e-6)
    active = (rms > 0.04 * peak) & (rms > 0.004)
    return active.astype(np.float32)


@dataclass
class UtteranceItem:
    audio_path: str
    text: str
    utt_id: str


def load_librispeech_manifest(librispeech_root: str, split: str) -> List[UtteranceItem]:
    """Parse LibriSpeech `{split}/**/*.trans.txt` into sorted UtteranceItems."""
    split_dir = Path(librispeech_root) / split
    if not split_dir.exists():
        # Support either <root>/LibriSpeech/<split> or <root>/<split>
        alt = Path(librispeech_root) / "LibriSpeech" / split
        if alt.exists():
            split_dir = alt
        else:
            raise FileNotFoundError(f"LibriSpeech split not found: {split_dir} or {alt}")

    items: List[UtteranceItem] = []
    for trans_file in sorted(split_dir.rglob("*.trans.txt")):
        parent = trans_file.parent
        with trans_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ", 1)
                if len(parts) != 2:
                    continue
                utt_id, transcript = parts[0], normalize_english_text(parts[1])
                flac_path = parent / f"{utt_id}.flac"
                if flac_path.exists():
                    items.append(UtteranceItem(str(flac_path), transcript, utt_id))
    if not items:
        raise RuntimeError(f"Loaded 0 utterances from {split_dir}")
    return items


class MusanNoisePool:
    """Loads MUSAN non-speech noise & music files for clean->noisy acoustic augmentation.

    Excludes `musan/speech` so single-speaker ASR transcripts never become ambiguous.
    """

    def __init__(self, musan_root: Optional[str], target_sr: int = 24_000):
        self.target_sr = target_sr
        self.files: List[str] = []
        if musan_root is None:
            return
        root = Path(musan_root)
        if (root / "musan").is_dir():
            root = root / "musan"
        for sub in ("noise", "music"):
            sub_dir = root / sub
            if sub_dir.is_dir():
                self.files.extend(sorted(str(p) for p in sub_dir.rglob("*.wav")))

    def __len__(self) -> int:
        return len(self.files)

    def mix_noise(
        self,
        clean_wav: np.ndarray,
        snr_db: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Mix a random MUSAN noise crop into clean_wav at target SNR (dB)."""
        if not self.files:
            # Fallback to mild white Gaussian noise if MUSAN absent
            sig_power = float(np.mean(clean_wav.astype(np.float64) ** 2)) + 1e-8
            noise = rng.standard_normal(clean_wav.shape[0]).astype(np.float32)
            noise_power = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-8
            scale = math.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
            return np.clip(clean_wav + noise * scale, -1.0, 1.0).astype(np.float32)

        n_path = self.files[int(rng.integers(0, len(self.files)))]
        noise_raw, sr = sf.read(n_path, dtype="float32")
        noise = resample_to_24k(noise_raw, sr, self.target_sr)

        target_len = clean_wav.shape[0]
        if noise.shape[0] < target_len:
            reps = (target_len // max(noise.shape[0], 1)) + 1
            noise = np.tile(noise, reps)[:target_len]
        else:
            start = int(rng.integers(0, noise.shape[0] - target_len + 1))
            noise = noise[start : start + target_len]

        sig_power = float(np.mean(clean_wav.astype(np.float64) ** 2)) + 1e-8
        noise_power = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-8
        scale = math.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
        mixed = clean_wav + noise * scale
        peak = float(np.max(np.abs(mixed)))
        if peak > 0.99:
            mixed = mixed * (0.99 / peak)
        return mixed.astype(np.float32)


def fit_or_load_librispeech_mvn(
    mvn_path: str,
    items: List[UtteranceItem],
    cfg: AudioConfig = AudioConfig(),
    num_samples: int = 512,
    seed: int = 42,
) -> PerBinMVN:
    """Compute or reload shared global 80-bin MVN stats over active LibriSpeech frames."""
    if os.path.exists(mvn_path):
        return PerBinMVN.load(mvn_path)

    os.makedirs(os.path.dirname(os.path.abspath(mvn_path)), exist_ok=True)
    rng = random.Random(seed)
    chosen = items if len(items) <= num_samples else rng.sample(items, num_samples)
    ext = CausalMelExtractorNumPy(cfg)

    mels: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    for item in chosen:
        wav, sr = sf.read(item.audio_path, dtype="float32")
        wav = resample_to_24k(wav, sr, cfg.sample_rate)
        wav = pad_or_trim_to_ticks(wav, cfg, max_ticks=250)
        mel = ext.extract_patches(wav, normalize=False)  # [K, 8, 80]
        vad = compute_tick_vad(wav, cfg)                  # [K]
        mels.append(mel)
        masks.append(np.repeat(vad[:, None], cfg.patch_frames, axis=1))

    mvn = CausalMelExtractorNumPy.fit_mvn_from_mels(mels, active_masks=masks)
    mvn.save(mvn_path)
    return mvn


class P0ASRDataset(Dataset):
    """LibriSpeech dataset yielding paired (noisy_mic_mel, clean_user_mel, clean_vad, text)."""

    def __init__(
        self,
        items: List[UtteranceItem],
        mvn: PerBinMVN,
        cfg: AudioConfig = AudioConfig(),
        noise_pool: Optional[MusanNoisePool] = None,
        p_noise: float = 0.0,
        snr_range: Tuple[float, float] = (0.0, 20.0),
        fixed_eval_snr_db: Optional[float] = None,
        max_ticks: int = 250,  # 250 * 80 ms = 20.0 s
        eval_seed: int = 1234,
    ):
        self.items = items
        self.cfg = cfg
        self.ext = CausalMelExtractorNumPy(cfg, mvn=mvn)
        self.noise_pool = noise_pool
        self.p_noise = p_noise
        self.snr_range = snr_range
        self.fixed_eval_snr_db = fixed_eval_snr_db
        self.max_ticks = max_ticks
        self.eval_seed = eval_seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.items[idx]
        wav, sr = sf.read(item.audio_path, dtype="float32")
        clean_wav = resample_to_24k(wav, sr, self.cfg.sample_rate)
        clean_wav = pad_or_trim_to_ticks(clean_wav, self.cfg, max_ticks=self.max_ticks)

        vad_ticks = compute_tick_vad(clean_wav, self.cfg)  # [K]
        clean_mel = self.ext.extract_patches(clean_wav, normalize=True)  # [K, 8, 80]

        if self.fixed_eval_snr_db is not None and self.noise_pool is not None:
            rng = np.random.default_rng(self.eval_seed + idx)
            noisy_wav = self.noise_pool.mix_noise(clean_wav, self.fixed_eval_snr_db, rng)
            user_mel = self.ext.extract_patches(noisy_wav, normalize=True)
        elif self.p_noise > 0.0 and self.noise_pool is not None:
            rng = np.random.default_rng()
            if float(rng.random()) < self.p_noise:
                snr_db = float(rng.uniform(self.snr_range[0], self.snr_range[1]))
                noisy_wav = self.noise_pool.mix_noise(clean_wav, snr_db, rng)
                user_mel = self.ext.extract_patches(noisy_wav, normalize=True)
            else:
                user_mel = clean_mel
        else:
            user_mel = clean_mel

        return {
            "user_mel": torch.from_numpy(user_mel),      # [K, 8, 80]
            "clean_mel": torch.from_numpy(clean_mel),    # [K, 8, 80]
            "vad_ticks": torch.from_numpy(vad_ticks),    # [K]
            "text": item.text,
            "utt_id": item.utt_id,
        }


def collate_p0_asr(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Right-pad variable-length 12.5 Hz Mel patches within a mini-batch."""
    bsz = len(batch)
    lens = [int(b["user_mel"].shape[0]) for b in batch]  # type: ignore[union-attr]
    max_k = max(lens)
    patch_frames = int(batch[0]["user_mel"].shape[1])    # type: ignore[union-attr]
    n_mels = int(batch[0]["user_mel"].shape[2])          # type: ignore[union-attr]

    user_mel = torch.zeros((bsz, max_k, patch_frames, n_mels), dtype=torch.float32)
    clean_mel = torch.zeros((bsz, max_k, patch_frames, n_mels), dtype=torch.float32)
    vad_ticks = torch.zeros((bsz, max_k), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, max_k), dtype=torch.bool)

    for i, b in enumerate(batch):
        k = lens[i]
        user_mel[i, :k] = b["user_mel"]   # type: ignore[assignment]
        clean_mel[i, :k] = b["clean_mel"] # type: ignore[assignment]
        vad_ticks[i, :k] = b["vad_ticks"] # type: ignore[assignment]
        valid_mask[i, :k] = True

    return {
        "user_mel": user_mel,
        "clean_mel": clean_mel,
        "vad_ticks": vad_ticks,
        "audio_lens": torch.tensor(lens, dtype=torch.long),
        "audio_valid_mask": valid_mask,
        "texts": [str(b["text"]) for b in batch],
        "utt_ids": [str(b["utt_id"]) for b in batch],
    }


def load_voicebench_subset(
    voicebench_dir: str,
    subset: str,
    mvn: PerBinMVN,
    cfg: AudioConfig = AudioConfig(),
    max_items: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Load VoiceBench Spoken QA parquet subset (e.g. `openbookqa`, `sd-qa`) if pyarrow is available."""
    parquet_files = sorted(glob.glob(os.path.join(voicebench_dir, subset, "*.parquet")))
    if not parquet_files:
        return []
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return []

    ext = CausalMelExtractorNumPy(cfg, mvn=mvn)
    rows: List[Dict[str, object]] = []
    for pf in parquet_files:
        table = pq.read_table(pf)
        data = table.to_pylist()
        for r in data:
            audio_obj = r.get("audio")
            if not isinstance(audio_obj, dict) or not audio_obj.get("bytes"):
                continue
            wav, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
            wav = resample_to_24k(wav, sr, cfg.sample_rate)
            wav = pad_or_trim_to_ticks(wav, cfg, max_ticks=400)
            mel = ext.extract_patches(wav, normalize=True)
            rows.append(
                {
                    "user_mel": torch.from_numpy(mel),
                    "prompt": str(r.get("prompt", "")),
                    "reference": str(r.get("reference", "")),
                }
            )
            if max_items is not None and len(rows) >= max_items:
                return rows
    return rows
