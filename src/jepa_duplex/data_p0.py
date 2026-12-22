"""P0-3 Dataset utilities: LibriSpeech (12.5 Hz 24 kHz Causal Mel), fast seek-based MUSAN
noise mixing, spike-safe Per-Bin MVN, length-bucketed batching, clean VAD, and VoiceBench.
"""

from __future__ import annotations

import glob
import io
import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset, Sampler

from .causal_mel import CausalMelExtractorNumPy, PerBinMVN
from .config import AudioConfig
from .dist_utils import shard_batches_for_rank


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


def stabilize_mvn(mvn: PerBinMVN, min_std: float = 0.5) -> PerBinMVN:
    """Clamp per-bin std floor so empty 8-12 kHz bands on 16 kHz upsampled speech never spike."""
    return PerBinMVN(
        mean=mvn.mean.astype(np.float32, copy=True),
        std=np.maximum(mvn.std.astype(np.float32, copy=True), min_std),
    )


@dataclass
class UtteranceItem:
    audio_path: str
    text: str
    utt_id: str
    byte_size: int = 0
    start_sec: float = 0.0
    dur_sec: float = 0.0  # <= 0.0 reads the entire file; > 0.0 uses O(1) seek crop

    @property
    def sort_length(self) -> int:
        if self.dur_sec > 0.0:
            return int(round(self.dur_sec * 32_000))
        return self.byte_size


def read_utterance_waveform(item: UtteranceItem) -> Tuple[np.ndarray, int]:
    """Read full utterance or zero-copy `(start_sec, dur_sec)` seek slice from disk."""
    if item.dur_sec <= 0.0 and item.start_sec <= 0.0:
        try:
            wav, sr = sf.read(item.audio_path, dtype="float32")
            return wav, int(sr)
        except Exception:
            import torchaudio

            t_wav, sr = torchaudio.load(item.audio_path)
            return t_wav.mean(dim=0).numpy().astype(np.float32), int(sr)

    try:
        with sf.SoundFile(item.audio_path, "r") as f:
            sr = int(f.samplerate)
            total_frames = int(f.frames)
            start_frame = max(0, min(total_frames, int(round(item.start_sec * sr))))
            if item.dur_sec > 0.0:
                n_frames = max(1, min(total_frames - start_frame, int(round(item.dur_sec * sr))))
            else:
                n_frames = max(1, total_frames - start_frame)
            if n_frames <= 0 or start_frame >= total_frames:
                return np.zeros(max(1, sr // 2), dtype=np.float32), sr
            f.seek(start_frame)
            wav = f.read(n_frames, dtype="float32")
            return wav, sr
    except Exception:
        import torchaudio

        info = torchaudio.info(item.audio_path)
        sr = int(info.sample_rate)
        start_frame = max(0, int(round(item.start_sec * sr)))
        num_frames = int(round(item.dur_sec * sr)) if item.dur_sec > 0.0 else -1
        t_wav, sr = torchaudio.load(item.audio_path, frame_offset=start_frame, num_frames=num_frames)
        return t_wav.mean(dim=0).numpy().astype(np.float32), int(sr)


def load_jsonl_manifest(manifest_path: str, strip_text: bool = False) -> List[UtteranceItem]:
    """Load generic JSONL manifest `{audio_path, text, utt_id, start_sec?, dur_sec?, byte_size?}`."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"JSONL manifest not found: {p}")
    base_dir = p.parent
    items: List[UtteranceItem] = []
    with p.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            raw_ap = d.get("audio_path") or d.get("wav_path")
            if not raw_ap:
                raise KeyError(f"Manifest entry missing 'audio_path'/'wav_path': {d}")
            apath = str(raw_ap)
            if not os.path.isabs(apath):
                apath = str((base_dir / apath).resolve())
            raw_txt = "" if strip_text else normalize_english_text(str(d.get("text", "")))
            uid = str(d.get("utt_id", f"{p.stem}_{idx:08d}"))
            st_s = float(d.get("start_sec", 0.0))
            dur_s = float(d.get("dur_sec", 0.0))
            bsize = int(d.get("byte_size", 0))
            if bsize <= 0 and dur_s > 0.0:
                bsize = int(round(dur_s * 32_000))
            elif bsize <= 0 and os.path.exists(apath):
                bsize = os.path.getsize(apath)
            items.append(
                UtteranceItem(
                    audio_path=apath,
                    text=raw_txt,
                    utt_id=uid,
                    byte_size=bsize,
                    start_sec=st_s,
                    dur_sec=dur_s,
                )
            )
    if not items:
        raise RuntimeError(f"Loaded 0 items from JSONL manifest: {p}")
    return items


def load_jsonl_manifests(manifest_paths: List[str], strip_text: bool = False) -> List[UtteranceItem]:
    all_items: List[UtteranceItem] = []
    for mp in manifest_paths:
        mp = mp.strip()
        if mp:
            all_items.extend(load_jsonl_manifest(mp, strip_text=strip_text))
    return all_items


def load_librispeech_manifest(librispeech_root: str, split: str) -> List[UtteranceItem]:
    """Parse LibriSpeech `{split}/**/*.trans.txt` into sorted UtteranceItems."""
    split_dir = Path(librispeech_root) / split
    if not split_dir.exists():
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
                    items.append(UtteranceItem(str(flac_path), transcript, utt_id, flac_path.stat().st_size))
    if not items:
        raise RuntimeError(f"Loaded 0 utterances from {split_dir}")
    return items


def load_librispeech_splits(librispeech_root: str, splits: List[str]) -> List[UtteranceItem]:
    """Concatenate one or more LibriSpeech splits (e.g. train-clean-100 + train-clean-360)."""
    all_items: List[UtteranceItem] = []
    for sp in splits:
        sp = sp.strip()
        if sp:
            all_items.extend(load_librispeech_manifest(librispeech_root, sp))
    return all_items


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Groups similar-length utterances into mega-buckets before forming mini-batches.

    Eliminates ~2x right-padding waste and lowers peak GPU memory without losing epoch randomness.
    """

    def __init__(
        self,
        lengths: List[int],
        batch_size: int,
        drop_last: bool = True,
        mega_bucket_mult: int = 32,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.mega_bucket_size = max(batch_size * mega_bucket_mult, batch_size)
        self.seed = seed
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _total_batches(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __len__(self) -> int:
        tot = self._total_batches()
        if self.world_size <= 1:
            return tot
        if self.drop_last and tot >= self.world_size:
            return tot // self.world_size
        return (tot + self.world_size - 1) // self.world_size

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        batches: List[List[int]] = []
        for start in range(0, len(indices), self.mega_bucket_size):
            chunk = indices[start : start + self.mega_bucket_size]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, len(chunk), self.batch_size):
                b = chunk[b_start : b_start + self.batch_size]
                if len(b) == self.batch_size or not self.drop_last:
                    batches.append(b)
        rng.shuffle(batches)
        yield from shard_batches_for_rank(batches, self.rank, self.world_size, drop_last=self.drop_last)


class MusanNoisePool:
    """Fast partial-read MUSAN non-speech noise & music pool.

    Uses `sf.SoundFile` seek+read to read ONLY the required crop (~5-20 s) instead
    of decoding multi-minute WAV files, giving ~10x faster CPU DataLoader throughput.
    """

    def __init__(
        self,
        musan_root: Optional[str],
        target_sr: int = 24_000,
        split: str = "all",
        eval_frac: float = 0.15,
        split_seed: int = 2026,
    ):
        self.target_sr = target_sr
        self.split = split
        self.files: List[str] = []
        if musan_root is None:
            return
        root = Path(musan_root)
        if (root / "musan").is_dir():
            root = root / "musan"
        for sub in ("noise", "music"):
            sub_dir = root / sub
            if sub_dir.is_dir():
                sub_files = sorted(str(p) for p in sub_dir.rglob("*.wav"))
                if split == "all" or len(sub_files) < 2:
                    self.files.extend(sub_files)
                else:
                    order = list(range(len(sub_files)))
                    random.Random(f"{split_seed}_{sub}").shuffle(order)
                    n_eval = max(1, int(round(len(sub_files) * eval_frac)))
                    eval_set = {order[i] for i in range(n_eval)}
                    if split == "eval":
                        self.files.extend(sub_files[i] for i in sorted(eval_set))
                    elif split == "train":
                        self.files.extend(sub_files[i] for i in range(len(sub_files)) if i not in eval_set)
                    else:
                        raise ValueError(f"Unsupported MusanNoisePool split '{split}' (expected all|train|eval)")

    def __len__(self) -> int:
        return len(self.files)

    def mix_noise(
        self,
        clean_wav: np.ndarray,
        snr_db: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Mix a random MUSAN noise crop into clean_wav at target SNR (dB)."""
        target_len = clean_wav.shape[0]
        if not self.files:
            sig_power = float(np.mean(clean_wav.astype(np.float64) ** 2)) + 1e-8
            noise = rng.standard_normal(target_len).astype(np.float32)
            noise_power = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-8
            scale = math.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
            return np.clip(clean_wav + noise * scale, -1.0, 1.0).astype(np.float32)

        n_path = self.files[int(rng.integers(0, len(self.files)))]
        with sf.SoundFile(n_path, "r") as f:
            sr = int(f.samplerate)
            total_frames = int(f.frames)
            need_orig = int(math.ceil(target_len * sr / float(self.target_sr))) + 64
            if total_frames > need_orig:
                start_orig = int(rng.integers(0, total_frames - need_orig + 1))
                f.seek(start_orig)
                noise_raw = f.read(need_orig, dtype="float32")
            else:
                noise_raw = f.read(total_frames, dtype="float32")

        noise = resample_to_24k(noise_raw, sr, self.target_sr)
        if noise.shape[0] < target_len:
            reps = (target_len // max(noise.shape[0], 1)) + 1
            noise = np.tile(noise, reps)[:target_len]
        else:
            noise = noise[:target_len]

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
    min_std: float = 0.5,
    vocos_dir: Optional[str] = None,
) -> PerBinMVN:
    """Compute or reload shared global Per-Bin MVN stats (supporting both CausalMel and VocosMel)."""
    if os.path.exists(mvn_path):
        loaded = PerBinMVN.load(mvn_path)
        if loaded.mean.shape[0] == cfg.n_mels:
            return stabilize_mvn(loaded, min_std=min_std)

    if cfg.use_vocos_extractor and vocos_dir:
        from .data_p0_tts import VocosMelHelper

        os.makedirs(os.path.dirname(os.path.abspath(mvn_path)), exist_ok=True)
        rng = random.Random(seed)
        chosen = items if len(items) <= num_samples else rng.sample(items, num_samples)
        helper = VocosMelHelper(vocos_dir, device=torch.device("cpu"), patch_frames=cfg.patch_frames)
        max_t = max(120, int(round(20.0 * cfg.tick_hz)))
        chunks: List[np.ndarray] = []
        for item in chosen:
            wav, sr = read_utterance_waveform(item)
            wav = resample_to_24k(wav, sr, cfg.sample_rate)
            patches = helper.wav_to_patches(wav, max_ticks=max_t)
            chunks.append(patches.reshape(-1, cfg.n_mels).astype(np.float64))
        stacked = np.concatenate(chunks, axis=0)
        mvn = PerBinMVN(
            mean=stacked.mean(axis=0).astype(np.float32),
            std=np.maximum(stacked.std(axis=0), min_std).astype(np.float32),
        )
        mvn.save(mvn_path)
        return mvn

    os.makedirs(os.path.dirname(os.path.abspath(mvn_path)), exist_ok=True)
    rng = random.Random(seed)
    chosen = items if len(items) <= num_samples else rng.sample(items, num_samples)
    ext = CausalMelExtractorNumPy(cfg)
    max_t = max(120, int(round(20.0 * cfg.tick_hz)))

    mels: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    for item in chosen:
        wav, sr = read_utterance_waveform(item)
        wav = resample_to_24k(wav, sr, cfg.sample_rate)
        wav = pad_or_trim_to_ticks(wav, cfg, max_ticks=max_t)
        mel = ext.extract_patches(wav, normalize=False)
        vad = compute_tick_vad(wav, cfg)
        mels.append(mel)
        masks.append(np.repeat(vad[:, None], cfg.patch_frames, axis=1))

    mvn = stabilize_mvn(CausalMelExtractorNumPy.fit_mvn_from_mels(mels, active_masks=masks), min_std=min_std)
    mvn.save(mvn_path)
    return mvn


class P0ASRDataset(Dataset):
    """ASR / Unlabeled-Audio dataset yielding paired (noisy_mic_mel, clean_user_mel, clean_vad, text)."""

    def __init__(
        self,
        items: List[UtteranceItem],
        mvn: PerBinMVN,
        cfg: AudioConfig = AudioConfig(),
        noise_pool: Optional[MusanNoisePool] = None,
        p_noise: float = 0.0,
        snr_range: Tuple[float, float] = (0.0, 20.0),
        fixed_eval_snr_db: Optional[float] = None,
        max_ticks: Optional[int] = None,
        max_audio_sec: float = 20.0,
        mel_clip: float = 5.0,
        eval_seed: int = 1234,
        train_seed: int = 42,
        audio_mask_ratio: float = 0.0,
        audio_mask_max_span: int = 3,
        vocos_dir: Optional[str] = None,
    ):
        self.items = items
        self.cfg = cfg
        self.mvn = stabilize_mvn(mvn, min_std=0.25 if cfg.use_vocos_extractor else 0.5)
        self.ext = CausalMelExtractorNumPy(cfg, mvn=self.mvn)
        self.vocos_dir = vocos_dir if (cfg.use_vocos_extractor and vocos_dir) else None
        self._vocos_helper = None
        self.noise_pool = noise_pool
        self.p_noise = p_noise
        self.snr_range = snr_range
        self.fixed_eval_snr_db = fixed_eval_snr_db
        self.max_ticks = int(max_ticks) if max_ticks is not None else max(64, int(round(max_audio_sec * cfg.tick_hz)))
        self.mel_clip = mel_clip
        self.eval_seed = eval_seed
        self.train_seed = int(train_seed)
        self.audio_mask_ratio = float(audio_mask_ratio)
        self.audio_mask_max_span = max(1, int(audio_mask_max_span))
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_vocos_helper(self):
        if self._vocos_helper is None:
            from .data_p0_tts import VocosMelHelper

            assert self.vocos_dir is not None
            self._vocos_helper = VocosMelHelper(
                self.vocos_dir, device=torch.device("cpu"), patch_frames=self.cfg.patch_frames
            )
        return self._vocos_helper

    def _extract_clipped(self, wav: np.ndarray) -> np.ndarray:
        if self.vocos_dir is not None:
            raw = self._get_vocos_helper().wav_to_patches(wav, max_ticks=self.max_ticks)
            mel = self.mvn.normalize(raw)
        else:
            mel = self.ext.extract_patches(wav, normalize=True)
        if self.mel_clip > 0:
            mel = np.clip(mel, -self.mel_clip, self.mel_clip)
        return mel.astype(np.float32)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.items[idx]
        wav, sr = read_utterance_waveform(item)
        clean_wav = resample_to_24k(wav, sr, self.cfg.sample_rate)
        clean_wav = pad_or_trim_to_ticks(clean_wav, self.cfg, max_ticks=self.max_ticks)

        vad_ticks = compute_tick_vad(clean_wav, self.cfg)
        clean_mel = self._extract_clipped(clean_wav)
        if vad_ticks.shape[0] != clean_mel.shape[0]:
            k_m = clean_mel.shape[0]
            if vad_ticks.shape[0] > k_m:
                vad_ticks = vad_ticks[:k_m]
            else:
                vad_ticks = np.pad(vad_ticks, (0, k_m - vad_ticks.shape[0]), mode="edge")
        is_noisy = False

        if self.fixed_eval_snr_db is not None and self.noise_pool is not None:
            rng = np.random.default_rng(self.eval_seed + idx)
            noisy_wav = self.noise_pool.mix_noise(clean_wav, self.fixed_eval_snr_db, rng)
            user_mel = self._extract_clipped(noisy_wav)
            is_noisy = True
        elif self.p_noise > 0.0 and self.noise_pool is not None:
            # Deterministic per-(seed, epoch, idx) RNG so every experimental arm sees
            # bit-for-bit identical MUSAN noise decisions, files, crops, and SNRs!
            rng = np.random.default_rng([self.train_seed, self.epoch, idx])
            if float(rng.random()) < self.p_noise:
                snr_db = float(rng.uniform(self.snr_range[0], self.snr_range[1]))
                noisy_wav = self.noise_pool.mix_noise(clean_wav, snr_db, rng)
                user_mel = self._extract_clipped(noisy_wav)
                is_noisy = True
            else:
                user_mel = clean_mel
        else:
            user_mel = clean_mel

        k_ticks = int(user_mel.shape[0])
        tick_mask = np.zeros(k_ticks, dtype=bool)
        if self.audio_mask_ratio > 0.0 and self.fixed_eval_snr_db is None and k_ticks >= 2:
            # Separate deterministic RNG so masked control (A-mask) & Masked Denoising JEPA
            # receive bit-for-bit identical temporal tick masks on every utterance and epoch!
            mrng = np.random.default_rng([self.train_seed + 7777, self.epoch, idx])
            target_masked = max(1, min(k_ticks - 1, int(round(k_ticks * self.audio_mask_ratio))))
            for _ in range(k_ticks * 2):
                if int(tick_mask.sum()) >= target_masked:
                    break
                span = int(mrng.integers(1, self.audio_mask_max_span + 1))
                start = int(mrng.integers(0, k_ticks))
                tick_mask[start : min(k_ticks, start + span)] = True
            if tick_mask.all():
                tick_mask[0] = False
            user_mel = user_mel.copy()
            user_mel[tick_mask] = 0.0

        return {
            "user_mel": torch.from_numpy(user_mel),
            "clean_mel": torch.from_numpy(clean_mel),
            "vad_ticks": torch.from_numpy(vad_ticks),
            "audio_masked": torch.from_numpy(tick_mask),
            "is_noisy": is_noisy,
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
    masked_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
    is_noisy = torch.zeros((bsz,), dtype=torch.bool)

    for i, b in enumerate(batch):
        k = lens[i]
        user_mel[i, :k] = b["user_mel"]    # type: ignore[assignment]
        clean_mel[i, :k] = b["clean_mel"]  # type: ignore[assignment]
        vad_ticks[i, :k] = b["vad_ticks"]  # type: ignore[assignment]
        valid_mask[i, :k] = True
        if "audio_masked" in b:
            masked_mask[i, :k] = b["audio_masked"]  # type: ignore[assignment]
        if "is_noisy" in b:
            is_noisy[i] = bool(b["is_noisy"])

    return {
        "user_mel": user_mel,
        "clean_mel": clean_mel,
        "vad_ticks": vad_ticks,
        "audio_lens": torch.tensor(lens, dtype=torch.long),
        "audio_valid_mask": valid_mask,
        "audio_masked_mask": masked_mask,
        "is_noisy": is_noisy,
        "texts": [str(b["text"]) for b in batch],
        "utt_ids": [str(b["utt_id"]) for b in batch],
    }


def load_voicebench_subset(
    voicebench_dir: str,
    subset: str,
    mvn: PerBinMVN,
    cfg: AudioConfig = AudioConfig(),
    max_items: Optional[int] = None,
    mel_clip: float = 5.0,
    vocos_dir: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Load VoiceBench Spoken QA parquet subset (e.g. `openbookqa`, `sd-qa`)."""
    parquet_files = sorted(glob.glob(os.path.join(voicebench_dir, subset, "*.parquet")))
    if not parquet_files:
        return []
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return []

    use_vocos = bool(cfg.use_vocos_extractor and vocos_dir)
    mvn_s = stabilize_mvn(mvn, min_std=0.25 if use_vocos else 0.5)
    ext = CausalMelExtractorNumPy(cfg, mvn=mvn_s)
    vocos_helper = None
    if use_vocos and vocos_dir:
        from .data_p0_tts import VocosMelHelper

        vocos_helper = VocosMelHelper(vocos_dir, device=torch.device("cpu"), patch_frames=cfg.patch_frames)
    max_t = max(200, int(round(32.0 * cfg.tick_hz)))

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
            wav = pad_or_trim_to_ticks(wav, cfg, max_ticks=max_t)
            if vocos_helper is not None:
                raw_m = vocos_helper.wav_to_patches(wav, max_ticks=max_t)
                mel = np.clip(mvn_s.normalize(raw_m), -mel_clip, mel_clip).astype(np.float32)
            else:
                mel = np.clip(ext.extract_patches(wav, normalize=True), -mel_clip, mel_clip)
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
