"""Pure-NumPy causality, streaming equivalence, MVN, and PlaybackController tests.

Runs locally without PyTorch (`PYTHONPATH=src pytest -v tests/`).
"""

from __future__ import annotations

import numpy as np
import pytest

from jepa_duplex.causal_mel import CausalMelExtractorNumPy, PerBinMVN
from jepa_duplex.config import AudioConfig, VocoderConfig
from jepa_duplex.playback import PlaybackConfig, PlaybackController


def test_audio_and_vocoder_config_invariants() -> None:
    cfg = AudioConfig()
    assert cfg.sample_rate == 24_000
    assert cfg.n_fft == 512
    assert cfg.win_length == 480
    assert cfg.hop_length == 240
    assert cfg.n_mels == 80
    assert cfg.patch_frames == 8
    assert cfg.tick_samples == 1920
    assert cfg.history_samples == 240
    assert cfg.patch_dim == 640
    assert cfg.tick_hz == pytest.approx(12.5)

    vcfg = VocoderConfig()
    upsample_prod = 1
    for r in vcfg.upsample_rates:
        upsample_prod *= r
    assert upsample_prod == cfg.hop_length
    for r, k in zip(vcfg.upsample_rates, vcfg.upsample_kernel_sizes):
        assert k == 2 * r


def test_causal_mel_zero_future_lookahead() -> None:
    """Mutating audio strictly after tick 5 (400 ms) must not alter ticks 0..4."""
    rng = np.random.default_rng(42)
    cfg = AudioConfig()
    ext = CausalMelExtractorNumPy(cfg)

    n_ticks = 10
    pcm_a = rng.standard_normal(n_ticks * cfg.tick_samples).astype(np.float32) * 0.2
    pcm_b = pcm_a.copy()
    cutoff = 5 * cfg.tick_samples
    pcm_b[cutoff:] = rng.standard_normal(pcm_b.shape[0] - cutoff).astype(np.float32) * 0.8

    mel_a = ext.extract_patches(pcm_a)
    mel_b = ext.extract_patches(pcm_b)

    assert mel_a.shape == (n_ticks, cfg.patch_frames, cfg.n_mels)
    np.testing.assert_array_equal(mel_a[:5], mel_b[:5])
    assert float(np.max(np.abs(mel_a[5:] - mel_b[5:]))) > 1e-2


def test_causal_mel_streaming_matches_offline_batch() -> None:
    """Tick-by-tick streaming extraction must match offline batch extraction to < 1e-6."""
    rng = np.random.default_rng(7)
    cfg = AudioConfig()
    t = np.arange(12 * cfg.tick_samples, dtype=np.float32) / cfg.sample_rate
    pcm = (
        0.3 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 660.0 * t)
        + 0.05 * rng.standard_normal(t.shape[0]).astype(np.float32)
    ).astype(np.float32)

    raw_ext = CausalMelExtractorNumPy(cfg)
    raw_batch = raw_ext.extract_patches(pcm, normalize=False)
    mvn = CausalMelExtractorNumPy.fit_mvn_from_mels([raw_batch])

    for normalize in (False, True):
        ext = CausalMelExtractorNumPy(cfg, mvn=mvn)
        offline = ext.extract_patches(pcm, normalize=normalize)

        cache = ext.init_cache()
        streamed = []
        for k in range(12):
            chunk = pcm[k * cfg.tick_samples : (k + 1) * cfg.tick_samples]
            patch, cache = ext.step_tick(chunk, cache=cache, normalize=normalize)
            assert patch.shape == (cfg.patch_frames, cfg.n_mels)
            assert cache.shape == (cfg.history_samples,)
            streamed.append(patch)

        streamed_arr = np.stack(streamed, axis=0)
        max_diff = float(np.max(np.abs(offline - streamed_arr)))
        assert max_diff < 1e-6, f"normalize={normalize} streaming diff too large: {max_diff}"


def test_per_bin_mvn_fit_normalize_denormalize_and_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(123)
    cfg = AudioConfig()
    # Build two utterances with distinct silent tails that should be excluded by active_masks
    active_mels = rng.normal(loc=-4.0, scale=2.0, size=(10, cfg.patch_frames, cfg.n_mels)).astype(np.float32)
    silent_mels = np.full((5, cfg.patch_frames, cfg.n_mels), -11.5, dtype=np.float32)
    combined = np.concatenate([active_mels, silent_mels], axis=0)
    mask = np.concatenate(
        [
            np.ones((10, cfg.patch_frames), dtype=bool),
            np.zeros((5, cfg.patch_frames), dtype=bool),
        ],
        axis=0,
    )

    mvn = CausalMelExtractorNumPy.fit_mvn_from_mels([combined], active_masks=[mask])
    normed = mvn.normalize(active_mels)
    assert np.allclose(normed.mean(axis=(0, 1)), 0.0, atol=1e-4)
    assert np.allclose(normed.std(axis=(0, 1)), 1.0, atol=1e-4)

    recovered = mvn.denormalize(normed)
    assert float(np.max(np.abs(recovered - active_mels))) < 1e-5

    out_path = str(tmp_path / "mvn.npz")
    mvn.save(out_path)
    loaded = PerBinMVN.load(out_path)
    np.testing.assert_allclose(loaded.mean, mvn.mean, atol=1e-6)
    np.testing.assert_allclose(loaded.std, mvn.std, atol=1e-6)


def test_playback_controller_sustained_vowel_and_barge_in_feedback() -> None:
    """Verify:
    1) Sustained speech continues across <text_pad> ticks while p_activity >= 0.5.
    2) User barge-in (p_turn_yield >= 0.6) fades out first 8 ms, zeros the rest,
       and feeds clean silence_mel (never unplayed candidate_mel) to Linear_sys.
    3) Subsequent quiet tick outputs SILENT + all-zero PCM + silence_mel.
    """
    silence_vec = np.full((8, 80), -2.5, dtype=np.float32)
    cfg = PlaybackConfig(fade_samples=192, activity_threshold=0.5, yield_threshold=0.6)
    ctrl = PlaybackController(cfg=cfg, silence_mel_patch=silence_vec)

    cand_pcm = np.ones(1920, dtype=np.float32) * 0.5
    cand_mel = np.ones((8, 80), dtype=np.float32) * 1.25

    # Tick 0: onset -> SPEAK with 8 ms fade-in
    played0, fb0, act0 = ctrl.step(cand_pcm, cand_mel, p_activity=0.92, p_turn_yield=0.05)
    assert act0 == "SPEAK"
    assert ctrl.is_playing is True
    assert played0[0] < 0.01
    np.testing.assert_allclose(played0[192:], cand_pcm[192:], atol=1e-6)
    np.testing.assert_array_equal(fb0, cand_mel)

    # Tick 1: sustained vowel during <text_pad> -> stays SPEAK with zero seam attenuation
    played1, fb1, act1 = ctrl.step(cand_pcm, cand_mel, p_activity=0.88, p_turn_yield=0.10)
    assert act1 == "SPEAK"
    np.testing.assert_array_equal(played1, cand_pcm)
    np.testing.assert_array_equal(fb1, cand_mel)

    # Tick 2: true user barge-in -> FADE_OUT_STOP + silence_mel feedback invariant
    played2, fb2, act2 = ctrl.step(cand_pcm, cand_mel, p_activity=0.85, p_turn_yield=0.82)
    assert act2 == "FADE_OUT_STOP"
    assert ctrl.is_playing is False
    assert played2[0] > 0.49
    assert played2[191] < 0.01
    np.testing.assert_array_equal(played2[192:], np.zeros(1920 - 192, dtype=np.float32))
    np.testing.assert_array_equal(fb2, silence_vec)

    # Tick 3: quiet tick after stop -> SILENT
    played3, fb3, act3 = ctrl.step(cand_pcm, cand_mel, p_activity=0.12, p_turn_yield=0.05)
    assert act3 == "SILENT"
    np.testing.assert_array_equal(played3, np.zeros(1920, dtype=np.float32))
    np.testing.assert_array_equal(fb3, silence_vec)
