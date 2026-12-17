"""Module 5B: Full-Duplex Playback Controller & Actual-Playback Feedback Manager.

Pure-NumPy / framework-agnostic state machine (plus PyTorch convenience wrapper)
that coordinates:
  1. Speech Activity Head probability (p_act) -> keeps sustained vowels / laughter
     alive even when Text Head emits `<text_pad>`.
  2. Turn-taking Head decision (p_turn_yield) -> immediately fades out & stops
     playback upon true user barge-in while ignoring passive backchannels.
  3. Actual-playback feedback invariant -> ONLY audio actually emitted to the
     speaker is fed back to `Linear_sys` on tick k+1; cancelled/muted ticks feed
     clean silence Mel so the anti-echo branch is never poisoned by unplayed audio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class PlaybackConfig:
    tick_samples: int = 1920           # 24 kHz * 80 ms
    patch_frames: int = 8
    n_mels: int = 80
    fade_samples: int = 192            # 8 ms cosine fade-out / fade-in to prevent clicks
    activity_threshold: float = 0.5
    yield_threshold: float = 0.6
    silent_mel_value: float = 0.0      # Normalized silence Mel value (or precomputed silence bin vector)


class PlaybackController:
    """Real-time tick-by-tick Playback Controller (Module 5B)."""

    def __init__(self, cfg: PlaybackConfig = PlaybackConfig(), silence_mel_patch: np.ndarray | None = None):
        self.cfg = cfg
        self.is_playing: bool = False
        if silence_mel_patch is not None:
            self.silence_mel = np.asarray(silence_mel_patch, dtype=np.float32).reshape(
                cfg.patch_frames, cfg.n_mels
            )
        else:
            self.silence_mel = np.full(
                (cfg.patch_frames, cfg.n_mels), cfg.silent_mel_value, dtype=np.float32
            )

        # Precompute raised-cosine fade curves
        n = np.arange(cfg.fade_samples, dtype=np.float32)
        self._fade_out = 0.5 * (1.0 + np.cos(np.pi * (n + 0.5) / cfg.fade_samples))
        self._fade_in = 1.0 - self._fade_out

    def reset(self) -> None:
        self.is_playing = False

    def step(
        self,
        candidate_pcm: np.ndarray,
        candidate_mel: np.ndarray,
        p_activity: float,
        p_turn_yield: float,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Decide actual 80 ms PCM playback & exact next-tick Mel feedback.

        Args:
            candidate_pcm: [1920] float32 candidate audio from CausalVocoder.
            candidate_mel: [8, 80] float32 predicted normalized Mel from MeanFlow.
            p_activity:    Scalar P(system speaking) from Speech Activity Head.
            p_turn_yield:  Scalar P(YIELD_INTERRUPT) from Turn-taking Head.

        Returns:
            played_pcm:   [1920] float32 audio sent to speaker.
            feedback_mel: [8, 80] float32 Mel fed to next tick's `Linear_sys`.
            action:       One of {"SPEAK", "FADE_OUT_STOP", "SILENT"}.
        """
        candidate_pcm = np.asarray(candidate_pcm, dtype=np.float32)
        candidate_mel = np.asarray(candidate_mel, dtype=np.float32)
        assert candidate_pcm.shape == (self.cfg.tick_samples,)
        assert candidate_mel.shape == (self.cfg.patch_frames, self.cfg.n_mels)

        interrupted = p_turn_yield >= self.cfg.yield_threshold
        wants_speak = (p_activity >= self.cfg.activity_threshold) and not interrupted

        if wants_speak:
            played = candidate_pcm.copy()
            if not self.is_playing and self.cfg.fade_samples > 0:
                played[: self.cfg.fade_samples] *= self._fade_in
            self.is_playing = True
            return played, candidate_mel.copy(), "SPEAK"

        if self.is_playing:
            # Smoothly fade out the first 8 ms to avoid audible clicks, then zero the rest
            played = np.zeros_like(candidate_pcm)
            f = self.cfg.fade_samples
            if f > 0:
                played[:f] = candidate_pcm[:f] * self._fade_out
            self.is_playing = False
            # Cancelled chunk is predominantly silent -> feed clean silence reference next tick
            return played, self.silence_mel.copy(), "FADE_OUT_STOP"

        return np.zeros_like(candidate_pcm), self.silence_mel.copy(), "SILENT"
