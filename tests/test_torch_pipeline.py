"""End-to-end PyTorch unit tests for JEPA-Duplex Track-A Modules 1-5.

Automatically skipped on machines without PyTorch (`pytest.importorskip("torch")`);
run on any CPU/GPU training server via `PYTHONPATH=src pytest -v tests/`.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_duplex.causal_mel import CausalMelExtractor, CausalMelExtractorNumPy
from jepa_duplex.causal_vocoder import CausalVocoder
from jepa_duplex.config import AudioConfig, ModelConfig, VocoderConfig
from jepa_duplex.model import JEPADuplexModel


def test_torch_causal_mel_matches_numpy_and_streaming() -> None:
    rng = np.random.default_rng(11)
    cfg = AudioConfig()
    pcm_np = rng.standard_normal(8 * cfg.tick_samples).astype(np.float32) * 0.25

    np_ext = CausalMelExtractorNumPy(cfg)
    ref_patches = np_ext.extract_patches(pcm_np, normalize=False)

    pt_ext = CausalMelExtractor(cfg)
    pcm_pt = torch.from_numpy(pcm_np).unsqueeze(0)
    pt_offline = pt_ext(pcm_pt, normalize=False)
    assert pt_offline.shape == (1, 8, cfg.patch_frames, cfg.n_mels)
    assert float((pt_offline[0].numpy() - ref_patches).max()) < 1e-5

    cache = pt_ext.init_cache(1, pcm_pt.device, pcm_pt.dtype)
    streamed = []
    for k in range(8):
        chunk = pcm_pt[:, k * cfg.tick_samples : (k + 1) * cfg.tick_samples]
        patch, cache = pt_ext.step_tick(chunk, cache=cache, normalize=False)
        streamed.append(patch)
    pt_stream = torch.stack(streamed, dim=1)
    assert float((pt_offline - pt_stream).abs().max().item()) < 1e-5


def test_causal_vocoder_budget_causality_and_streaming_equivalence() -> None:
    # Default Stage-0 Vocoder must sit strictly within the 2-5M parameter budget
    full_voc = CausalVocoder(VocoderConfig())
    n_params = full_voc.count_parameters()
    assert 2_000_000 <= n_params <= 5_000_000, f"Vocoder params {n_params} outside 2-5M budget"

    # Tiny Vocoder streaming-vs-batch equivalence & strict zero future lookahead
    voc = CausalVocoder(VocoderConfig(initial_channels=64)).eval()
    torch.manual_seed(0)
    mel = torch.randn(1, 4 * 8, 80)  # 4 ticks = 32 frames = 320 ms

    with torch.no_grad():
        offline = voc(mel)
        assert offline.shape == (1, 4 * 1920)

        chunks, state = [], None
        for k in range(4):
            tick_mel = mel[:, k * 8 : (k + 1) * 8, :]
            pcm_k, state = voc.step_tick(tick_mel, state=state)
            assert pcm_k.shape == (1, 1920)
            chunks.append(pcm_k)
        streamed = torch.cat(chunks, dim=1)
        assert float((offline - streamed).abs().max().item()) < 1e-5

        # Mutate ticks 2..3 -> ticks 0..1 waveform must stay strictly unchanged
        mel_mut = mel.clone()
        mel_mut[:, 16:, :] = torch.randn_like(mel_mut[:, 16:, :])
        offline_mut = voc(mel_mut)
        assert float((offline[:, : 2 * 1920] - offline_mut[:, : 2 * 1920]).abs().max().item()) < 1e-6


def test_stage_freezing_and_jepa_ema_pruning() -> None:
    cfg = ModelConfig.tiny_debug()
    model = JEPADuplexModel(cfg, enable_jepa=True)

    for stage in (1, 2, 3, 4):
        model.configure_trainable_stage(stage)
        # Deep layers L21-L32, Stage-0 Vocoder, and JEPA EMA target are ALWAYS frozen
        assert all(not p.requires_grad for p in model.backbone.deep_layers.parameters())
        assert all(not p.requires_grad for p in model.vocoder.parameters())
        assert model.jepa is not None
        assert all(not p.requires_grad for p in model.jepa.ema_shallow_layers.parameters())
        assert all(not p.requires_grad for p in model.jepa.ema_linear_user.parameters())

    # Stage 1 forward/backward + EMA update + zero-overhead pruning
    model.configure_trainable_stage(1)
    ema_before = model.jepa.ema_linear_user.weight.detach().clone()
    with torch.no_grad():
        model.frontend.linear_user.weight.add_(0.5)
    model.update_jepa_ema()
    ema_after = model.jepa.ema_linear_user.weight.detach()
    assert float((ema_after - ema_before).abs().max().item()) > 0.0

    model.prune_jepa_for_inference()
    assert model.jepa is None


@pytest.mark.parametrize(
    "head_type,use_lookback",
    [
        ("mlp", False),
        ("temporal", False),
        ("temporal", True),
    ],
)
def test_meanflow_jvp_loss_and_sampling(head_type: str, use_lookback: bool) -> None:
    torch.manual_seed(3)
    cfg = ModelConfig.tiny_debug()
    cfg.meanflow_head_type = head_type  # type: ignore[assignment]
    cfg.meanflow_use_lookback = use_lookback

    model = JEPADuplexModel(cfg, enable_jepa=False)
    model.configure_trainable_stage(2)

    bsz, seq_ticks = 2, 6
    h_k = torch.randn(bsz, seq_ticks, cfg.hidden_dim, requires_grad=True)
    z_emb = torch.randn(bsz, seq_ticks, cfg.hidden_dim)
    target_mel = torch.randn(bsz, seq_ticks, cfg.audio.patch_frames, cfg.audio.n_mels)
    act_mask = torch.ones(bsz, seq_ticks)
    act_mask[:, -1] = 0.0

    out = model.meanflow.compute_loss(h_k, z_emb, target_mel, activity_mask=act_mask)
    loss = out["loss_mf"] + 0.1 * out["loss_spectral"]
    assert torch.isfinite(loss)
    loss.backward()
    assert h_k.grad is not None and torch.isfinite(h_k.grad).all()

    model.eval()
    for n_steps in (1, 2, 4):
        sample = model.meanflow.sample(h_k[:, 0].detach(), z_emb[:, 0], n_steps=n_steps)
        assert sample.shape == (bsz, cfg.audio.patch_frames, cfg.audio.n_mels)
        assert torch.isfinite(sample).all()


def test_full_duplex_stage3_train_and_streaming_infer_ticks() -> None:
    torch.manual_seed(9)
    cfg = ModelConfig.tiny_debug()
    model = JEPADuplexModel(cfg, enable_jepa=True)
    model.configure_trainable_stage(3)

    bsz, k_ticks = 2, 8
    clean_user = torch.randn(bsz, k_ticks, 8, 80) * 0.5
    target_sys = torch.randn(bsz, k_ticks, 8, 80) * 0.5
    sys_prev = torch.zeros_like(target_sys)
    sys_prev[:, 1:] = target_sys[:, :-1]
    user_mic = clean_user + 0.2 * sys_prev
    target_text = torch.randint(0, cfg.vocab_size, (bsz, k_ticks))
    text_prev = torch.full_like(target_text, cfg.eop_token_id)
    text_prev[:, 1:] = target_text[:, :-1]

    losses = model.forward_train(
        user_mel=user_mic,
        sys_prev_mel=sys_prev,
        text_prev_ids=text_prev,
        target_text_ids=target_text,
        target_sys_mel=target_sys,
        target_activity=torch.ones(bsz, k_ticks),
        target_turn=torch.randint(0, cfg.turn_num_classes, (bsz, k_ticks)),
        clean_user_mel=clean_user,
        valid_mask=torch.ones(bsz, k_ticks),
        sys_history_noise_std=0.05,
        use_jepa=True,
    )
    assert torch.isfinite(losses["loss_total"])
    losses["loss_total"].backward()
    model.update_jepa_ema()
    model.prune_jepa_for_inference()

    # Streaming 5 ticks (400 ms) closed-loop check
    model.eval()
    state = model.init_streaming_state(device=torch.device("cpu"))
    for step_idx in range(5):
        mic_pcm = torch.randn(1, cfg.audio.tick_samples) * 0.1
        played_pcm, z_k, action, state = model.infer_tick(mic_pcm, state, meanflow_steps=1)
        assert played_pcm.shape == (cfg.audio.tick_samples,)
        assert 0 <= z_k < cfg.vocab_size
        assert action in {"SPEAK", "FADE_OUT_STOP", "SILENT"}
        assert state.kv_cache is not None
        assert len(state.kv_cache) == cfg.num_layers
        assert state.kv_cache[0][0].shape[2] == step_idx + 1
