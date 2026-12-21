"""Comprehensive unit tests for Large-Scale Dual-Track Upgrades & Reviewer P0-1/P0-2 fixes."""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import soundfile as sf
import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from build_large_scale_manifests import build_librilight_manifest
from extract_omni_backbone import extract_omni_thinker
from jepa_duplex.causal_mel import PerBinMVN
from jepa_duplex.config import AudioConfig
from jepa_duplex.data_p0 import (
    LengthBucketBatchSampler,
    MusanNoisePool,
    P0ASRDataset,
    UtteranceItem,
    load_jsonl_manifest,
    read_utterance_waveform,
)
from jepa_duplex.dist_utils import (
    DistInfo,
    allreduce_trainable_grads,
    broadcast_trainable_and_ema,
    cleanup_distributed,
    init_distributed,
)
from jepa_duplex.qwen_p0_asr import QwenEncoderFreeModel, QwenP0Config
from jepa_duplex.qwen_p0_tts import QwenCodecFreeTTSModel, QwenTTSConfig, haar_coarse_mel


def _create_tiny_qwen_dir(tmpdir: str) -> str:
    cfg = Qwen2Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(tmpdir)
    # Build minimal fast tokenizer or byte-level stub via PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "<|im_start|>": 3,
        "<|im_end|>": 4,
        "user": 5,
        "assistant": 6,
        "hello": 7,
        "world": 8,
    }
    for idx in range(9, 512):
        vocab[f"tok{idx}"] = idx
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    fast_tok.save_pretrained(tmpdir)
    return tmpdir


def test_p0_1_zero_phantom_model_deepcopy(tmpdir: str) -> None:
    qdir = _create_tiny_qwen_dir(os.path.join(tmpdir, "tiny_qwen"))
    gc.collect()
    base_asr_cnt = sum(1 for o in gc.get_objects() if type(o) is QwenEncoderFreeModel)
    base_tts_cnt = sum(1 for o in gc.get_objects() if type(o) is QwenCodecFreeTTSModel)

    for mode in ("mid_linear", "mlp", "upper_llm"):
        m_asr = QwenEncoderFreeModel(
            QwenP0Config(
                model_path=qdir,
                lora_rank=4,
                lora_alpha=8,
                aux_mode="jepa",
                jepa_predictor_mode=mode,
                jepa_layer=4,
                dtype="float32",
            )
        )
        assert m_asr.ema_shallow_layers is not None
        for idx, lyr in enumerate(m_asr.ema_shallow_layers):
            assert len(lyr._forward_hooks) == 0, f"ASR EMA layer {idx} leaked forward hooks in mode={mode}!"
        gc.collect()
        live_asr = sum(1 for o in gc.get_objects() if type(o) is QwenEncoderFreeModel) - base_asr_cnt
        assert live_asr == 1, f"Expected 1 live QwenEncoderFreeModel for mode={mode}, found {live_asr}!"
        del m_asr
        gc.collect()

    for mode in ("mid_linear", "upper_llm"):
        m_tts = QwenCodecFreeTTSModel(
            QwenTTSConfig(
                model_path=qdir,
                head_type="melle",
                patch_frames=4,
                lora_rank=4,
                lora_alpha=8,
                enable_jepa=True,
                jepa_predictor_mode=mode,
                jepa_layer=4,
                dtype="float32",
            )
        )
        assert m_tts.ema_shallow_layers is not None
        for idx, lyr in enumerate(m_tts.ema_shallow_layers):
            assert len(lyr._forward_hooks) == 0, f"TTS EMA layer {idx} leaked forward hooks in mode={mode}!"
        gc.collect()
        live_tts = sum(1 for o in gc.get_objects() if type(o) is QwenCodecFreeTTSModel) - base_tts_cnt
        assert live_tts == 1, f"Expected 1 live QwenCodecFreeTTSModel for mode={mode}, found {live_tts}!"
        del m_tts
        gc.collect()
    print("[PASS] P0-1: 0 leaked hooks & 0 extra phantom model clones in ASR and TTS!")


def test_p0_2_disjoint_musan_and_paired_noise(tmpdir: str) -> None:
    musan_dir = Path(tmpdir) / "musan"
    for sub in ("noise", "music"):
        (musan_dir / sub).mkdir(parents=True, exist_ok=True)
        for i in range(10):
            wav = np.random.default_rng(i + (0 if sub == "noise" else 100)).standard_normal(24_000).astype(np.float32) * 0.2
            sf.write(str(musan_dir / sub / f"f_{i:02d}.wav"), wav, 24_000)

    tr_pool = MusanNoisePool(str(musan_dir), target_sr=16_000, split="train", eval_frac=0.2, split_seed=2026)
    ev_pool = MusanNoisePool(str(musan_dir), target_sr=16_000, split="eval", eval_frac=0.2, split_seed=2026)
    all_pool = MusanNoisePool(str(musan_dir), target_sr=16_000, split="all")
    assert len(tr_pool) == 16 and len(ev_pool) == 4 and len(all_pool) == 20
    assert set(tr_pool.files).isdisjoint(set(ev_pool.files)), "Train and Eval MUSAN files overlapped!"
    assert set(tr_pool.files) | set(ev_pool.files) == set(all_pool.files)

    # Verify strict paired noise determinism across two separate Dataset instances
    utt_path = str(Path(tmpdir) / "utt0.wav")
    sf.write(utt_path, np.sin(np.linspace(0, 200, 32_000)).astype(np.float32) * 0.3, 16_000)
    cfg16 = AudioConfig.from_preset("16k_40ms")
    mvn = PerBinMVN.identity(cfg16.n_mels)
    items = [UtteranceItem(audio_path=utt_path, text="hello world", utt_id="u0", byte_size=64000)]

    ds_a = P0ASRDataset(items, mvn=mvn, cfg=cfg16, noise_pool=tr_pool, p_noise=1.0, train_seed=42)
    ds_b = P0ASRDataset(items, mvn=mvn, cfg=cfg16, noise_pool=tr_pool, p_noise=1.0, train_seed=42)
    ds_a.set_epoch(3)
    ds_b.set_epoch(3)
    diff_same_ep = (ds_a[0]["user_mel"] - ds_b[0]["user_mel"]).abs().max().item()
    assert diff_same_ep == 0.0, f"Paired noise mismatch: {diff_same_ep}"
    ds_b.set_epoch(4)
    diff_next_ep = (ds_a[0]["user_mel"] - ds_b[0]["user_mel"]).abs().max().item()
    assert diff_next_ep > 1e-3, "Noise failed to vary across epochs!"
    print("[PASS] P0-2: Disjoint file-level MUSAN split & 0.00e+00 paired noise determinism verified!")


def test_presets_and_seek_manifests(tmpdir: str) -> None:
    c24 = AudioConfig.from_preset("24k_80ms")
    c16 = AudioConfig.from_preset("16k_40ms")
    cvoc = AudioConfig.from_preset("vocos24k_43ms")
    assert c24.tick_hz == 12.5 and c24.patch_dim == 640
    assert c16.tick_hz == 25.0 and c16.patch_dim == 320 and c16.f_max == 8000.0
    assert abs(cvoc.tick_hz - 23.4375) < 1e-4 and cvoc.patch_dim == 400 and cvoc.use_vocos_extractor

    ll_dir = Path(tmpdir) / "librilight_mock"
    ll_dir.mkdir(parents=True, exist_ok=True)
    sr = 16_000
    t = np.arange(sr * 30, dtype=np.float32) / float(sr)
    long_wav = (0.25 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    flac_p = ll_dir / "book_01.flac"
    sf.write(str(flac_p), long_wav, sr)
    (ll_dir / "book_01.json").write_text(
        json.dumps({"voice_activity": [[1.0, 8.5], [10.0, 27.0]]}), encoding="utf-8"
    )

    out_jsonl = str(Path(tmpdir) / "ll_unlab.jsonl")
    st = build_librilight_manifest(str(ll_dir), out_jsonl, min_sec=4.0, target_sec=10.0, max_sec=14.0)
    assert st["chunks_written"] == 3 and st["vad_files_used"] == 1
    loaded = load_jsonl_manifest(out_jsonl, strip_text=True)
    assert len(loaded) == 3 and all(it.text == "" and it.dur_sec > 0 for it in loaded)

    crop_wav, crop_sr = read_utterance_waveform(loaded[0])
    s0 = int(round(loaded[0].start_sec * sr))
    n0 = int(round(loaded[0].dur_sec * sr))
    assert crop_sr == sr and crop_wav.shape[0] == n0
    assert np.max(np.abs(crop_wav - long_wav[s0 : s0 + n0])) < 1e-3
    print("[PASS] Presets (16k_40ms / vocos24k_43ms) & zero-copy Libri-Light VAD seek manifests verified!")


def test_grad_checkpointing_and_unified_tts(tmpdir: str) -> None:
    qdir = os.path.join(tmpdir, "tiny_qwen")
    cfg_a = QwenP0Config(
        model_path=qdir,
        audio=AudioConfig.from_preset("vocos24k_43ms"),
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.0,
        aux_mode="jepa",
        jepa_predictor_mode="mid_linear",
        jepa_horizons=(0, 1, 2),
        jepa_layer=4,
        grad_checkpointing=False,
        dtype="float32",
    )
    cfg_b = QwenP0Config(**{**cfg_a.__dict__, "grad_checkpointing": True})
    torch.manual_seed(123)
    ma = QwenEncoderFreeModel(cfg_a)
    mb = QwenEncoderFreeModel(cfg_b)
    mb.load_state_dict(ma.state_dict())

    user_mel = torch.randn(2, 10, 4, 100)
    clean_mel = torch.randn(2, 10, 4, 100)
    alens = torch.tensor([10, 8], dtype=torch.long)
    vmask = torch.zeros((2, 10), dtype=torch.bool)
    vmask[0, :10] = True
    vmask[1, :8] = True
    mmask = torch.zeros((2, 10), dtype=torch.bool)
    mmask[:, 2:4] = True
    noisy = torch.tensor([True, False])

    oa = ma.forward_train(user_mel, clean_mel, alens, vmask, ["hello world", "hello"], audio_masked_mask=mmask, is_noisy=noisy)
    ob = mb.forward_train(user_mel, clean_mel, alens, vmask, ["hello world", "hello"], audio_masked_mask=mmask, is_noisy=noisy)
    ua = ma.forward_unlabeled_jepa(user_mel, clean_mel, vmask, audio_masked_mask=mmask, is_noisy=noisy)
    ub = mb.forward_unlabeled_jepa(user_mel, clean_mel, vmask, audio_masked_mask=mmask, is_noisy=noisy)
    (oa["loss_total"] + ua["loss_total"]).backward()
    (ob["loss_total"] + ub["loss_total"]).backward()

    assert abs(oa["loss_total"].item() - ob["loss_total"].item()) < 1e-6
    assert abs(ua["loss_total"].item() - ub["loss_total"].item()) < 1e-6
    for (na, pa), (_, pb) in zip(ma.named_parameters(), mb.named_parameters()):
        if pa.requires_grad:
            assert pa.grad is not None and pb.grad is not None, f"Missing grad on {na}"
            gdiff = (pa.grad - pb.grad).abs().max().item()
            assert gdiff < 1e-5, f"Grad checkpoint diff on {na}: {gdiff}"

    # Save unified vocos24k_43ms ASR checkpoint & test 100% zero-mismatch transfer into TTS (proj + LoRA!)
    asr_ckpt = os.path.join(tmpdir, "unified_vocos_asr.pt")
    torch.save(ma.export_inference_state_dict(), asr_ckpt)

    tts_cfg = QwenTTSConfig(
        model_path=qdir,
        patch_frames=4,
        head_type="melle",
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.0,
        prompt_order="melle_icl",
        sys_proj_type="mlp2",
        use_g2p=True,
        stop_tail_ticks=2,
        sched_samp_prob=0.5,
        ar_input_mode="haar_coarse",
        grad_checkpointing=True,
        enable_ctc=True,
        ctc_upsample=2,
        enable_jepa=True,
        jepa_predictor_mode="mid_linear",
        jepa_layer=4,
        dtype="float32",
    )
    m_tts = QwenCodecFreeTTSModel(tts_cfg)
    n_trans = m_tts.load_asr_lora_init(asr_ckpt)
    assert getattr(m_tts, "_last_asr_init_proj_tensors", 0) == 7, "Expected all 7 audio_proj/norm/scale tensors to transfer!"
    assert n_trans > 80
    assert (m_tts.sys_proj[0].weight - ma.audio_proj[0].weight).abs().max().item() == 0.0

    # Test haar_coarse_mel across pf=1, 2, 4, 8
    for pf_test in (1, 2, 4, 8):
        xm = torch.randn(2, 5, pf_test, 100)
        assert haar_coarse_mel(xm).shape == xm.shape

    # Test TTS forward_train (with Scheduled Sampling + G2P + multi-tick stop + JEPA) + compute_asr_loss + synthesize_mel
    ref_mel = torch.randn(2, 6, 4, 100)
    ref_lens = torch.tensor([6, 5])
    tgt_mel = torch.randn(2, 12, 4, 100)
    tgt_lens = torch.tensor([12, 9])
    t_vmask = torch.zeros((2, 12), dtype=torch.bool)
    t_vmask[0, :12] = True
    t_vmask[1, :9] = True
    t_trunc = torch.tensor([False, False])

    tout = m_tts.forward_train(
        texts=["Hello world.", "Hello."],
        ref_mel=ref_mel,
        ref_lens=ref_lens,
        target_mel=tgt_mel,
        target_lens=tgt_lens,
        target_valid_mask=t_vmask,
        target_truncated=t_trunc,
        ref_texts=["Hello.", "World."],
        sched_samp_prob_eff=0.5,
    )
    lasr = m_tts.compute_asr_loss(tgt_mel, tgt_lens, ["Hello world.", "Hello."], t_trunc)
    assert lasr is not None
    (tout["loss_total"] + 0.5 * lasr).backward()
    m_tts.eval()
    syn_mel, syn_st = m_tts.synthesize_mel("Hello world.", ref_mel[0], max_ticks=16, min_ticks=3, temp=0.0, ref_text="Hello.")
    assert syn_mel.shape[1:] == (4, 100) and syn_st["gen_ticks"] >= 3
    print("[PASS] Grad checkpointing exact parity (<1e-6) & Unified Vocos ASR->TTS (proj+LoRA+G2P+SchedSamp) verified!")


def _ddp_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"
    os.environ["WORLD_SIZE"] = str(world_size)
    # Force CPU gloo for deterministic local multi-process test
    orig_cuda = torch.cuda.is_available
    torch.cuda.is_available = lambda: False  # type: ignore[assignment]
    try:
        info = init_distributed()
        assert info.distributed and info.world_size == world_size and info.rank == rank
        torch.manual_seed(100 + rank)
        lin = torch.nn.Linear(8, 4)
        opt_extra = torch.nn.Linear(4, 2)
        container = torch.nn.ModuleDict({"lin": lin, "extra": opt_extra})
        broadcast_trainable_and_ema(container, info)

        # Rank 0 touches both lin & extra; Rank 1 touches ONLY lin (leaving extra.grad = None!)
        x = torch.ones(2, 8) * float(rank + 1)
        if rank == 0:
            loss = container["extra"](container["lin"](x)).sum()
        else:
            loss = container["lin"](x).sum()
        loss.backward()
        params = list(container.parameters())
        allreduce_trainable_grads(params, info, bucket_bytes=64)

        opt = torch.optim.AdamW(params, lr=1e-2)
        opt.step()
        # Verify weights remain bit-for-bit identical across ranks after step!
        w_local = container["extra"].weight.detach().clone()
        gathered = [torch.zeros_like(w_local) for _ in range(world_size)]
        torch.distributed.all_gather(gathered, w_local)
        assert (gathered[0] - gathered[1]).abs().max().item() == 0.0
    finally:
        cleanup_distributed()
        torch.cuda.is_available = orig_cuda  # type: ignore[assignment]


def test_ddp_sampler_and_gloo_allreduce() -> None:
    lengths = [100 + (i * 37) % 500 for i in range(103)]
    s_single = LengthBucketBatchSampler(lengths, batch_size=8, drop_last=True, seed=42, rank=0, world_size=1)
    b_single = list(s_single)
    s_r0 = LengthBucketBatchSampler(lengths, batch_size=8, drop_last=True, seed=42, rank=0, world_size=4)
    s_r1 = LengthBucketBatchSampler(lengths, batch_size=8, drop_last=True, seed=42, rank=1, world_size=4)
    s_r2 = LengthBucketBatchSampler(lengths, batch_size=8, drop_last=True, seed=42, rank=2, world_size=4)
    s_r3 = LengthBucketBatchSampler(lengths, batch_size=8, drop_last=True, seed=42, rank=3, world_size=4)
    assert len(s_r0) == len(s_r1) == len(s_r2) == len(s_r3) == len(b_single) // 4
    all_seen = [idx for s in (s_r0, s_r1, s_r2, s_r3) for b in s for idx in b]
    assert len(all_seen) == len(set(all_seen)), "Duplicate sample across DDP ranks within epoch!"

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]
    mp.spawn(_ddp_worker, args=(2, free_port), nprocs=2, join=True)
    print("[PASS] Multi-rank LengthBucketBatchSampler & 2-process Gloo coalesced grad allreduce (with None grad) verified!")


def test_omni_extractor_and_zero_copy_peft_ema(tmpdir: str) -> None:
    from safetensors.torch import save_file

    qdir = os.path.join(tmpdir, "tiny_qwen")
    # 1. Verify bit-for-bit equivalence between legacy deepcopy EMA and zero-base-copy PEFT Dual-Adapter EMA
    cfg_deep = QwenP0Config(
        model_path=qdir,
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.1,
        aux_mode="jepa",
        jepa_predictor_mode="mid_linear",
        jepa_layer=4,
        ema_zero_base_copy=False,
        dtype="float32",
    )
    cfg_peft = QwenP0Config(**{**cfg_deep.__dict__, "ema_zero_base_copy": True})
    torch.manual_seed(777)
    m_deep = QwenEncoderFreeModel(cfg_deep)
    torch.manual_seed(777)
    m_peft = QwenEncoderFreeModel(cfg_peft)
    assert m_peft._use_peft_ema_adapter and m_peft.ema_shallow_layers is None

    clean_mel = torch.randn(2, 6, 8, 80)
    m_deep.train()
    m_peft.train()
    t_deep = m_deep.encode_clean_ema_target(clean_mel)
    t_peft = m_peft.encode_clean_ema_target(clean_mel)
    assert (t_deep - t_peft).abs().max().item() < 1e-6, "Dual-Adapter EMA output differed from deepcopy EMA!"
    exp_sd = m_peft.export_inference_state_dict()
    assert all((".ema." not in k and not k.startswith("ema_")) for k in exp_sd.keys())

    # 2. Build mock Qwen3-Omni / Qwen2.5-Omni checkpoint with audio_tower, visual, talker, code2wav & thinker
    omni_src = Path(tmpdir) / "mock_qwen_omni"
    omni_src.mkdir(parents=True, exist_ok=True)
    base_qwen = Qwen2ForCausalLM.from_pretrained(qdir)
    omni_tensors = {
        "thinker.audio_tower.conv1.weight": torch.randn(16, 80, 3),
        "thinker.visual.patch_embed.weight": torch.randn(16, 3, 2, 2),
        "talker.codec_head.weight": torch.randn(32, 64),
        "code2wav.upsample.weight": torch.randn(16, 16, 4),
    }
    for k, v in base_qwen.state_dict().items():
        omni_tensors[f"thinker.{k}"] = v.clone()
    save_file(omni_tensors, str(omni_src / "model.safetensors"), metadata={"format": "pt"})
    q_cfg = json.loads((Path(qdir) / "config.json").read_text(encoding="utf-8"))
    omni_cfg = {
        "model_type": "qwen2_5_omni",
        "thinker_config": {
            "audio_config": {"num_mel_bins": 128},
            "text_config": {
                **q_cfg,
                "model_type": "qwen2_5_omni_text",
                "rope_scaling": {"rope_type": "default", "mrope_section": [4, 2, 2], "interleaved": True},
            },
        },
        "talker_config": {"hidden_size": 64},
    }
    (omni_src / "config.json").write_text(json.dumps(omni_cfg), encoding="utf-8")
    for tf in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = Path(qdir) / tf
        if p.exists():
            (omni_src / tf).write_bytes(p.read_bytes())

    omni_out = str(Path(tmpdir) / "extracted_thinker_no_enc")
    info = extract_omni_thinker(str(omni_src), omni_out)
    assert info["deleted_encoder_talker_tensors"] == 4
    m_loaded = QwenEncoderFreeModel(
        QwenP0Config(model_path=omni_out, lora_rank=4, lora_alpha=8, aux_mode="jepa", ema_zero_base_copy=True, dtype="float32")
    )
    out_t = m_loaded.encode_clean_ema_target(clean_mel)
    assert out_t.shape == (2, 6, 64)
    print("[PASS] Qwen-Omni physical encoder/talker stripper & Zero-Base-Copy PEFT Dual-Adapter EMA verified!")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        test_p0_1_zero_phantom_model_deepcopy(td)
        test_p0_2_disjoint_musan_and_paired_noise(td)
        test_presets_and_seek_manifests(td)
        test_grad_checkpointing_and_unified_tts(td)
        test_omni_extractor_and_zero_copy_peft_ema(td)
        test_ddp_sampler_and_gloo_allreduce()
    print("\n=== ALL 6 LARGE-SCALE, OMNI & P0 AUDIT TEST SUITES PASSED 100%! ===")
