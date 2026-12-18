"""检查 decoder-free 1862731 中的 JEPA 梯度、EMA、因果性和导出。
在该仓库根目录运行 PYTHONPATH=src python /path/to/check_upper_jepa.py
补丁后加 --matrix 检查四个组合。加 --qwen3 以 Qwen3 替代 Qwen2。
已使用 Python 3.10, torch 2.7.1, transformers 4.57.3, peft 0.17.1,
numpy 1.26.4, scipy 1.15.3 和 soundfile 0.13.1。无需下载预训练权重。
使用随机小模型和合成张量，只验证实现，无法估计 WER 或音质。
"""
import argparse
import json
import random
from unittest.mock import patch
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
from jepa_duplex.qwen_p0_asr import (
    ASR_PROMPT, QwenEncoderFreeModel, QwenP0Config,
    HorizonJEPAPredictor, LinearJEPAReadout,
)
from jepa_duplex.qwen_p0_tts import QwenCodecFreeTTSModel, QwenTTSConfig


class DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return [3 + x % 124 for x in text.encode("utf8")[::4]]


def build(task, mode, qwen3=False):
    if qwen3:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        config_class, model_class = Qwen3Config, Qwen3ForCausalLM
    else:
        config_class, model_class = Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(219)
    random.seed(219)
    cfg = config_class(vocab_size=128, hidden_size=64, num_hidden_layers=6,
                      intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      pad_token_id=0, eos_token_id=2, use_cache=False,
                      attn_implementation="sdpa")
    base = model_class(cfg)
    opts = dict(model_path="offline", lora_rank=4, lora_alpha=8, jepa_layer=4,
                jepa_predictor_mode=mode, dtype="float32")
    with patch.object(AutoModelForCausalLM, "from_pretrained", return_value=base), \
            patch.object(AutoTokenizer, "from_pretrained", return_value=DummyTokenizer()):
        if task == "asr":
            m = QwenEncoderFreeModel(QwenP0Config(aux_mode="jepa", **opts))
        else:
            m = QwenCodecFreeTTSModel(QwenTTSConfig(
                enable_jepa=True, jepa_horizons=(0, 2, 4, 8, 12), patch_frames=2,
                head_type="melle", prenet_dropout=0.5, prenet_layers=3,
                melle_icl_prob=1.0, prompt_order="melle_icl", history_noise_std=0., **opts))
    # 新建 LoRA 的 B 通常为零，此时看不出 Dropout。模拟训练之后的非零 B。
    with torch.no_grad():
        torch.manual_seed(411)
        for name, p in m.llm.named_parameters():
            if p.requires_grad and "lora_B" in name:
                p.normal_(std=0.01)
        m.update_jepa_ema(decay=0.)
    return m


def check(task, mode, qwen3=False):
    m = build(task, mode, qwen3)
    expected = LinearJEPAReadout if mode in ("mid_linear","upper_llm") else HorizonJEPAPredictor
    assert isinstance(m.jepa_predictor, expected)
    m.train()
    torch.manual_seed(14)
    b, n = 2, 16
    lengths = torch.tensor([n, n-4])
    valid = torch.arange(n)[None, :] < lengths[:, None]
    clean = torch.randn(b, n, 8, 80) if task == "asr" else torch.randn(b, n, 2, 100)
    clean[~valid] = 0
    target = m.encode_clean_ema_target

    def delta(a, b):
        return float((a-b).abs().max())

    train_delta = delta(target(clean), target(clean))
    m.ema_shallow_layers.eval()
    eval_delta = delta(target(clean), target(clean))
    changed = clean.clone()
    changed[:, 8:] += torch.randn_like(changed[:, 8:])
    prefix_delta = delta(target(clean)[:, :8], target(changed)[:, :8])
    # 直接提取 JEPA 路径的矢量-雅可比积，排除同一前向中主任务损失的贡献。
    cache = {}
    def save(key):
        def hook(module, inputs, output):
            cache[key] = output
        return hook

    inner = m._inner_transformer()
    m.jepa_predictor.register_forward_hook(save("prediction"))
    inner.norm.register_forward_hook(save("top"))
    texts = ["one two three", "four five"]
    if task == "asr":
        batch = dict(user_mel=clean+0.05*torch.randn_like(clean), clean_mel=clean,
                     audio_lens=lengths, audio_valid_mask=valid, texts=texts)
    else:
        batch = dict(texts=texts, ref_mel=torch.randn(b,3,2,100), ref_lens=torch.tensor([3,3]),
                     ref_texts=["hi", "bye"], target_mel=clean, target_lens=lengths,
                     target_valid_mask=valid)
    out = m.forward_train(**batch)
    total = out["loss_total"]
    pred, top = cache["prediction"], cache["top"]
    g_pred = torch.autograd.grad(total, pred, retain_graph=True)[0]
    params = [(i,p) for i,layer in enumerate(inner.layers)
              for p in layer.parameters() if p.requires_grad]
    def aux_grads(xs):
        return torch.autograd.grad(pred, xs, grad_outputs=g_pred, allow_unused=True, retain_graph=True)
    grad = aux_grads([p for _,p in params])
    hit = sorted({i for (i,_),g in zip(params,grad) if g is not None and g.abs().max() > 0})
    assert hit == (list(range(4)) if mode in ("mlp", "mid_linear") else list(range(6)))
    result = dict(task=task, mode=mode, jepa_gradient_layers=hit,
                  ema_repeat_max_abs_train=train_delta, ema_repeat_max_abs_eval=eval_delta,
                  ema_future_perturb_prefix_max_abs=prefix_delta)
    if task == "asr":
        # ASR 文本交叉熵是否直接监督顶层音频位置？
        g_total = torch.autograd.grad(total, top, retain_graph=True)[0]
        g_aux = aux_grads([top])[0]
        g_text = g_total if g_aux is None else g_total - g_aux
        start = m._encode_prompt_parts(ASR_PROMPT, clean.device)[0].size(0)
        result["asr_text_ce_top_audio_max_abs_grad"] = float(g_text[0,start:start+n].abs().max())
        result["asr_text_ce_top_any_max_abs_grad"] = float(g_text.abs().max())
    state = m.export_inference_state_dict() if task == "asr" else m.export_state_dict()
    result["exported_aux_keys"] = sum(k.startswith(("ema_", "jepa_predictor.")) for k in state)
    assert eval_delta < 1e-6 and prefix_delta < 1e-5 and not result["exported_aux_keys"]
    return result


def count():
    rows = []
    for d in [896,2048]:
        for task, horizons in [("asr",(1,2,3,4)), ("tts",(0,2,4,8,12))]:
            def size(module):
                return sum(p.numel() for p in module.parameters())
            rows.append(dict(d=d, task=task, B=size(HorizonJEPAPredictor(d,512,2,horizons)),
                             C=size(LinearJEPAReadout(d,horizons))))
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--qwen3", action="store_true")
    args = parser.parse_args()
    modes = ["mlp", "upper_llm"]
    if args.matrix:
        modes.extend(["mid_linear", "upper_mlp"])
    results = [check(task, mode, args.qwen3) for task in ("asr", "tts") for mode in modes]
    if args.matrix:
        assert all(r["ema_repeat_max_abs_train"] < 1e-6 for r in results)
    print(json.dumps(dict(model="Qwen3" if args.qwen3 else "Qwen2",
                          checks=results, readout_parameters=count()), indent=2))
