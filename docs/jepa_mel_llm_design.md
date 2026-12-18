# Mel-LLM + Training-Only Causal JEPA：统一无编码器 / 无 Codec 语音大模型技术方案与三路受控实验计划

> **Repository**: `https://github.com/Shelton1013/decoder-free`  
> **交互式论文级矢量图谱（含 3 张可导出 SVG）**: [`docs/jepa_mel_llm_plan.html`](./jepa_mel_llm_plan.html)  
> **核心代码**: `src/jepa_duplex/qwen_p0_asr.py`, `src/jepa_duplex/qwen_p0_tts.py`, `src/jepa_duplex/data_p0_tts.py`, `scripts/run_p0_3_qwen_jepa.py`, `scripts/run_p0_2_qwen_tts.py`, `scripts/eval_p0_2_diagnostics.py`

---

## 1. 核心科学定位（单自变量受控设计）

为避免将“浅中层隐式编码器监督”与“新发声头设计”耦合导致归因模糊，本研究锁定 **原版 Mel-LLM (`arXiv:2606.10231`) & MELLE (`arXiv:2407.08551`)** 作为严格对称基线：

- **固定顶层任务头不变**：
  - **理解侧（ASR / 强噪 ASR / VoiceBench Spoken QA）**：原生冻结 LLM `lm_head` + 标准交叉熵 $\mathcal{L}_{\text{text}}$；输入 16 kHz 80-bin Log-Mel（`r = 8`, `80 ms/tick`, `12.5 Hz`）+ 帧级 2 层 MLP。
  - **生成侧（Zero-Shot Codec-Free Mel TTS）**：严格复现原版 `TrueMELLEHead`（无后验编码器 $q(z \mid M_k)$、Mel 同维 200-dim $(\mu, \log \sigma^2)$ 隐采样、3 层 256-dim `tanh + 0.5 Dropout` 残差 MLP、整句级 5 层 `Conv1D(k=5, ch=256)` Post-Net、冻结 `Vocos-24kHz`）；输入 24 kHz 100-bin Vocos Mel（`r = 2`, `21.33 ms/tick`, `46.88 Hz`）+ 训练/推理双态 `p = 0.5` 3 层 `MelPreNet`。
- **唯一受控自变量**：训练态如何通过 **Clean-Target Causal JEPA** 塑造 LLM 内部的隐式声学编码器与跨模态预测能力。
- **推理期零开销铁律**：`export_inference_state_dict()` / `export_state_dict()` 100% 剥离 `jepa_predictor.*` 与 `ema_*`，三路方案在推理期具有 **100% 相同的计算图、0 额外参数、0 ms 额外延迟**。

---

## 2. 受控对比方案与 2×2 因子消融矩阵（Arm A / B / C / D / E）

为彻底剥离“预测位置（Mid vs Top）”与“读出结构（MLP vs Linear）”的归因混杂，我们在 **完全锁定相同 $(\lambda_{\text{JEPA}}, \text{warmup}, \tau_{\text{EMA}})$** 的条件下构造 2×2 正交对照矩阵：

| 方案 | CLI 模式 (`--jepa-predictor-mode`) | 抽头位置 | 读出头结构 | 梯度覆盖层 | 训练期读出参数 (0.5B / 1.7B) | 核心检验问题 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A (Baseline)** | `--aux-mode none` | — | 无 | 仅 `L_task` | `0 / 0` | 纯 Mel-LLM 基线 |
| **B (Mid-MLP)** | `mlp` | `h_mid` (`2/3` 深度) | 2L 512-d GELU MLP | `L0..L_{k-1}` | `1.19M / 2.37M` | 原有浅中层外置 MLP JEPA |
| **C (Top-Linear ★)** | `upper_llm` | `h_top` (顶层 Norm) | 无激活线性读出 `W_Δ` | **全层 `L0..L_{N-1}`** | `3.22–4.02M / 16.79–20.99M` | **核心方案：复用高层 LLM 为非线性时序预测主干** |
| **D (Mid-Linear)** | `mid_linear` | `h_mid` (`2/3` 深度) | 无激活线性读出 `W_Δ` | `L0..L_{k-1}` | `3.22–4.02M / 16.79–20.99M` | **C vs D**：锁定相同线性读出，单独验证高层充当 Predictor 是否有益 |
| **E (Top-MLP)** | `upper_mlp` | `h_top` (顶层 Norm) | 2L 512-d GELU MLP | **全层 `L0..L_{N-1}`** | `1.19M / 2.37M` | **C vs E / E vs B**：单独验证读出结构非线性与高层预测收益 |

> **严谨理论表述说明**：方案 C 并非“保留 100% 预测器参数”（独立步距的 `LinearJEPAReadout` 包含 $H(d^2+d)+2d$ 个训练期参数并在推理期剥离），而是**复用 LLM 高层作为非线性时序与跨模态预测主干，使 JEPA 梯度覆盖全部可训练 LoRA 层（且为 ASR 顶层音频位置补上原本为 0 的直接梯度），并在推理阶段完整移除辅助读出与 EMA 教师，保持严格 +0 参数 / +0 ms 额外推理开销**。此外，对于方案 B vs C 是否存在浅深层梯度竞争，需通过每层梯度余弦相似度 $\cos\theta_l = \langle \nabla_{\theta_l}\mathcal{L}_{\text{task}}, \nabla_{\theta_l}\mathcal{L}_{\text{JEPA}} \rangle / (\|\nabla_{\theta_l}\mathcal{L}_{\text{task}}\|\,\|\nabla_{\theta_l}\mathcal{L}_{\text{JEPA}}\|)$（见 `scripts/eval_jepa_grad_cosine.py`）实测验证，而非先验假设。

### 学术定位与最直接相关工作对比（`LightMTP`, `arXiv:2610.06031`）

**Clean-Target Self-Predictive Learning for Encoder-Free Speech Language Models**：与文本域最新工作 **LightMTP**（顶层隐藏状态预测未来中间层隐藏状态）相比，本方案的差异化核心在于：① 面向 **Encoder-Free 连续语音 LLM**；② 引入 **带噪/Dropout 在线视图 → 100% 干净无噪独立 EMA Teacher（强制 `.eval()` 关 Dropout）** 的跨视图去噪预测；③ 在 **理解（ASR / 强噪 ASR / Spoken QA）与生成（Zero-Shot Mel TTS）** 双任务及共享主干权重上系统验证。

### 方案 C（Upper-LLM-as-JEPA-Predictor）的两条数学防坍缩铁律

1. **严格因果未来步距（杜绝残差恒等捷径）**：
   - **ASR / QA (`r = 8`, `80 ms/tick`)**：位置 $k$ 的输入已含当前帧 $\tilde{M}_k$，若预测 $\Delta = 0$ 则高层残差流可直接抄写当前帧。代码中强制断言 `all(d >= 1 for d in cfg.jepa_horizons)`，设定 $\Delta \in \{1, 2, 3, 4\}$（`+80..+320 ms`）。
   - **TTS (`r = 2`, `21.33 ms/tick`)**：自回归序列右移一拍，位置 $k$ 仅可见 $\tilde{M}_{<k}$（含 `0.5` Pre-Net Dropout），而干净无噪 EMA Teacher（`0.0` Dropout）编码原始 $M_0..M_{K-1}$。因此 $\Delta \in \{0, 2, 4, 8, 12\}$（`+21.3..+277.3 ms`）全部 5 个尺度天然均为严格未来预测。
2. **无激活单层线性基对齐读出 (`LinearJEPAReadout`) 与 EMA 确定性**：
   - $\hat{\mathbf{y}}_{k,\Delta} = \mathbf{W}_\Delta \cdot \text{LayerNorm}(\mathbf{h}_k^{\text{top}}) + \mathbf{b}_\Delta$，零隐藏层、零非线性激活函数，将顶层 `RMSNorm` 坐标系对齐至浅中层 EMA 目标坐标系（不干扰 `lm_head` / `TrueMELLEHead`），将非线性跨模态时序预测完全交由高层 LLM 完成。
   - **EMA 确定性修复**：在 ASR 与 TTS 的 `encode_clean_ema_target()` 中均强制调用 `self.ema_shallow_layers.eval()`，杜绝 `model.train()` 误开启阴影 LoRA Dropout（实测修复前后重复前向最大误差从 `0.0165 → 0.0000`）。

---

## 3. 原版 Mel-LLM / MELLE 6 项基线机制补齐（Commit `bd5bd6b` + `920b857`）

1. **废除目标泄漏后验网络 $q(z \mid M_k)$**：`TrueMELLEHead` 100% 从 `LN(h_k^top)` 直接预测 200 维 $(\mu_k, \log \sigma_k^2)$，彻底根除 CVAE 后验抄答案导致的文本忽略（`R_text = 0.07%`）。
2. **还原 `r = 2`（`21.33 ms / 46.88 Hz`）+ 整句级 5 层 `Conv1D(k=5, ch=256)` Post-Net**：逐帧 `LayerNorm` 配合严格帧掩码，实测批填充不变性误差 `0.00e+00`。
3. **3 层 `p = 0.5` Dropout `MelPreNet`（训练与 AR 推理双态开启）**：复现 Mel-LLM Table 5 核心防拷贝机制；同时在 Clean EMA Teacher 与 ASR 对齐分支内严格关闭 Dropout。
4. **完整 4 项 MELLE 目标**：
   $$\mathcal{L}_{\text{MELLE}} = \mathcal{L}_{\text{reg}}(\hat{m}, \hat{m}_{\text{final}}, \mu) + 0.05\,\alpha(t)\,\mathcal{L}_{\text{KL}}(\mathcal{N}(\mu, \sigma^2)\,\|\,\mathcal{N}(y, \mathbf{I})) + 0.5\,\mathcal{L}_{\text{flux}} + \mathcal{L}_{\text{stop}}$$
5. **完整短句 `Ref_Text ↔ Ref_Mel` 词级对齐 In-Context Prompt**：筛选同说话人 1.2–4.5 s 完整参考句，构造 `[Text(Ref_Text + " " + Target_Text), <BOS>, Ref_Mel, M̃_{<k}]`。
6. **共享主干零额外显存 `0.5·L_ASR` 联合对齐**：复用同一 `sys_proj + LoRA + lm_head` 分步反传 `Mel -> Text` 交叉熵，解决 Mel-LLM Table 5 指出的纯文本底座随机 LoRA 初始化无声收敛问题。

---

## 4. 前期已锁定的实证结论

1. **Causal JEPA 全面优于 VAP 标量能量预测（`0.5B` ASR）**：在 `test-clean / test-other / SNR=5dB / SNR=0dB` 四个集合上全部胜出（`test-clean` 领先 `2.35%`）。
2. **Causal JEPA 将文本依赖度提升 `6.2×`（Exp A `R_text`）**：从无 JEPA 的 `+1.32%` 跃升至 `+8.13%`，且 10–20 s 长句 3-gram 复读率保持 `0.0%`，证伪了“未来预测会加剧声学历史捷径”的担忧。
3. **外置 MLP 在 ASR 早期存在浅深层目标拔河**：`0.5B` 终表（`None 41.31%` vs `MLP 43.82%`）及 `1.7B` Ep3 实测（`None 72.91%` vs `MLP 110.41%`）直接催生并验证了 **方案 C（Upper-LLM 自预测）** 的理论必要性。
4. **流式滑窗 `[29 + 8 + 29]` Vocos 解码无损验证（Exp D）**：重建信噪比 `25.71 dB`，时长比 `1.0024`，Whisper WER 与整句解码完全一致（`2.72% vs 2.72%`）。

---

## 5. 10 × RTX A6000 三方案复现命令

### 理解侧：ASR / Noisy ASR / VoiceBench Spoken QA (`scripts/run_p0_3_qwen_jepa.py`)

```bash
# 方案 A: Pure Mel-LLM Baseline (None)
PYTHONPATH=src python -u scripts/run_p0_3_qwen_jepa.py \
  --model-path <QWEN_PATH> --aux-mode none --epochs 10 --batch-size 4 --grad-accum 8 \
  --noise-start-epoch 3 --p-noise 0.5 --lr-proj 8e-4 --lr-lora 2e-4 --out-dir runs/asr_none

# 方案 B: Shallow-Tap External-MLP JEPA
PYTHONPATH=src python -u scripts/run_p0_3_qwen_jepa.py \
  --model-path <QWEN_PATH> --aux-mode jepa --jepa-predictor-mode mlp --jepa-layer -1 \
  --jepa-horizons 1,2,3,4 --lambda-aux 0.35 --aux-warmup-steps 200 --aux-cosine-decay \
  --epochs 10 --batch-size 4 --grad-accum 8 --noise-start-epoch 3 --p-noise 0.5 \
  --lr-proj 8e-4 --lr-lora 2e-4 --out-dir runs/asr_mlp_jepa

# 方案 C: Upper-LLM-as-JEPA-Predictor (Self-Predictive Speech-LLM)
PYTHONPATH=src python -u scripts/run_p0_3_qwen_jepa.py \
  --model-path <QWEN_PATH> --aux-mode jepa --jepa-predictor-mode upper_llm --jepa-layer -1 \
  --jepa-horizons 1,2,3,4 --jepa-ema-decay 0.998 --lambda-aux 0.20 --aux-warmup-steps 600 \
  --aux-cosine-decay --epochs 10 --batch-size 4 --grad-accum 8 --noise-start-epoch 3 \
  --p-noise 0.5 --lr-proj 8e-4 --lr-lora 2e-4 --out-dir runs/asr_upper_jepa
```

### 生成侧：Zero-Shot Mel-LLM TTS (`scripts/run_p0_2_qwen_tts.py`)

```bash
# 方案 A (去掉 --enable-jepa) / 方案 B (--jepa-predictor-mode mlp) / 方案 C (--jepa-predictor-mode upper_llm)
PYTHONPATH=src python -u scripts/run_p0_2_qwen_tts.py \
  --model-path <QWEN_PATH> --head-type melle --patch-frames 2 --max-target-sec 17.5 \
  --prompt-order melle_icl --prenet-dropout 0.5 --melle-dropout 0.5 \
  --melle-kl-weight 0.05 --melle-kl-warmup-steps 400 --melle-flux-weight 0.5 \
  --melle-icl-prob 0.75 --lambda-asr 0.5 --history-noise 0.0 \
  --epochs 12 --batch-size 4 --grad-accum 8 --lr-head 5e-4 --lr-lora 2e-4 \
  --enable-jepa --jepa-predictor-mode upper_llm --jepa-layer -1 \
  --jepa-ema-decay 0.998 --jepa-horizons 0,2,4,8,12 --lambda-jepa 0.25 \
  --jepa-warmup-steps 200 --jepa-cosine-decay --out-dir runs/tts_upper_jepa
```

### 自动化三维诊断与层间梯度冲突探针

```bash
# 1. TTS 三维诊断（分别汇报 Pre-PostNet 因果 Mel L1 与 Post-Net 自由生成 WER）
PYTHONPATH=src python -u scripts/eval_p0_2_diagnostics.py \
  --model-path <QWEN_PATH> --head-type melle --patch-frames 2 --prenet-dropout 0.5 \
  --prompt-order melle_icl --ckpt runs/tts_upper_jepa/best_tts.pt \
  --out-json runs/tts_upper_jepa/diagnostics.json

# 2. 每层梯度余弦相似度 cos(theta_l) 探针（定量验证方案 B/C/D/E 协同 vs 冲突）
PYTHONPATH=src python -u scripts/eval_jepa_grad_cosine.py \
  --task asr --model-path <QWEN_PATH> --jepa-predictor-mode upper_llm \
  --ckpt runs/asr_upper_jepa/best_inference.pt --out-json runs/grad_cos_c.json

# 3. 2x2 矩阵梯度流向 / 因果性 / EMA 确定性 / 零开销导出自动化校验
PYTHONPATH=src python tests/check_upper_jepa.py --matrix
PYTHONPATH=src python tests/check_upper_jepa.py --matrix --qwen3
```
