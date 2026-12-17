# P0-2 Codec-Free 流式自回归 TTS 技术方案（Mel 空间 One-Step MeanFlow + System-Side Causal JEPA）

> **核心定位**：彻底干掉外部重型 Neural Audio Codec（如 7 层 ConvNeXt 64 维 Latent 或 8 层 RVQ），让单一因果 LLM 直接在 **物理 Mel-spec 空间** 按 **~85 ms 节拍** 逐拍自回归发声，通过 **Temporal MeanFlow (+2 帧 Lookback)** 实现 1 步高清流式生成，并用 **训练态 System-Side Causal JEPA（上线零开销）** 解决长句自回归漂移与韵律短视问题。

---

## 1. 为什么先做 TTS 侧 Codec-Free？精准学术生态位

传统语音大模型最大的结构割裂在于“听”与“说”活在两套互不相通的外部编解码器里：听用语义 Encoder（扔掉音色韵律），说用重型 Neural Codec（几乎无语义能力）。我们的终极北极星是**让听与说统一在同一个连续物理频谱空间（Mel-spec）**。

| 代表工作 | 生成空间 | 是否流式逐拍 AR | 生成机制 | 是否依赖重型波形 Codec | 核心短板 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MELLE / Mel-LLM** | 裸 Mel | ✅ 是 | 单步 VAE + PostNet | ❌ 无（Codec-free） | 对角高斯假设导致音质明显打不过扩散/流匹配 |
| **F5-TTS / Matcha / MeanFlow-TTS** | 裸 Mel | ❌ 否（整句并行 NAR） | Flow Matching / MeanFlow | ❌ 无（Codec-free） | 非自回归，无法做低延迟流式与原生全双工 |
| **VibeVoice / Haru-4B** | 64 维潜空间 | ✅ 是（7.5 Hz） | 多步扩散 / 1 步 MeanFlow | ✅ **有**（7 层重型 ConvNeXt） | 必须先预训练重型波形 Codec Encoder + Decoder |
| **本方案（P0-2）** | **裸 Mel (`8×100`)** | **✅ 是（11.72 Hz / 85.3 ms）** | **1 步 Temporal MeanFlow + Lookback (+ 训练态 JEPA)** | **❌ 无重型 Codec**（仅接现成轻量 Vocoder 补相位） | **待验证核心问题**：800 维高维裸 Mel 在逐拍自回归下能否保持高音质、无接缝、不漂移 |

> **关于相位的物理结论**：单声道人类语音的语义与副语言几乎不依赖绝对相位；而在波形还原阶段，现代轻量 Vocoder（如 13.5M `Vocos-24kHz`）从 Ground-truth Mel 脑补相位的上限已达 **UTMOS ~4.3**（本仓库在 `LibriTTS-R test-clean` 实测 Mel 循环 L1 仅 **`0.1210`**）。因此 **LLM 不应预测高频折返的相位，发声音质 99% 取决于生成的 Mel 本身够不够清晰连贯**。

---

## 2. 声学时钟与“拍（Tick）”定义（零失配对齐 `Vocos-24kHz`）

为在验证阶段消除声码器失配并省去数周 GAN 调参，直接复用开源 `charactr/vocos-mel-24khz`（13.53M 参数，冻结）：

| 参数 | 精确值 | 说明 |
| :--- | :--- | :--- |
| **采样率** | `24,000 Hz` | 匹配原生 24 kHz `LibriTTS-R` 录音 |
| **STFT / Mel** | `n_fft=1024`, `hop=256`, `n_mels=100` | 底层 Mel 帧率 `93.75 Hz`（每帧 `10.67 ms`） |
| **1 拍（Tick）定义** | **连续 8 帧打包 = `85.33 ms`**（`11.72 Hz`） | 每拍 `[8, 100]` 展平为 **`800` 维**，进 LLM 仅占 **1 个序列位置** |
| **举例** | 一条 4.27 秒语音 = **`K = 50` 拍** | 序列比逐帧短 8 倍，且可无缝衔接全双工 80 ms 节拍器 |
| **全局归一化** | 100 维 `Per-Bin MVN`（`train-clean-100` 拟合） | 实测 100 维 `std ∈ [1.01, 2.35]`，无空频带尖峰；推理出声前反归一化送 `Vocos.decode()` |

---

## 3. 完整架构与双分支训练总图

一条训练样本由**同一个说话人（如 Alice）的两条不同录音**构成：
- **录音 A（`Ref_Mel`）**：Alice 说的**另一句话**中截取的 2–3 秒（$R \in [24, 36]$ 拍，评测固定 32 拍 ≈ 2.73 s），仅用于零样本锁死音色，**不算 Loss**；
- **录音 B（`Target_Mel`）**：与 `Text` 100% 对应的**目标句本身**，共 $K$ 拍 $M_0, M_1, \dots, M_{K-1} \in \mathbb{R}^{8 \times 100}$；
- **在线带扰动历史（Diffusion Forcing）**：$\tilde{M}_k = M_k + 0.08\,\eta_k$（$\eta_k \sim \mathcal{N}(0, I)$），模拟推理时上一拍自回归生成出的轻微瑕疵。

```mermaid
flowchart TD
    subgraph IN["1. 四路异构输入（各走各的入口，统一变为 896 维再沿序列拼接）"]
        T["Text 词 ID (P tokens)"] --> TE["Qwen embed_tokens (冻结)"] --> E1["[P, 896]"]
        R["Ref_Mel 录音A [R, 8, 100]"] --> SP1["sys_proj 2层帧级MLP (800->896)"] --> E2["[R, 896]"]
        B["BOS_AUDIO 可学起始向量"] --> E3["[1, 896]"]
        M["录音B 右移1拍加噪 M_tilde_0..K-2 [K-1, 8, 100]"] --> SP2["sys_proj (共享权重, 逐拍独立)"] --> E4["[K-1, 896]"]
    end

    E1 & E2 & E3 & E4 --> CAT["torch.cat 沿时间轴拼接 -> [P+R+K, 896]"]

    subgraph ONLINE["2. 在线主干 (Qwen2.5-0.5B, 原底座冻结 + 全24层 LoRA r=64)"]
        CAT --> L_SHALLOW["浅中层 L0..L15 (充当 JEPA Context Encoder)"]
        L_SHALLOW -->|"整条 [P+R+K, 896] 继续上行"| L_DEEP["深层 L16..L23 + 顶层 RMSNorm (语言对齐与规划大脑)"]
        L_DEEP -->|"不走 lm_head! 切片音频位并打平"| HFLAT["h_flat [N_act, 896]"]
    end

    subgraph HEADS["3. 顶层发声与停声头"]
        HFLAT --> STOP["Stop Head -> 1维 logit"] --> LSTOP["L_stop (BCE, pos_weight=10)"]
        HFLAT -->|"经 AdaLN 调制每层 scale/shift/gate"| MF["4层 Temporal MeanFlow Head"]
        LB["Lookback 前2帧 + 加噪 M_tau [N, 2+8, 100]"] --> MF
        MF --> UPRED["输出平均速度场 u_pred [N, 8, 100]"]
        UPRED --> LMF["L_MF (75% FM + 25% stopgrad JVP)"]
        UPRED --> LSPEC["L_spectral (低噪 tau<0.25 帧间+接缝L1)"]
    end

    subgraph JEPA["4. 训练态 System-Side Causal JEPA (推理整块删除, 0开销)"]
        L_SHALLOW -->|"切片音频位 h_mid [B, K, 896] (保持梯度!)"| JPRED["JEPA Predictor P_psi (2层MLP + 4步距嵌入)"]
        CLEAN["100% 干净完整录音B M_0..K-1 [B, K, 8, 100]"] --> EMA["EMA Target Encoder (ema_sys_proj + ema_L0..L15, 无梯度)"]
        EMA --> LN["LayerNorm + stop_gradient -> 干净未来目标 y_{k+0..3}"]
        JPRED -->|"预测未来 +85..+341 ms 隐表征"| LJEPA["L_JEPA (MSE)"]
        LN --> LJEPA
    end
```

---

## 4. 关键模块与概念精确界定

| 组件 | 准确是什么？ | 关键不变量 / 为什么这样设计？ |
| :--- | :--- | :--- |
| **`Ref_Mel`** | 同说话人**另一条录音 A** 的 2–3 秒归一化 Mel `[R, 8, 100]` | 抽另一句话（绝不用目标句 B 自己）防止抄答案；零外置 Speaker Encoder 实现零样本音色锚定 |
| **`<BOS_AUDIO>`** | 1 个独立可学习的 `[1, 896]` 向量（`nn.Parameter`） | ① 充当“参考结束 → 正式开讲”的分界线；② 充当第 0 拍发令枪，其输出 $h_0$ 触发预测目标句第 0 拍 $M_0$ |
| **`sys_proj`** | 帧级 2 层 MLP (`800 → 1792 → 896`) + `LayerNorm × sys_scale` | **严格逐拍独立、零卷积、零跨帧混合**（保持真 Encoder-free）；`sys_scale` 设下限 $\ge \text{embed\_rms}$ 防止屏蔽音频 |
| **`L0..L15` (LoRA)** | LLM 前 16 层（原权重冻结 + 7 矩阵 LoRA `r=64`） | **直接复用为 JEPA 的 Context Encoder**，训出的抗漂移与前瞻能力永久留在 LLM 体内 |
| **`ema_sys_proj + ema_L0..L15`** | 左边浅中层的深拷贝影子副本（`requires_grad=False`） | **不参与反向传播、不在优化器里**；每步 `opt.step()` 后仅通过慢速滑动平均更新：$\bar{\theta} \leftarrow 0.996\bar{\theta} + 0.004\theta$ |
| **`L16..L23` (LoRA)** | LLM 后 8 层 + 顶层 `RMSNorm`（不走 `lm_head`） | 接过整条 `[P+R+K, 896]` 做文本进度对齐与音色规划，切片音频位打平为 `h_flat [N_act, 896]` 指挥发声与停声 |

---

## 5. 精确 Predict 目标与 4 项 Loss 公式

训练期全程 **不调用 `Vocos.decode()`**，所有 $B$ 句话的有效拍一次性打包成 `[N_act, ...]` 并行计算总损失：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MF}} + 0.2\,\mathcal{L}_{\text{spectral}} + 1.0\,\mathcal{L}_{\text{stop}} + \lambda_{\text{JEPA}}\,\mathcal{L}_{\text{JEPA}}$$

1. **$\mathcal{L}_{\text{MF}}$（MeanFlow 平均速度场主损失）**：
   - $M_\tau = (1-\tau)M_k + \tau\epsilon$，$v = \epsilon - M_k$；75% 样本取 $r=\tau$（$u_{\text{tgt}} = v$），25% 样本取 $r<\tau$（无梯度 `torch.func.jvp` 计算 $u_{\text{tgt}} = \operatorname{sg}(v - (\tau-r)\frac{du_\theta}{d\tau})$）；
   - 网络以 `h_flat` 调制每层 AdaLN，预测 $u_{\text{pred}} \in \mathbb{R}^{8\times 100}$，与 $u_{\text{tgt}}$ 算自适应反幂加权 MSE。
2. **$\mathcal{L}_{\text{spectral}}$（低噪清晰度 + 85 ms 接缝损失，仅 $\tau < 0.25$）**：
   - 反推 $\hat{M}_k = M_\tau - \tau u_{\text{pred}}$，约束块内 7 步时间差分 L1 与跨块接缝差分 L1 $\|(\hat{M}_{k,0}-\tilde{M}_{k-1,7})-(M_{k,0}-\tilde{M}_{k-1,7})\|_1$。
3. **$\mathcal{L}_{\text{stop}}$（停声头损失）**：
   - `stop_head(h_flat)` 二分类预测句尾最后 1 拍（`BCEWithLogitsLoss(pos_weight=10.0)`）。
4. **$\mathcal{L}_{\text{JEPA}}$（System-Side Clean-Target Causal JEPA，仅训练态）**：
   - 在线分支站在带噪 $\tilde{M}_{\le k-1}$ 位置截出 $h_k^{\text{mid}}$，经 2 层 MLP Predictor 预测干净 EMA 未来 4 拍 $y_{k+\Delta} = \operatorname{sg}(\operatorname{LN}(\bar{h}_{k+\Delta}^{\text{clean}}))$（$\Delta \in \{0,1,2,3\}$，即领先最后输入 +85..+341 ms），算 MSE。

---

## 6. 反向传播梯度流向全景表

| 模块 | 收到的梯度来源 | 更新方式 | 推理部署保留？ |
| :--- | :--- | :--- | :--- |
| **`MeanFlow Head`** | $\nabla(\mathcal{L}_{\text{MF}} + 0.2\mathcal{L}_{\text{spectral}})$ | AdamW (`lr=5e-4`) | ✅ 保留 |
| **`Stop Head`** | $\nabla \mathcal{L}_{\text{stop}}$ | AdamW (`lr=5e-4`) | ✅ 保留 |
| **`JEPA Predictor` $P_\psi$** | $\nabla(\lambda_{\text{JEPA}}\mathcal{L}_{\text{JEPA}})$ | AdamW (`lr=5e-4`) | ❌ **训练完删除** |
| **深层 `L16..L23` LoRA** | 经 `h_flat` 反传的 $\nabla(\mathcal{L}_{\text{MF}} + 0.2\mathcal{L}_{\text{spectral}} + \mathcal{L}_{\text{stop}})$ | AdamW (`lr=2e-4`) | ✅ 保留 |
| **浅中层 `L0..L15` LoRA + `sys_proj`** | 主发声梯度（自 `L23→L16` 下传）**+** $\nabla(\lambda_{\text{JEPA}}\mathcal{L}_{\text{JEPA}})$（`L15` 直接注入） | AdamW (`lr_lora=2e-4`, `lr_proj=5e-4`) | ✅ 保留 |
| **`EMA Target`** | **0 梯度（`torch.no_grad()`）** | 每步 `opt.step()` 后滑动平均 (`0.996`) | ❌ **训练完删除** |
| **`Qwen2.5` 原底座 & `Vocos-24kHz`** | **0 梯度** | 永久冻结 | ✅ 保留 |

---

## 7. 四路对照实验与验收标准（`LibriTTS-R train-clean-100`，12 epochs）

| GPU | 实验组 | 启动参数 | 验证目标 |
| :--- | :--- | :--- | :--- |
| **GPU 2** | **`arm_vae`** | `--head-type vae` | MELLE / Mel-LLM 单步 VAE 基线 |
| **GPU 3** | **`arm_mlp_mf`** | `--head-type mlp_mf` | 扁平 800 维 MLP MeanFlow 对照 |
| **GPU 6** | **`arm_temporal_mf`** | `--head-type temporal_mf` | 块内时序 + 2 帧 Lookback + 接缝损失主推 |
| **GPU 9** | **`arm_temporal_mf_jepa`** | `--head-type temporal_mf --enable-jepa` | 训练态 System-Side Causal JEPA 防漂移与韵律增益 |

对应实现代码：[`src/jepa_duplex/data_p0_tts.py`](../src/jepa_duplex/data_p0_tts.py)、[`src/jepa_duplex/qwen_p0_tts.py`](../src/jepa_duplex/qwen_p0_tts.py)、[`scripts/run_p0_2_qwen_tts.py`](../scripts/run_p0_2_qwen_tts.py)。
