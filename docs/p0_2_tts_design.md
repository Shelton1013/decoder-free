# P0-2 Codec-Free 流式自回归 TTS 技术方案（Mel 空间 One-Step MeanFlow + System-Side Causal JEPA）

> **核心研究问题**：在**无预训练神经音频 Tokenizer / Codec** 的完整物理 Mel-spec（`8×100`）连续自回归生成中，如何**同时保持强文本条件依赖（防止声学历史旁路）、局部跨拍声学连续性与长程自回归生成稳定性**？

---

## 1. 学术生态位与头号研究风险（对照 VoxMel 2026.11）

传统语音大模型最大的结构割裂在于“听”与“说”活在两套互不相通的外部编解码器里：听用语义 Encoder，说用重型 Neural Codec。我们的终极目标是**让听与说统一在同一个连续物理频谱空间（Mel-spec）**。

| 代表工作 | 生成空间 | 是否逐拍流式 AR | 生成机制 | 是否依赖重型神经 Codec | 核心优劣与风险对照 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MELLE / Mel-LLM** | 裸 Mel | ✅ 是 | 单步 VAE + PostNet | ❌ 无（Codec-free） | 对角高斯假设难以刻画多峰频谱细节 |
| **F5-TTS / Matcha / X-Pred MeanFlow** | 裸 Mel | ❌ 否（NAR 或 Token→Mel） | Flow Matching / MeanFlow | ❌ 无波形 Codec | 非单主干端到端自回归发声 |
| **VibeVoice / Haru-4B** | 64 维潜空间 | ✅ 是（7.5 Hz） | 多步扩散 / 1 步 MeanFlow | ✅ **有**（7 层重型 ConvNeXt） | 强依赖独立预训练重型波形 Codec |
| **VoxMel（2026.11, Table 10）** | 24kHz 100-bin Mel | ✅ 是 | Flow Matching | ❌ 无（固定 2D Haar 小波） | **关键警示**：直接对完整裸 Mel 做块自回归英文 WER 高达 **`36.97%`**，经零参数小波分解仅让 Coarse-Mel 进 AR 历史后降至 **`1.89%`** |
| **本方案（P0-2）** | **裸 Mel (`8×100`)** | **✅ 是（11.72 Hz / 85.3 ms）** | **1 步 Temporal MeanFlow + Lookback (+ 训练态 JEPA)** | **❌ 无神经 Codec**（冻结 `Vocos-24kHz`） | **受控验证**：直接检验单步 MeanFlow + 训练态 Causal JEPA 能否在裸 Mel AR 中守住文本依赖并抑制漂移 |

> **头号科学风险——“学会了说话，却没学会读文本”（Acoustic History Shortcut）**：在 $p(M_k \mid \text{Text}, \text{Ref}, M_{<k})$ 中，相邻拍裸 Mel 具有极强的局部时间相关性与高频细节方差，模型极易走阻力最小路径退化为 $p(M_k \mid \text{Ref}, M_{<k})$（音质自然、音色相似，但漏字、重复、长句跑偏）。同时必须通过受控实验检验 **Lookback 与无文本 EMA Target 的 JEPA 究竟是提纯音素状态以抑制漂移，还是会强化对声学历史的过度依赖**。

---

## 2. 声学时钟与“拍（Tick）”定义（对齐 `Vocos-24kHz`）

为在第一阶段彻底隔离声码器训练变量，直接复用冻结的 `charactr/vocos-mel-24khz`（13.53M 参数；`LibriTTS-R test-clean` 实测 GT Mel → Vocos 重建循环 L1 仅 **`0.1210`**）：

| 参数 | 精确值 | 说明 |
| :--- | :--- | :--- |
| **采样率** | `24,000 Hz` | 匹配原生 24 kHz `LibriTTS-R` 录音 |
| **STFT / Mel** | `n_fft=1024`, `hop=256`, `n_mels=100` | 底层 Mel 帧率 `93.75 Hz`（每帧 `10.67 ms`） |
| **1 拍（Tick）定义** | **连续 8 帧打包 = `85.33 ms`**（`11.72 Hz`，对应 `2048` PCM 点） | 每拍 `[8, 100]` 展平为 **`800` 维**，进 LLM 仅占 **1 个序列位置** |
| **全局归一化** | 100 维 `Per-Bin MVN`（`train-clean-100` 拟合） | 实测 100 维 `std ∈ [1.01, 2.35]`，无空频带尖峰；出声前反归一化送 `Vocos` |

---

## 3. 完整架构与双分支训练总图

一条训练样本由**同一说话人的两条不同录音**构成：
- **录音 A（`Ref_Mel`）**：同说话人**另一句话**截取 2–3 秒（$R \in [24, 36]$ 拍，评测固定 32 拍 ≈ 2.73 s），零样本锚定音色，**不算 Loss**；
- **录音 B（`Target_Mel`）**：与 `Text` 对应的**目标句本身**，共 $K$ 拍 $M_0, M_1, \dots, M_{K-1} \in \mathbb{R}^{8 \times 100}$；
- **在线带扰动历史（Diffusion Forcing）**：$\tilde{M}_k = M_k + 0.08\,\eta_k$（$\eta_k \sim \mathcal{N}(0, I)$）。

```mermaid
flowchart TD
    subgraph IN["1. 四路异构输入（各走独立入口，统一映射为 896 维再沿时间轴拼接）"]
        T["Text 词 ID (P tokens)"] --> TE["Qwen embed_tokens (冻结)"] --> E1["[P, 896]"]
        R["Ref_Mel 录音A [R, 8, 100]"] --> SP1["sys_proj 2层帧级MLP (800->896)"] --> E2["[R, 896]"]
        B["BOS_AUDIO 可学起始向量"] --> E3["[1, 896]"]
        M["录音B 右移1拍加噪 M_tilde_0..K-2 [K-1, 8, 100]"] --> SP2["sys_proj (共享权重, 逐拍独立)"] --> E4["[K-1, 896]"]
    end

    E1 & E2 & E3 & E4 --> CAT["torch.cat 沿时间轴拼接 -> [P+R+K, 896]"]

    subgraph ONLINE["2. 在线主干 (Qwen2.5-0.5B, 原底座冻结 + 全24层 LoRA r=64)"]
        CAT --> L_SHALLOW["浅中层 L0..L15 (兼任 JEPA Context Encoder)"]
        L_SHALLOW -->|"整条 [P+R+K, 896] 原封不动继续上行"| L_DEEP["深层 L16..L23 + 顶层 RMSNorm (文本对齐与声学规划)"]
        L_DEEP -->|"不走 lm_head, 切片音频位打平"| HFLAT["h_flat [N_act, 896]"]
    end

    subgraph HEADS["3. 顶层发声与停声头"]
        HFLAT --> STOP["Stop Head -> 1维 logit"] --> LSTOP["L_stop (BCE, pos_weight=10)"]
        HFLAT -->|"经 AdaLN 调制每层 scale/shift/gate"| MF["4层 Temporal MeanFlow Head"]
        LB["Lookback 前2帧 + 加噪 M_tau [N, 2+8, 100]"] --> MF
        MF --> UPRED["输出平均速度场 u_pred [N, 8, 100]"]
        UPRED --> LMF["L_MF (75% FM + 25% stopgrad JVP)"]
        UPRED --> LSPEC["L_spectral (仅 r==tau 且 tau<0.25: 块内差分 + 跨拍预测接缝L1)"]
    end

    subgraph JEPA["4. 训练态 System-Side Causal JEPA (推理整块删除, 0开销)"]
        L_SHALLOW -->|"切片音频位 h_mid [B, max_K, 896] (保持梯度)"| JPRED["JEPA Predictor P_psi (2层MLP + 4步距嵌入)"]
        CLEAN["100% 干净完整录音B M_0..K-1 [B, max_K, 8, 100]"] --> EMA["EMA Target Encoder (ema_sys_proj + ema_L0..L15, eval无梯度)"]
        EMA --> LN["LayerNorm + stop_gradient -> 干净未来目标 y_{k+0..3}"]
        JPRED -->|"仅在 k+Delta < K_b 有效掩码内预测 +85..+341 ms"| LJEPA["L_JEPA (Masked MSE)"]
        LN --> LJEPA
    end
```

---

## 4. 关键模块精确界定

| 组件 | 准确定义 | 关键不变量 / 为什么这样设计？ |
| :--- | :--- | :--- |
| **`Ref_Mel`** | 同说话人**另一条录音 A** 的 2–3 秒归一化 Mel `[R, 8, 100]` | 绝不用目标句自身，防止抄袭泄漏；零外置 Speaker Encoder 实现零样本音色克隆 |
| **`<BOS_AUDIO>`** | 1 个独立可学习 `[1, 896]` 向量（`nn.Parameter`） | 标记“参考音色结束 → 目标句第 0 拍开始”，其输出 $h_0$ 预测目标句第 0 拍 $M_0$ |
| **`sys_proj`** | 帧级 2 层 MLP (`800 → 1792 → 896`) + `LayerNorm × sys_scale` | **严格逐拍独立、零卷积、零跨拍混合**；`sys_scale` 设下限 $\ge \text{embed\_rms}$ 防止屏蔽音频 |
| **`L0..L15` (LoRA)** | LLM 前 16 层（原权重冻结 + LoRA `r=64`） | 兼任 JEPA Context Encoder，辅助损失塑造的表征能力永久内化在 LLM 浅中层 |
| **`ema_sys_proj + ema_L0..L15`** | 在线浅中层的深拷贝影子副本（`requires_grad=False`, 固定 `eval()`） | **零梯度、不在优化器中**；每步 `opt.step()` 后滑动平均更新 $\bar{\theta} \leftarrow 0.996\bar{\theta} + 0.004\theta$ |
| **`L16..L23` (LoRA)** | LLM 后 8 层 + 顶层 `RMSNorm`（不经 `lm_head`） | 负责跨模态读取 `Text` 进度与 `Ref_Mel` 音色，输出 `h_flat [N_act, 896]` 驱动发声头 |

---

## 5. 精确 Predict 目标与修正后的 4 项 Loss 公式

训练期全程 **不调用 `Vocos.decode()`**，总损失为：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MF}} + 0.2\,\mathcal{L}_{\text{spectral}} + 1.0\,\mathcal{L}_{\text{stop}} + \lambda_{\text{JEPA}}\,\mathcal{L}_{\text{JEPA}}$$

### 5.1 主发声损失 $\mathcal{L}_{\text{MF}}$（MeanFlow 平均速度场回归）
- 采样 $\epsilon \sim \mathcal{N}(0, I) \in \mathbb{R}^{8 \times 100}$ 与时间对 $0 \le r \le \tau \le 1$（**75% 取对角 $r=\tau$ 记为布尔掩码 `fm_mask`，25% 取非对角 $r<\tau$**）：
  $$M_\tau = (1-\tau)\,M_k + \tau\,\epsilon, \qquad v = \epsilon - M_k$$
- **Target**：75% `fm_mask` ($r=\tau$) 取 $u_{\text{tgt}} = v$；25% `~fm_mask` ($r<\tau$) 在 `torch.no_grad()` 下由 `torch.func.jvp` 计算 $u_{\text{tgt}} = \operatorname{sg}\!\big(v - (\tau-r)\frac{du_\theta}{d\tau}\big)$；
- **自适应反幂加权 MSE**：$\text{err}_n = \frac{1}{800}\|u_{\text{pred},n} - u_{\text{tgt},n}\|_2^2$，$w_n = (\operatorname{sg}(\text{err}_n) + 10^{-3})^{-0.5}$，$\mathcal{L}_{\text{MF}} = \operatorname{mean}_n(w_n \cdot \text{err}_n)$。

### 5.2 低噪清晰度与真实跨拍预测接缝损失 $\mathcal{L}_{\text{spectral}}$
- **仅在瞬时流匹配对角分支且低噪的子集** $S_{b,k} = \mathbb{1}[\tau_{b,k} < 0.25 \;\wedge\; r_{b,k} = \tau_{b,k}]$（`(tau < 0.25) & fm_mask`）上反推干净端点估计 $\hat{M}_{b,k} = M_{\tau,b,k} - \tau_{b,k}\,u_{\text{pred},b,k}$（不在 $0 < r < \tau$ 区间套用，避免干扰区间自洽训练）；
- **块内时间差分 + 句内相邻预测块接缝差分**（严格在同一句话 $b$ 内且 $S_{b,k-1} = S_{b,k} = 1$ 时计算）：
  $$\mathcal{L}_{\text{spectral}} = \operatorname{mean}_{S_{b,k}=1}\big\|\Delta_t \hat{M}_{b,k} - \Delta_t M_{b,k}\big\|_1 + \operatorname{mean}_{\substack{1 \le k < K_b \\ S_{b,k-1}=S_{b,k}=1}}\Big\|\big(\hat{M}_{b,k,0} - \operatorname{sg}(\hat{M}_{b,k-1,7})\big) - \big(M_{b,k,0} - M_{b,k-1,7}\big)\Big\|_1$$

### 5.3 停声头损失 $\mathcal{L}_{\text{stop}}$
- `stop_head(h_flat)` 二分类预测句尾最后 1 拍（`BCEWithLogitsLoss(pos_weight=10.0)`）。

### 5.4 带有效越界掩码的 System-Side Causal JEPA 损失 $\mathcal{L}_{\text{JEPA}}$
- 在线分支站在 $k-1$ 截出 $h_{b,k}^{\text{mid}}$，预测干净 EMA 未来 4 拍 $y_{b,k+\Delta} = \operatorname{sg}(\operatorname{LN}(\bar{h}_{b,k+\Delta}^{\text{clean}}))$（$\Delta \in \{0,1,2,3\}$，领先最后声学输入 **+85..+341 ms**），由掩码 $m_{b,k,\Delta} = \mathbb{1}[k+\Delta < K_b]$ 严格排除越界 Padding：
  $$\mathcal{L}_{\text{JEPA}} = \frac{1}{4}\sum_{\Delta=0}^{3} \frac{\sum_{b,k} m_{b,k,\Delta}\,\big\|P_\psi(h_{b,k}^{\text{mid}} + e_\Delta) - y_{b,k+\Delta}\big\|_2^2}{896 \sum_{b,k} m_{b,k,\Delta}}$$

---

## 6. 推理与声码器两步验证协议

原版 `Vocos-24kHz` 具有 **55 帧对称卷积感受野（左右各 27 帧 + iSTFT 重叠 ≈ 29 帧上下文）** 且 `center=True` 独立解码 8 帧仅输出 `1792` 点，因此严格拆为两步验证：
1. **Step 1（当前主实验）**：LLM + MeanFlow 逐拍流式生成 Mel → 拼接完整 `[1, 100, 8K]` → **整句调用 `Vocos.decode()`**，纯净评估声学模型的 WER / SIM / 接缝跳变 / 漂移；
2. **Step 2（波形流式播放验证）**：对比 `[历史 29 帧 | 当前 8 帧 | 未来 29 帧]` 滑窗裁剪中央 `2048` 点与 Stage 0 纯因果流式 Vocoder。

---

## 7. 四卡实验矩阵与三项零训练成本诊断实验

| GPU | 实验组 | 启动参数 | 验证目标 |
| :--- | :--- | :--- | :--- |
| **GPU 2** | **`arm_vae`** | `--head-type vae` | MELLE 单步连续 Mel VAE + PostNet 基线 |
| **GPU 3** | **`arm_mlp_mf`** | `--head-type mlp_mf` | 4L 扁平 800 维单步 MeanFlow 高维生成基线 |
| **GPU 6** | **`arm_temporal_mf`** | `--head-type temporal_mf` | 局部时序结构组合（Temporal Block + 2 帧 Lookback + 预测接缝 Loss） |
| **GPU 9** | **`arm_temporal_mf_jepa`** | `--head-type temporal_mf --enable-jepa` | 训练态局部未来预测（+85..+341 ms Causal JEPA）防漂移与文本依赖对照 |

配套零成本诊断套件 [`scripts/eval_p0_2_diagnostics.py`](../scripts/eval_p0_2_diagnostics.py)：
- **实验 A（Text Reliance $R_{\text{text}}$）**：固定声学历史与噪声，对比正确/错误/空白文本下的预测 Loss 增幅；
- **实验 B（Rollout 误差累积）**：对比 `Teacher Forcing (W=1)` / `Short (W=4)` / `Medium (W=16)` / `Full Rollout`；
- **实验 C（长句分段评测）**：按 `0–5 s` / `5–10 s` / `10–20 s` / `20–30 s` 统计 WER、Speaker SIM、重复率与早停率。
