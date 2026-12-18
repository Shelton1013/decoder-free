# Encoder-Free & Codec-Free Speech-LLM with Training-Only Causal JEPA

本仓库包含完整的 **Encoder-Free & Codec-Free Speech-LLM（Mel-LLM + Training-Only Causal JEPA）** 研究代码、论文级架构图谱、三方案受控验证套件，以及前期全双工语音大模型文献深度研读报告。

## 最新核心方案与论文级架构文档（2026-12 更新）

我们以原版 **Mel-LLM (`arXiv:2606.10231`) / MELLE (`arXiv:2407.08551`)** 为严格受控基线（固定顶层任务头与零开销推理图完全一致），在 `Qwen2.5-0.5B` 与 `Qwen3-1.7B` 双尺度上，同时在 **ASR / 强噪 ASR / VoiceBench Spoken QA** 与 **Zero-Shot Codec-Free Mel TTS (`r=2` Latent Sampling + 5-Layer Conv1D Post-Net)** 上开展三路严格单变量对比：

1. **方案 A · Pure Mel-LLM Baseline** (`--aux-mode none`)
2. **方案 B · Shallow-Tap External-MLP Causal JEPA** (`--jepa-predictor-mode mlp`)
3. **方案 C · Upper-LLM-as-JEPA-Predictor / Clean-Target Self-Predictive Speech-LLM ★** (`--jepa-predictor-mode upper_llm`) — 复用高层 LLM (`L_k..L_{N-1}`) 作为非线性时序与跨模态预测主干，配无激活单层线性读出 `LinearJEPAReadout`，使 JEPA 梯度覆盖全层可训练 LoRA（并为 ASR 顶层音频位提供直接监督），推理期移除辅助线性读出与 EMA 教师保持 **+0 参数 / +0 ms 延迟**；同时支持 **2×2 正交消融**（`D: mid_linear`、`E: upper_mlp`）与 **每层梯度余弦相似度 $\cos\theta_l$ 探针**。

| 文档 / 入口 | 文件路径 | 说明 |
| :--- | :--- | :--- |
| **论文级矢量架构图与实验全景（HTML）** | [`docs/jepa_mel_llm_plan.html`](./docs/jepa_mel_llm_plan.html) | 含 **Figures 1–3** 高清矢量论文图（端到端双流管线、三方案并排精细对照、严格因果时间对齐几何），支持训练/推理切换与一键导出 `.svg` |
| **三方案技术规范与复现命令（Markdown）** | [`docs/jepa_mel_llm_design.md`](./docs/jepa_mel_llm_design.md) | 完整数学公式、防残差捷径铁律、Mel-LLM 6 项原版机制补齐、实证结论与 10 卡复现命令 |
| **P0-2 TTS 设计与三维诊断文档** | [`docs/p0_2_tts_design.md`](./docs/p0_2_tts_design.md) | Codec-Free 流式 TTS 机制与 Exp A/B/C/D 诊断协议 |
| **前期文献深度研读版（从零精读）** | [`index.html`](./index.html) | 零基础音频课 + 6 篇经典连续语音大模型源码级拆解 |
| **专家汇报版（含 PPT 演讲模式）** | [`expert.html`](./expert.html) | 12 页组会立项汇报（按 `P` 键切换 PPT 翻页模式） |

---

## 覆盖核心文献与架构（2023 – 2026）

1. **MELLE** (`arXiv:2407.08551`) — 去 VQ 与 AR+NAR，锚定先验 $\mathcal{N}(\mathbf{y}_t, \mathbf{I})$ 与 $\mathcal{L}_{\text{flux}}$ 打破强时间自相关拷贝捷径
2. **Transfusion** (`arXiv:2408.11039`) — 单一共享 Transformer、Hybrid Attention Mask 信息论必然性与多步去噪分岔原理
3. **KALL-E** (`arXiv:2412.16846`) — Flow-VAE 强 KL（$\beta$ 重建-生成帕累托权衡）、仿射耦合层与纯 KL Next-Distribution 预测
4. **VibeVoice** (`arXiv:2508.19205`) — 3200× 极限压缩至 7.5 Hz、$\sigma$-VAE 防塌缩、双路解耦与 4 层逐帧扩散头
5. **Mel-LLM** (`arXiv:2606.10231`) — 真 Encoder-free 12.5 Hz 裸梅尔、逐层 LoRA 自发层级分化与声学-语义信息瓶颈权衡
6. **Haru-4B** (`higurashi-ai/Haru-4B`, 2026) — 7.5 Hz 语音-文本 1:1 匹配单位置三流相加 + MeanFlow 平均速度场 1 步采样原生全双工
7. **JEPA 与 Audio/Speech JEPA 家族** — I-JEPA (`2301.08243`)、A-JEPA (`2311.15830`)、Audio-JEPA (`2507.02915`)、WavJEPA (`2509.23238`)、JEPA-Tokenizer (`2512.07168`)、S-JEPA / GLaS-JEPA / AV-JEPA，以及与 Flow-VAE 的互信息对立统一

## 浏览与在线部署

- **本地打开**：克隆后在浏览器直接打开 [`index.html`](./index.html) 或 [`expert.html`](./expert.html)。
- **GitHub Pages**：在仓库 `Settings → Pages` 将 Source 设为 `main` 分支根目录 `/`，即可通过：
  - 最新三方案论文级架构图谱：`https://shelton1013.github.io/decoder-free/docs/jepa_mel_llm_plan.html`
  - 个人研读版：`https://shelton1013.github.io/decoder-free/`
  - 专家汇报版：`https://shelton1013.github.io/decoder-free/expert.html`

## JEPA-Duplex Track-A 可运行代码与验证套件

本仓库同时提供 **JEPA-Duplex Track-A（Encoder-free · VQ-free · Codec-free · Single-Backbone · One-Step Full-Duplex）** 的模块化 PyTorch 实现、P0–P2 分阶段验证脚本与严格因果测试套件：

### 快速运行（本地测试 & GPU 服务器 P0→P2 冒烟）

```bash
# 1. 本地无 PyTorch 也可直接验证 Step 0 严格零前瞻因果 Mel、流式等价性、Per-Bin MVN 与 PlaybackController
PYTHONPATH=src pytest -v tests/

# 2. 在 GPU 服务器安装 PyTorch 依赖后，运行完整单元测试（含 Vocoder 流式等价、MeanFlow JVP、JEPA EMA/剪枝与 80 ms 闭环）
pip install -r requirements.txt
PYTHONPATH=src pytest -v tests/

# 3. P0-1 / Stage 0：独立预训练 2–5M 轻量因果 Vocoder + 计算全局 Per-Bin MVN（先跑 --synthetic 冒烟，再接 --wav-dir）
python3 scripts/train_p0_vocoder.py --synthetic --steps 20 --initial-channels 128 --out-dir runs/stage0_debug

# 4. P0-2 / Stage 2：640 维 Mel 空间 One-Step MeanFlow 消融（对比 mlp vs temporal / lookback 与 1 vs 2 vs 8 步采样）
python3 scripts/train_p0_meanflow_tts.py --synthetic --head-type temporal --steps 30
python3 scripts/train_p0_meanflow_tts.py --synthetic --head-type mlp --no-lookback --steps 30

# 5. P0-3 / Stage 1：Encoder-free LLM +/- Clean-User Causal JEPA 严格对照（推理自动剪枝 JEPA 保持零开销）
python3 scripts/train_p0_jepa_asr.py --synthetic --enable-jepa --steps 30
python3 scripts/train_p0_jepa_asr.py --synthetic --no-jepa --steps 30

# 6. P1 & P2 / Stage 3–4：抗回声混合输入全双工联调 + 策略微调 + 80 ms 实时闭环测速
python3 scripts/train_full_duplex.py --synthetic --stage3-steps 20 --stage4-steps 10 --infer-ticks 15
```

## 目录结构

```text
.
├── index.html                           # 个人研读版（从零精读 + PyTorch 伪代码 + 模块拆解图）
├── expert.html                          # 专家汇报版（设计原理深挖 + 内置 PPT 翻页模式）
├── requirements.txt                     # Python / PyTorch 依赖清单
├── README.md
├── docs/
│   ├── jepa_mel_llm_plan.html           # 论文级三方案交互式矢量图谱（Figures 1–3 + 一键导出 SVG）
│   ├── jepa_mel_llm_design.md           # 三方案完整技术方案、数学目标与 10 卡复现命令
│   └── p0_2_tts_design.md               # Codec-Free TTS 架构与 Exp A/B/C/D 诊断说明
├── src/jepa_duplex/                     # 核心 PyTorch 模型与数据模块
│   ├── qwen_p0_asr.py                   # Qwen2.5/Qwen3 纯无编码器 ASR/QA（None / External-MLP / Upper-LLM LinearJEPAReadout）
│   ├── qwen_p0_tts.py                   # 原版 Mel-LLM/MELLE r=2 Latent Sampling + Post-Net + 0.5 PreNet + Joint ASR + JEPA (MLP/Upper-LLM)
│   ├── data_p0.py / data_p0_tts.py      # LibriSpeech / MUSAN / VoiceBench / LibriTTS-R 完整短句对齐数据管线
│   ├── config.py / causal_mel.py        # 因果 Mel 与全局 Per-Bin MVN
│   ├── causal_vocoder.py / meanflow.py  # 因果声码器与 MeanFlow 探索模块
│   └── frontend.py / backbone_jepa.py / heads.py / playback.py / model.py
├── scripts/                             # 真实 Qwen2.5/Qwen3 训练与自动化评测入口
│   ├── run_p0_3_qwen_jepa.py            # ASR + 5dB/0dB 抗噪 + VoiceBench QA 三方案受控训练与评测
│   ├── run_p0_2_qwen_tts.py             # Zero-Shot Mel-LLM TTS 三方案受控训练与 Whisper WER 评测
│   ├── eval_p0_2_diagnostics.py         # 零训练成本 Exp A/B/C/D（拆开 Pre-PostNet 因果误差与自由生成 WER）
│   ├── eval_jepa_grad_cosine.py         # 每层梯度余弦相似度 cos(theta_l) 探针（定量检验协同 vs 冲突）
│   └── train_p0_*.py / train_full_duplex.py
├── tests/                               # 自动化验证套件
│   ├── check_upper_jepa.py              # 2x2 矩阵（mlp/upper_llm/mid_linear/upper_mlp）梯度流向、EMA 确定性与零导出校验
│   ├── test_causal_mel_and_playback.py  # 纯 NumPy 严格因果零前瞻、流式等价、MVN 与 PlaybackController 测试
│   └── test_torch_pipeline.py           # PyTorch 全链路单元测试（Vocoder/JEPA/MeanFlow JVP/Stage 冻结/流式推理）
└── assets/
    ├── style.css / app.js               # 个人版样式与交互
    ├── expert.css / expert.js           # 专家版样式与 PPT 演讲翻页引擎
    ├── figures/                         # 13 张官方论文原图（含 Haru-4B 动态架构 SVG）
    └── diagrams/                        # 原创高清原理与架构蓝图矢量 SVG
```
