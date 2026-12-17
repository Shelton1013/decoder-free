# Encoder-free & Decoder-free 全双工语音大模型深度研读与专家汇报

本仓库包含**两份面向不同受众的交互式 HTML 报告**，共享 13 张官方论文架构原图与 5 张原创高清原理矢量 SVG，支持暗/亮主题切换、KaTeX 公式渲染、目录高亮与点击图片全屏放大：

| 版本 | 入口文件 | 适用场景与特点 |
| :--- | :--- | :--- |
| **个人研读版（从零精读）** | [`index.html`](./index.html) | 适合系统学习与备查：含零基础音频课（80 维 Log-Mel、RVQ 三层手算、AR/NAR、CE vs 扩散 MSE）、PyTorch 核心伪代码、新手排错视角与篇间承上启下 |
| **专家汇报版（组会/评审 + PPT 演讲模式）** | [`expert.html`](./expert.html) | 适合面向领域专家做技术汇报与立项评审：去除基础科普与图文 Transfusion 支线，100% 聚焦 6 大纯语音范式（12 页紧凑结构，按 `MELLE → KALL-E → Mel-LLM → VibeVoice → Haru-4B → JEPA` 演进），内置 **一键切换 PPT 演讲翻页模式（按 `P` 键进入，`← / →` 翻页）**，并以 **JEPA-Duplex 最终定稿架构（Encoder-free · VQ-free · Codec-free 全双工）+ 三大核心研究创新 + Stage 0–4 训练路线 + P0→P2 风险优先验证计划** 收官 |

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
├── src/jepa_duplex/                     # JEPA-Duplex Track-A 核心包（Modules 1–5）
│   ├── config.py                        # 统一 24 kHz / 12.5 Hz (80 ms) 音频与架构超参
│   ├── causal_mel.py                    # Step 0 严格零前瞻 Causal Mel（NumPy + PyTorch）与 Per-Bin MVN
│   ├── causal_vocoder.py                # Stage 0 轻量流式因果 Vocoder (2–5M) + MR-STFT / 多尺度判别器
│   ├── frontend.py                      # M1 三流单位置相加前端（Linear_user / Linear_sys / Text Embedding）
│   ├── backbone_jepa.py                 # M2 Unified Causal LLM (L1–20 LoRA, L21–32 冻结) + 训练态干净用户 JEPA
│   ├── heads.py                         # M3 三路解耦输出头（Text / Speech Activity / Turn-taking）
│   ├── meanflow.py                      # M4 8×80 Mel 空间 One-Step MeanFlow（支持 mlp 与 temporal+lookback 消融）
│   ├── playback.py                      # M5B PlaybackController（防截断持续音、8 ms 淡出与实际播放回灌）
│   └── model.py                         # 完整 JEPADuplexModel（Stage 1–4 冻结调度、JEPA 剪枝与 80 ms 流式推理）
├── scripts/                             # P0–P2 分阶段实验与训练入口
│   ├── train_p0_vocoder.py              # P0-1 / Stage 0 轻量因果 Vocoder 独立预训练与流式验收
│   ├── train_p0_meanflow_tts.py         # P0-2 / Stage 2 Mel 空间 MeanFlow 4L MLP vs Temporal 消融
│   ├── train_p0_jepa_asr.py             # P0-3 / Stage 1 Encoder-free LLM ± Causal JEPA 对照实验
│   └── train_full_duplex.py             # P1/P2 / Stage 3–4 全双工抗回声联调、策略微调与 80 ms 实时推理测速
├── tests/                               # 自动化验证套件
│   ├── test_causal_mel_and_playback.py  # 纯 NumPy 严格因果零前瞻、流式等价、MVN 与 PlaybackController 测试
│   └── test_torch_pipeline.py           # PyTorch 全链路单元测试（Vocoder/JEPA/MeanFlow JVP/Stage 冻结/流式推理）
└── assets/
    ├── style.css / app.js               # 个人版样式与交互
    ├── expert.css / expert.js           # 专家版样式与 PPT 演讲翻页引擎
    ├── figures/                         # 13 张官方论文原图（含 Haru-4B 动态架构 SVG）
    └── diagrams/                        # 原创高清原理与架构蓝图矢量 SVG
```
