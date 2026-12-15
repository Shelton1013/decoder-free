# Encoder-free & Decoder-free 全双工语音大模型深度研读报告

本仓库收录一份面向入门与进阶研究者的交互式 HTML 深度研读报告（[`index.html`](./index.html)），系统梳理从离散 RVQ 到连续单主干全双工与 JEPA 世界模型的完整演化主线：

- **前置零基础课程**：80 维 Log-Mel 推导与帧率公式、Neural Codec LM / RVQ 三层手算例、AR vs NAR、Cross-Entropy vs 多步扩散 MSE 原理
- **逐篇精读（含官方论文原图 + PyTorch 核心伪代码 + 篇间“演化接力棒”）**：
  1. **MELLE** (`arXiv:2407.08551`) — 去 RVQ 与 AR+NAR，单阶段连续梅尔自回归 + Latent Sampling + 四项联合损失
  2. **Transfusion** (`arXiv:2408.11039`) — 单一共享 Transformer + 混合注意力掩码（因果 + 块内双向）+ 离散/连续联合反传
  3. **KALL-E** (`arXiv:2412.16846`) — Flow-VAE（含 Normalizing Flow 仿射耦合层原理与代码）+ 纯 KL Next-Distribution 预测
  4. **VibeVoice** (`arXiv:2508.19205`) — 3200× 压缩至 7.5 Hz（64 维连续 + 7 级 ConvNeXt + $\sigma$-VAE）+ 4 层逐帧扩散头
  5. **Mel-LLM** (`arXiv:2606.10231`) — 真 Encoder-free 直读 12.5 Hz 裸梅尔 + 逐层 LoRA 冻结规律 + 探索性 VAE TTS 分支剖析
  6. **Haru-4B** (`higurashi-ai/Haru-4B`, 2026) — 7.5 Hz 因果 VibeVoice + Qwen3.5-4B 单位置三流相加 + MeanFlow 1 步原生全双工
  7. **JEPA 与 Audio/Speech JEPA 家族** — I-JEPA (`2301.08243`)、A-JEPA (`2311.15830`)、Audio-JEPA (`2507.02915`)、WavJEPA (`2509.23238`)、JEPA-Tokenizer (`2512.07168`)、S-JEPA / GLaS-JEPA / AV-JEPA
- **终极收束**：七大范式 10 维度全景对照总表、两种 “Decoder-free”（左脑理解预判 vs 右脑声波发声）辨析，以及 **JEPA-Duplex** 全双工研究蓝图与 4 个消融课题。

## 浏览方式

- **本地直接打开**：克隆后在浏览器中直接打开 [`index.html`](./index.html) 即可浏览（支持暗/亮主题切换、侧边目录高亮、公式渲染、代码复制与点击图片全屏放大）。
- **GitHub Pages**：在仓库 `Settings → Pages` 将 Source 设为 `main` 分支根目录，即可通过 `https://shelton1013.github.io/decoder-free/` 在线访问。

## 目录结构

```text
.
├── index.html                   # 完整交互式 HTML 报告
├── README.md
└── assets/
    ├── style.css                # 排版与暗/亮主题样式
    ├── app.js                   # 目录高亮、主题切换、代码复制、全屏看图
    ├── figures/                 # 13 张官方论文架构原图（含 Haru-4B 动态 SVG）
    └── diagrams/                # 5 张原创高清原理与架构蓝图矢量 SVG
```
