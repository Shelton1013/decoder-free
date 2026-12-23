# Encoder-Free & Codec-Free Speech-LLM with Training-Only Causal JEPA

本仓库实现 **Align-First Clean-Target Self-Predictive Learning for Encoder-Free & Codec-Free Speech Language Models**，以原版 **Mel-LLM (`arXiv:2606.10231`) / MELLE (`arXiv:2407.08551`)** 为严格对称基线：

- **理解侧（ASR / 强噪 ASR / Spoken QA）**：无独立语音编码器（裸 Log-Mel Patch → 2 层帧级 MLP → Pretrained Qwen + 全层 LoRA → 冻结 `lm_head`）。
- **生成侧（Zero-Shot Codec-Free Mel TTS）**：无神经音频 Tokenizer / Codec（同一 LLM 主干 → `TrueMELLEHead` 连续 Mel 隐采样 + 5 层 Conv1D Post-Net / 或 1-Step `Temporal MeanFlow` → 冻结 `Vocos-24kHz`）。
- **训练期核心机制（Align-First Clean-Target Causal JEPA）**：先以少量音文配对数据建立跨模态对齐起点（Align-First），再在海量无标注/带噪语音上通过在线分支预测 **100% 干净无噪独立 EMA Teacher** 的多步未来隐表征，并在训练后段余弦退火至 `0.0` 完全退出；**导出推理权重时 100% 移除 `jepa_predictor.*`、`ema_*` 与 `ctc_head.*`，实现严格 `+0` 额外推理参数、`+0 ms` 额外推理延迟**。

> **详细技术规范与前期 40+ 组配对实验结果**：见 [`docs/jepa_mel_llm_design.md`](./docs/jepa_mel_llm_design.md) 与交互式矢量架构图谱 [`docs/jepa_mel_llm_plan.html`](./docs/jepa_mel_llm_plan.html)。

---

## 一、新服务器从零部署完整指南（Step-by-Step）

假设新服务器大容量数据盘挂载在 `/data`（请按实际路径替换下文中的 `DATA_ROOT` 与 `MODEL_ROOT`）。

### Step 1：克隆仓库、安装依赖并运行单测自检

```bash
git clone https://github.com/Shelton1013/decoder-free.git
cd decoder-free

# 建议使用 Python 3.10+ 与 CUDA 12.x PyTorch 环境
conda create -n jepa_speech python=3.10 -y
conda activate jepa_speech

pip install -r requirements.txt

# （可选，加速数据集并行下载）安装 aria2
# sudo apt-get update && sudo apt-get install -y aria2 libsndfile1 ffmpeg

# 一键运行全链路单测（校验 P0-1 零幽灵拷贝、P0-2 MUSAN 隔离、16k_40ms/vocos24k_43ms 前端、零拷贝切片与多进程 DDP 梯度同步）
PYTHONPATH=src python tests/test_large_scale_upgrades.py
```

看到 `=== ALL 5 LARGE-SCALE & P0 AUDIT TEST SUITES PASSED 100%! ===` 即说明代码与环境 100% 正常。

---

### Step 2：下载并抽取 `Qwen3-Omni` 无编码器 Thinker 主干（及评测模型）

为严格对标原版 Mel-LLM（借用多模态预训练 LLM 内部的百万小时音文对齐先验，同时 **100% 物理删除语音编码器**），`download_models.py` 在下载 `Qwen/Qwen3-Omni-30B-A3B-Instruct`（或 `Qwen/Qwen2.5-Omni-3B / 7B`）后会自动调用 `scripts/extract_omni_backbone.py`，在磁盘上 **100% 剥离 `audio_tower`、`visual`、`talker` 与 `code2wav`**，仅导出纯净的 `Thinker-NoEncoder` 语言主干；同时模型代码对 `>=3B / MoE` 主干自动启用 **零底座复制的 PEFT 双适配器 EMA（`+0.00 GB` 冻结底座冗余显存，省去 ~41 GB 显存）**。

> **显存选型提示**：
> - **80 GB 显存卡（A100-80G / H100 / H800）**：直接使用 **`Qwen/Qwen3-Omni-30B-A3B-Instruct`**（总参 30B、每 token 激活 3B 的 MoE Thinker，剥离编码器后 BF16 主干约 `61 GB`，配合零复制 EMA + `--grad-checkpointing` 单卡约 `65–68 GB` 即可流畅跑）；
> - **48 GB 显存卡（A6000 / L40S）**：`Qwen3-Omni` 官方未发小尺寸稠密版，建议改传 `--llms Qwen/Qwen2.5-Omni-7B`（主干 `~14 GB`）或 `Qwen/Qwen2.5-Omni-3B`（主干 `~6 GB`），同样自动剥离编码器导出纯 `Thinker-NoEncoder`！

```bash
export DATA_ROOT=/data/jepa_duplex_data
export MODEL_ROOT=/data/models

# 一键下载 Qwen3-Omni + 自动物理剥离编码器导出 Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder
# （加 --delete-raw-omni-after-extract 可在抽取完成后自动删掉原始带编码器目录，立省 ~65 GB 磁盘）
python3 scripts/download_models.py \
  --model-root "${MODEL_ROOT}" \
  --data-root "${DATA_ROOT}" \
  --llms Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --delete-raw-omni-after-extract
```

---

### Step 3：所需数据集清单与一键下载 / 零拷贝切片指令

#### 1. 双线实验所需数据集总览表

| 数据集 | 所属实验线 | 用途 | 语音规模 | 预计占用磁盘（含压缩包/解压后） | 获取方式 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **LibriSpeech-960h** | **主线 A + B** | 标注 ASR 训练（`100h` / 全量 `960h`）、验证（`dev-clean/other`）、测试（`test-clean/other`）及主线 B 的 `T0` 统一底座热启动 | `960 h` + Dev/Test | `~60 GB` / `~65 GB` | `download_large_scale_datasets.sh` 自动从 OpenSLR (SLR12) 拉取 |
| **MUSAN** | **主线 A** | 在线抗噪训练 + `5dB / 0dB` 强噪测试（代码自动按文件 85% / 15% 严格无重叠划分训练池与评测池） | `~109 h` 噪声/音乐 | `~11 GB` / `~11 GB` | `download_large_scale_datasets.sh` 自动从 OpenSLR (SLR17) 拉取 |
| **Libri-Light (`small` / `medium`)** | **主线 A ★** | **核心海量无标注纯音频 JEPA 数据**（强制 `text=""`，利用官方 VAD JSON 生成 `4–16s` 零拷贝 `SoundFile.seek` 清单，**0 额外音频拷贝**） | `small`: `577 h`<br>`medium`: `5,193 h` | `small`: `~35 GB`<br>`medium`: `~320 GB` | `download_large_scale_datasets.sh` 自动从 Meta 官方源拉取并生成 JSONL |
| **LibriTTS-R (Full 585h)** | **主线 B ★** | **24 kHz 高音质 Codec-Free Zero-Shot TTS 全量训练与评测**（`train-clean-100 + 360 + other-500` = `585 h`，`2,311` 说话人） | `585 h` + Dev/Test | `~85 GB` / `~95 GB` | `download_large_scale_datasets.sh` 自动从 OpenSLR (SLR141) 拉取 |
| **VoiceBench (`openbookqa`)** | **主线 A** | 端到端语音问答（Spoken QA）理解能力零样本评测（455 题） | `455` 条 | `~1 GB` | 已由 Step 2 `download_models.py` 自动下载 |
| **GigaSpeech (`M` / `XL`，可选)** | **主线 A 扩展** | 跨域多场景（播客/YouTube/有声书）无标注 JEPA 扩展或跨域 `GigaSpeech-TEST` 评测 | `1,000 h` / `10,000 h` | `~150 GB` / `~1.2 TB` | 需申请官方权限后运行 `build_large_scale_manifests.py --mode gigaspeech` |

> **建议预留磁盘空间**：全套 `LibriSpeech-960h + MUSAN + Libri-Light (small + medium 5.7kh) + LibriTTS-R 585h + Qwen3-Omni Thinker 与 Checkpoints` 建议预留 **`>= 1.1 TB`** 可用空间（下载解压完成后可删除 `${DATA_ROOT}/_archives` 释放约 `500 GB` 压缩包空间）。

#### 1.5 全部数据集与模型的官方直链下载地址明细（方便手动 `wget` / `aria2c` / 内网离线搬运）

```text
# (A) LibriSpeech-960h (OpenSLR SLR12 -> 解压至 ${DATA_ROOT}/librispeech/)
https://www.openslr.org/resources/12/train-clean-100.tar.gz
https://www.openslr.org/resources/12/train-clean-360.tar.gz
https://www.openslr.org/resources/12/train-other-500.tar.gz
https://www.openslr.org/resources/12/dev-clean.tar.gz
https://www.openslr.org/resources/12/dev-other.tar.gz
https://www.openslr.org/resources/12/test-clean.tar.gz
https://www.openslr.org/resources/12/test-other.tar.gz

# (B) MUSAN 噪声与音乐库 (OpenSLR SLR17 -> 解压至 ${DATA_ROOT}/)
https://www.openslr.org/resources/17/musan.tar.gz

# (C) Libri-Light 无标注纯音频库 (Meta Official -> 解压至 ${DATA_ROOT}/libri_light/)
https://dl.fbaipublicfiles.com/librilight/data/small.tar     # 577h  (~35 GB)
https://dl.fbaipublicfiles.com/librilight/data/medium.tar    # 5,193h (~321 GB, 主线 A 核心推荐)
# (超大规模可选) https://dl.fbaipublicfiles.com/librilight/data/large.tar  # 51,934h (~3.05 TB)

# (D) LibriTTS-R 全量 585h 24kHz 高音质 TTS 库 (OpenSLR SLR141 -> 解压至 ${DATA_ROOT}/libritts_r/)
https://www.openslr.org/resources/141/train_clean_100.tar.gz
https://www.openslr.org/resources/141/train_clean_360.tar.gz
https://www.openslr.org/resources/141/train_other_500.tar.gz
https://www.openslr.org/resources/141/dev_clean.tar.gz
https://www.openslr.org/resources/141/test_clean.tar.gz

# (E) HuggingFace 模型与评测集仓库地址（若国内节点直连慢，可设 export HF_ENDPOINT=https://hf-mirror.com）
https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct       # 80GB 显存卡主力底座（自动抽 Thinker-NoEncoder）
https://huggingface.co/Qwen/Qwen2.5-Omni-7B                   # 48GB 显存卡备选底座（自动抽 Thinker-NoEncoder）
https://huggingface.co/Qwen/Qwen2.5-Omni-3B                   # 24/48GB 显存卡快速底座（自动抽 Thinker-NoEncoder）
https://huggingface.co/charactr/vocos-mel-24khz               # TTS 冻结 24kHz Vocos 声码器
https://huggingface.co/openai/whisper-large-v3                # TTS 智能度 WER 评测模型
https://huggingface.co/datasets/hlt-lab/voicebench            # Spoken QA 评测集 (openbookqa/*.parquet)
```

#### 2. 一键并行下载 + 自动解压 + 生成 Libri-Light 零拷贝清单

```bash
export DATA_ROOT=/data/jepa_duplex_data

# 默认全开：LibriSpeech-960h + MUSAN + Libri-Light(small & medium) + LibriTTS-R-585h（8 路并发，支持断点续传）
DATA_ROOT="${DATA_ROOT}" JOBS=8 bash scripts/download_large_scale_datasets.sh
```

*(如果只想先跑某一条线，可通过环境变量按需开关，例如仅跑主线 A 且只下 `Libri-Light medium`：`ENABLE_LIBRILIGHT_SMALL=0 ENABLE_LIBRITTS_R_585=0 DATA_ROOT=${DATA_ROOT} JOBS=8 bash scripts/download_large_scale_datasets.sh`)*

下载完成后，`${DATA_ROOT}` 标准目录结构如下：

```text
/data/jepa_duplex_data/
├── librispeech/LibriSpeech/{train-clean-100,train-clean-360,train-other-500,dev-clean,dev-other,test-clean,test-other}
├── musan/{noise,music}
├── libri_light/{small,medium}
├── manifests/
│   ├── librilight_small_unlab.jsonl     # 577h 零拷贝 seek 无标注清单 (text="")
│   └── librilight_medium_unlab.jsonl    # 5,193h 零拷贝 seek 无标注清单 (text="")
├── libritts_r/LibriTTS_R/{train-clean-100,train-clean-360,train-other-500,dev-clean,test-clean}
├── vocos_24khz/{config.yaml,pytorch_model.bin}
└── voicebench/openbookqa/*.parquet
```

*(可选：若额外下载了 GigaSpeech 官方目录 `/data/gigaspeech`，执行以下一行即可生成零拷贝无标注清单与跨域测试清单)*：

```bash
# 生成 GigaSpeech-XL 10,000h 纯无标注清单 (text="")
python3 scripts/build_large_scale_manifests.py \
  --mode gigaspeech --input-root /data/gigaspeech --gigaspeech-subset XL --strip-text \
  --out-jsonl "${DATA_ROOT}/manifests/gigaspeech_xl_unlab.jsonl"

# 生成 GigaSpeech-TEST 跨域测试集清单
python3 scripts/build_large_scale_manifests.py \
  --mode gigaspeech --input-root /data/gigaspeech --gigaspeech-split TEST \
  --out-jsonl "${DATA_ROOT}/manifests/gigaspeech_test.jsonl"
```

---

## 二、大规模双线并行实验运行指令（一键脚本 & `torchrun` 明细）

为了避免手动拼长命令，`scripts/` 目录下已为你封装好 **三支按实验编号命名的 4×H200 一键启动脚本**（底层分别调用 `scripts/run_p0_3_qwen_jepa.py` 与 `scripts/run_p0_2_qwen_tts.py`，默认参数已按 **4 × H200 [50% 共享显存安全线] + `Qwen2.5-Omni-7B-Thinker-NoEncoder`** 配好）：

| 实验代号 | `scripts/` 一键启动脚本 | 底层 Python 入口 | 一行启动示例（支持 `GPUS=0,1,2,3` 选卡与 `STAGE=...` 单跑某步） |
| :--- | :--- | :--- | :--- |
| **主线 B · 快速打通版 ★★**<br>(`4×H200` `30B-A3B` 仅 `train-clean-100` 子集) | **`scripts/exp_h200_veomni_tts100h_pilot.sh`** | `scripts/train_veomni_tts.py`<br>+ `train_veomni_asr.py` | `SMOKE=1 GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_tts100h_pilot.sh` |
| **主线 B · VeOmni 全量版 ★★**<br>(`4×H200` `30B-A3B` 585h 抗漂移 TTS) | **`scripts/exp_h200_veomni_tts585h.sh`** | `scripts/train_veomni_tts.py`<br>+ `train_veomni_asr.py` | `GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_tts585h.sh` |
| **主线 A1 · VeOmni 加速版 ★★**<br>(`4×H200` `30B-A3B` 100h + 5kh 无标注 JEPA) | **`scripts/exp_h200_veomni_asr.sh`** | `scripts/train_veomni_asr.py` | `GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_asr.sh` |
| **主线 A2 · VeOmni 加速版 ★★**<br>(`4×H200` `30B-A3B` 960h + 5kh 无标注 JEPA) | **`scripts/exp_h200_veomni_a2_960h.sh`** | `scripts/train_veomni_asr.py` | `GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_a2_960h.sh` |
| **主线 A1（标准 DDP 版）**<br>(`100h` 标注 + `5,193h` 无标注) | **`scripts/exp_a1_100h_ll5k.sh`** | `scripts/run_p0_3_qwen_jepa.py` | `GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_a1_100h_ll5k.sh` |
| **主线 A2（标准 DDP 版）**<br>(`960h` 标注 + `5,193h` 无标注) | **`scripts/exp_a2_960h_ll5k.sh`** | `scripts/run_p0_3_qwen_jepa.py` | `GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_a2_960h_ll5k.sh` |
| **主线 B（标准 DDP 版）**<br>(`585h/960h T0` → `585h` 抗漂移 TTS) | **`scripts/exp_b_tts585h.sh`** | `scripts/run_p0_2_qwen_tts.py`<br>+ `eval_p0_2_diagnostics.py` | `GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_b_tts585h.sh` |

> **大型离线 `4 × H200` 服务器强烈推荐使用 VeOmni 加速版脚本**：FSDP2 将 `30B` 单卡常驻显存从 `61 GB` 降至 `~15.2 GB`（`7B` 降至 `~3.8 GB`），关闭 `grad_checkpointing` 重算，并用 Hopper `cuBLAS` / `VeOmni Triton` 融合 128 专家算子消灭每步 6,192 次 CPU-GPU 同步阻塞，整体提速 `2.5× ~ 4.5×`，且与标准 DDP 版 `resume_state.pt` / `best_inference.pt` / `best_tts.pt` 100% 互通。详见 [`docs/veomni_h200_guide.md`](./docs/veomni_h200_guide.md)。

---

> **以下为上述三支脚本展开后的底层 `torchrun` 明细命令**（默认按单机 8 卡展示；4 卡 H200 直接运行上表三支 `.sh` 脚本即可自动换算最佳 `batch_size` 与 `grad_accum`）：

通用环境变量设置：

```bash
export DATA_ROOT=/data/jepa_duplex_data
export MODEL_ROOT=/data/models
# 使用物理剥离 audio_tower/visual/talker 后的纯净 Qwen3-Omni Thinker 主干（若 48GB 卡则指向 Qwen2.5-Omni-7B-Thinker-NoEncoder）
export LLM_PATH="${MODEL_ROOT}/Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
```

---

### 主线 A：大规模 Align-First + 万小时无标注 JEPA（Encoder-Free ASR / 抗噪 ASR / Spoken QA）

全部采用原生高清 **`--audio-preset 16k_40ms`**（16 kHz / 80-bin 满频段 / `25 Hz` 帧率）与 **`--musan-split-mode disjoint`**（严格隔离未见评测噪声）。

#### 实验组 A1（核心主卖点表：`100h` 标注 + `5,193h` Libri-Light 无标注，1:52 高无标注比）

> **步数预算关键提示**：`100h` 仅约 2.85 万条语音，8 卡并行时务必用 `--batch-size 4 --grad-accum 1`（全局批大小 `32`，每轮保持 `891` 个优化步，速度比单卡快 8 倍），并用 **前 3 轮（约 `2,670` 步纯干净训练）作为共享 Stage-1 对齐起点**，确保新初始化的 `audio_proj` 先充分跨过音素对齐相变点（WER `< 50%`），再从第 4 轮接入 5,193h 无标注 JEPA 与加噪！

**第 1 步 — 训练共享 Stage-1 音文对齐起点（跑完 Ep3 自动保存完整状态 `resume_state.pt` 供各组无损分叉）**：

```bash
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29501 scripts/run_p0_3_qwen_jepa.py \
  --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 --train-splits train-clean-100 \
  --aux-mode none --epochs 16 --stop-after-epoch 3 --skip-final-test \
  --batch-size 4 --grad-accum 1 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --out-dir runs/a1_omni_100h_stage1
```

**第 2 步 — 从同一个 `resume_state.pt` 严格配对分叉三组核心对照**：

```bash
# [A1-Baseline] 纯 Mel-LLM 基线（无法利用 5,193h 无标注音频，跑满 Ep4..16）
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29501 scripts/run_p0_3_qwen_jepa.py \
  --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 --train-splits train-clean-100 \
  --aux-mode none --epochs 16 --noise-start-epoch 4 --p-noise 0.5 \
  --batch-size 4 --grad-accum 1 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --resume-ckpt runs/a1_omni_100h_stage1/resume_state.pt \
  --out-dir runs/a1_omni_100h_mel_llm_base

# [A1-Joint5k ★] Align-First + Joint Libri-Light 5,193h 无标注 JEPA (Δ=0..4 + 20% 遮挡) + 80% 进度完全退出
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29501 scripts/run_p0_3_qwen_jepa.py \
  --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 --train-splits train-clean-100 \
  --unlabeled-manifest "${DATA_ROOT}/manifests/librilight_medium_unlab.jsonl" \
  --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
  --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
  --jepa-start-epoch 4 --noise-start-epoch 4 --p-noise 0.5 \
  --lambda-aux 0.2 --lambda-unlab 1.0 --unlab-steps-per-opt 2 \
  --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
  --aux-warmup-steps 400 --aux-decay-start-frac 0.55 --aux-exit-frac 0.80 \
  --epochs 16 --batch-size 4 --grad-accum 1 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --resume-ckpt runs/a1_omni_100h_stage1/resume_state.pt \
  --out-dir runs/a1_omni_100h_joint_ll5k

# [A1-Bridge5k] Align-First -> 0.5 Ep Libri-Light 5,193h 纯无标注桥接预训练（冻结高层）-> 纯 Mel-LLM CE 微调
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29501 scripts/run_p0_3_qwen_jepa.py \
  --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 --train-splits train-clean-100 \
  --unlabeled-manifest "${DATA_ROOT}/manifests/librilight_medium_unlab.jsonl" \
  --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
  --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
  --unlab-pretrain-epochs 0.5 --unlab-pretrain-only-jepa \
  --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
  --epochs 13 --noise-start-epoch 1 --p-noise 0.5 \
  --batch-size 4 --grad-accum 1 --lr-proj 6e-4 --lr-lora 1.8e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --ckpt runs/a1_omni_100h_stage1/best_inference.pt \
  --out-dir runs/a1_omni_100h_bridge_ll5k
```

*(可选机制对照 `A1-Cold5k`：将上一条 `Bridge5k` 命令去掉 `--ckpt runs/a1_3b_100h_stage1/last_inference.pt` 并设 `--epochs 12 --noise-start-epoch 3`，即可在 5,000h 大规模下验证冷启动无标注 JEPA 的正交子空间锁死现象。)*

---

#### 实验组 A2（高资源冲 SOTA 绝对值：`960h` LibriSpeech 全量标注 + `5,193h` Libri-Light 无标注）

```bash
# 1. 共享 Stage-1 起点（960h 全量标注跑完 Ep1 保存 resume_state.pt）
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29501 scripts/run_p0_3_qwen_jepa.py \
  --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 \
  --train-splits train-clean-100,train-clean-360,train-other-500 \
  --aux-mode none --epochs 8 --stop-after-epoch 1 --skip-final-test \
  --batch-size 8 --grad-accum 2 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --out-dir runs/a2_3b_960h_stage1

# 2. [A2-Baseline] 960h 纯 Mel-LLM 强基线（冲个位数 Clean WER）
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29501 scripts/run_p0_3_qwen_jepa.py \
  --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 \
  --train-splits train-clean-100,train-clean-360,train-other-500 \
  --aux-mode none --epochs 8 --noise-start-epoch 2 --p-noise 0.5 \
  --batch-size 8 --grad-accum 2 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --resume-ckpt runs/a2_3b_960h_stage1/resume_state.pt \
  --out-dir runs/a2_3b_960h_mel_llm_base

# 3. [A2-JEPA ★] 960h + Libri-Light 5,193h 无标注 JEPA + 75% 进度完全退出
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29501 scripts/run_p0_3_qwen_jepa.py \
  --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 \
  --train-splits train-clean-100,train-clean-360,train-other-500 \
  --unlabeled-manifest "${DATA_ROOT}/manifests/librilight_medium_unlab.jsonl" \
  --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
  --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
  --jepa-start-epoch 2 --noise-start-epoch 2 --p-noise 0.5 \
  --lambda-aux 0.15 --lambda-unlab 0.75 --unlab-steps-per-opt 1 \
  --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
  --aux-warmup-steps 500 --aux-decay-start-frac 0.50 --aux-exit-frac 0.75 \
  --epochs 8 --batch-size 8 --grad-accum 2 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --resume-ckpt runs/a2_3b_960h_stage1/resume_state.pt \
  --out-dir runs/a2_3b_960h_jepa_ll5k
```

---

### 主线 B：听说统一热启动 + `LibriTTS-R 585h` 全量抗漂移 Codec-Free TTS

为彻底解决小数据（53h）过拟合、跨任务帧率失配及长句连续 Mel 自回归曝光偏差，主线 B 统一使用 **Vocos 24 kHz 100-bin Mel + `pf=4`（`42.67 ms / 23.44 Hz`）**：

#### Step T0 — 训练统一 `vocos24k_43ms` 960h ASR 共享主干（供后续全部 TTS 组 100% 零失配迁移 `audio_proj + LoRA`）

```bash
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29502 scripts/run_p0_3_qwen_jepa.py \
  --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
  --vocos-dir "${DATA_ROOT}/vocos_24khz" --audio-preset vocos24k_43ms \
  --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 \
  --train-splits train-clean-100,train-clean-360,train-other-500 \
  --aux-mode none --epochs 6 --noise-start-epoch 3 --p-noise 0.3 \
  --batch-size 8 --grad-accum 2 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 \
  --out-dir runs/b0_3b_unified_vocos960_asr
```

#### Step T1 / T2 / T3 — 在 `LibriTTS-R 585h` 全量上运行受控 TTS 对照

```bash
# [T1: Scaled MELLE 基线] 585h 全量 + 统一热启动（原始 BPE + 全量 Mel 反馈，无 JEPA）
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29502 scripts/run_p0_2_qwen_tts.py \
  --model-path "${LLM_PATH}" \
  --data-root "${DATA_ROOT}/libritts_r" \
  --train-splits train-clean-100,train-clean-360,train-other-500 \
  --vocos-dir "${DATA_ROOT}/vocos_24khz" \
  --whisper-dir "${MODEL_ROOT}/whisper-large-v3" \
  --head-type melle --patch-frames 4 --sys-proj-type mlp2 \
  --lora-rank 128 --lora-alpha 256 --grad-checkpointing \
  --prompt-order melle_icl --stop-tail-ticks 2 \
  --lambda-asr 0.25 --enable-ctc --ctc-upsample 2 --lambda-ctc 0.25 \
  --init-asr-lora-ckpt runs/b0_3b_unified_vocos960_asr/best_inference.pt \
  --epochs 12 --batch-size 8 --grad-accum 2 --lr-head 4e-4 --lr-lora 1.5e-4 \
  --eval-samples 50 --out-dir runs/b1_3b_tts585_melle_bpe

# [T2: 抗曝光偏差增强基线] T1 + G2P 音素前端 + Haar-Coarse 历史滤波 + Scheduled Sampling（无 JEPA）
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29502 scripts/run_p0_2_qwen_tts.py \
  --model-path "${LLM_PATH}" \
  --data-root "${DATA_ROOT}/libritts_r" \
  --train-splits train-clean-100,train-clean-360,train-other-500 \
  --vocos-dir "${DATA_ROOT}/vocos_24khz" \
  --whisper-dir "${MODEL_ROOT}/whisper-large-v3" \
  --head-type melle --patch-frames 4 --sys-proj-type mlp2 \
  --lora-rank 128 --lora-alpha 256 --grad-checkpointing \
  --prompt-order melle_icl --use-g2p --ar-input-mode haar_coarse \
  --stop-tail-ticks 2 --sched-samp-prob 0.25 --sched-samp-start-frac 0.15 \
  --lambda-asr 0.25 --enable-ctc --ctc-upsample 2 --lambda-ctc 0.25 \
  --init-asr-lora-ckpt runs/b0_3b_unified_vocos960_asr/best_inference.pt \
  --epochs 12 --batch-size 8 --grad-accum 2 --lr-head 4e-4 --lr-lora 1.5e-4 \
  --eval-samples 50 --out-dir runs/b2_3b_tts585_antidrift_nojepa

# [T3 ★: 核心方案] T2 + Training-Only Clean-Target Causal JEPA（推理期 0 额外参数 / 0 额外延迟）
PYTHONPATH=src torchrun --nproc_per_node=8 --master_port=29502 scripts/run_p0_2_qwen_tts.py \
  --model-path "${LLM_PATH}" \
  --data-root "${DATA_ROOT}/libritts_r" \
  --train-splits train-clean-100,train-clean-360,train-other-500 \
  --vocos-dir "${DATA_ROOT}/vocos_24khz" \
  --whisper-dir "${MODEL_ROOT}/whisper-large-v3" \
  --head-type melle --patch-frames 4 --sys-proj-type mlp2 \
  --lora-rank 128 --lora-alpha 256 --grad-checkpointing \
  --prompt-order melle_icl --use-g2p --ar-input-mode haar_coarse \
  --stop-tail-ticks 2 --sched-samp-prob 0.25 --sched-samp-start-frac 0.15 \
  --lambda-asr 0.25 --enable-ctc --ctc-upsample 2 --lambda-ctc 0.25 \
  --init-asr-lora-ckpt runs/b0_3b_unified_vocos960_asr/best_inference.pt \
  --enable-jepa --jepa-predictor-mode mid_linear --jepa-horizons 0,1,2,4,8 \
  --jepa-ema-decay 0.998 --lambda-jepa 0.20 --jepa-warmup-steps 400 --jepa-cosine-decay \
  --epochs 12 --batch-size 8 --grad-accum 2 --lr-head 4e-4 --lr-lora 1.5e-4 \
  --eval-samples 50 --out-dir runs/b3_3b_tts585_antidrift_jepa
```

#### Step T-Diag — 零训练成本 TTS 四维深度诊断（Exp A 文本依赖度 `R_text` / Exp B 自回归累积漂移 / Exp C 0–30s 分段 WER & Speaker SIM）

```bash
PYTHONPATH=src python3 scripts/eval_p0_2_diagnostics.py \
  --model-path "${LLM_PATH}" \
  --data-root "${DATA_ROOT}/libritts_r" \
  --vocos-dir "${DATA_ROOT}/vocos_24khz" \
  --whisper-dir "${MODEL_ROOT}/whisper-large-v3" \
  --head-type melle --patch-frames 4 --sys-proj-type mlp2 \
  --lora-rank 128 --lora-alpha 256 --prompt-order melle_icl \
  --use-g2p --ar-input-mode haar_coarse \
  --ckpt runs/b3_3b_tts585_antidrift_jepa/best_tts.pt \
  --out-json runs/b3_3b_tts585_antidrift_jepa/diagnostics.json
```

---

## 三、训练监控、断点与产出文件说明

每个实验输出目录 `runs/<exp_name>/` 自动生成统一结构：

- `config.json`：完整命令行超参数与 `world_size` 快照；
- `metrics.jsonl`：实时逐行 JSON 日志（直接 `tail -f runs/<exp_name>/metrics.jsonl` 即可监控）：
  - `type="train"`：每 50 步记录 `loss_text / loss_speech`、`loss_aux`、`loss_unlab`、`unlab_cos`、`unlab_std`（防坍缩指标，正常 `> 0.35`）、学习率与 `peak_vram_gb`；
  - `type="grad_diag"`：ASR 在线分层梯度比 $R$ 与梯度余弦相似度 $C$（`proj_ln`, `shallow_lora`, `upper_lora`）；
  - `type="dev_eval"`：每轮验证集 WER（TTS 含 `whisper_wer`、`hit_max_ticks_rate` 永不停止率、`rep_4gram_rate` 复读率及 `0_5s / 5_10s / 10_20s` 分段 WER）；
- `resume_state.pt`：ASR 每轮自动原子更新的无损完整训练状态（模型 + EMA + AdamW 动量 + LR 步数 + RNG），中断后传入 `--resume-ckpt runs/<exp_name>/resume_state.pt` 即可零误差续训；
- `best_inference.pt` / `best_tts.pt`：**100% 剥离辅助模块后的纯推理权重**；
- `eval_summary.json`：训练结束后自动在完整测试集（ASR：`test-clean` + `test-other` + `SNR=5dB` + `SNR=0dB` + `VoiceBench`；TTS：`test-clean` + 生成 `.wav` 试听样本 `samples/test_final/`）上产出的最终成绩表。

---

## 四、仓库核心目录结构

```text
.
├── README.md                            # 新服务器环境搭建、数据集准备与大规模双线实验完整手册（本文件）
├── requirements.txt                     # 完整 Python / PyTorch 依赖清单
├── docs/
│   ├── jepa_mel_llm_design.md           # 详细数学目标、前期 100h/460h/半监督实证总表与审计记录
│   ├── jepa_mel_llm_plan.html           # 论文级矢量架构图谱（含可导出 SVG）
│   └── p0_2_tts_design.md               # Codec-Free 流式 TTS 机制与四维诊断协议
├── src/jepa_duplex/
│   ├── config.py                        # 多规格声学前端预设 (24k_80ms / 16k_40ms / 16k_20ms / vocos24k_43ms)
│   ├── dist_utils.py                    # torchrun 多卡平坦梯度 All-Reduce、权重/EMA 广播与分片并行评测
│   ├── data_p0.py                       # LibriSpeech / 零拷贝 Seek JSONL / 文件级隔离 MUSAN / VoiceBench 数据流
│   ├── data_p0_tts.py                   # LibriTTS-R (53h~585h 多 split) + Vocos-24kHz 数据流
│   ├── qwen_p0_asr.py                   # Encoder-Free Speech-LLM + 有监督/无标注纯音频 Clean-Target JEPA
│   └── qwen_p0_tts.py                   # MELLE / Temporal-MeanFlow TTS + 统一热启动 + G2P + Scheduled Sampling + JEPA
├── scripts/
│   ├── exp_a1_100h_ll5k.sh              # ★ 主线 A1 (100h+5,193h) 4xH200 一键实验脚本 (自动串跑 s1 -> base -> jepa)
│   ├── exp_a2_960h_ll5k.sh              # ★ 主线 A2 (960h+5,193h) 4xH200 一键实验脚本 (自动串跑 s1 -> base -> jepa)
│   ├── exp_b_tts585h.sh                 # ★ 主线 B (960h T0 -> 585h TTS) 4xH200 一键实验脚本 (自动串跑 t0 -> t2 -> t3 -> diag)
│   ├── extract_omni_backbone.py         # 物理剥离 Qwen3-Omni / Qwen2.5-Omni 编码器与 Talker 导出纯 Thinker 主干
│   ├── download_models.py               # 一键预下载 Qwen-Omni 底座(含自动剥离)、Vocos-24kHz、Whisper-large-v3 与 VoiceBench
│   ├── download_large_scale_datasets.sh # 一键多进程断点续传下载全套数据集并生成 Libri-Light 切片清单
│   ├── build_large_scale_manifests.py   # Libri-Light (含官方 VAD JSON) 与 GigaSpeech 零拷贝 JSONL 生成器
│   ├── run_p0_3_qwen_jepa.py            # 主线 A 多卡分布式训练与全集自动化评测入口
│   ├── run_p0_2_qwen_tts.py             # 主线 B 多卡分布式训练与分段 Whisper WER 评测入口
│   └── eval_p0_2_diagnostics.py         # TTS Exp A/B/C/D 零训练成本诊断工具
└── tests/
    ├── test_large_scale_upgrades.py     # 放量前全链路自动化单测（P0-1/P0-2/前端/零拷贝/激活检查点/双进程 DDP）
    ├── check_upper_jepa.py              # 2x2 JEPA 梯度流向、因果性与零开销导出校验
    └── test_causal_mel_and_playback.py  # 因果 STFT/Mel 流式等价性测试
```
