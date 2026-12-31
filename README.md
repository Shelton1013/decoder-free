# Encoder-Free & Codec-Free Speech-LLM with Training-Only Causal Mid-JEPA

本仓库实现 **Unified Encoder-Free & Codec-Free Speech Language Models with Training-Only Clean-Target Causal Mid-JEPA**，以原版 **Mel-LLM (`arXiv:2606.10231`) / MELLE (`arXiv:2407.08551`)** 为严格对称基线：

- **理解侧（主线 A：Zero-Conv Encoder-Free ASR / 强噪 ASR / Spoken QA）**：无独立语音编码器、无卷积下采样（裸 Log-Mel Patch → 2 层帧级 MLP → Pretrained Qwen-Omni Thinker + LoRA → 冻结 `lm_head`）。
- **生成侧（主线 B：Zero-Shot Codec-Free Mel TTS）**：无离散音频 Tokenizer / Codec（同一 LLM 主干 → `TrueMELLEHead` 连续 Mel 变分采样 + 5 层 Conv1D Post-Net → 冻结 `Vocos-24kHz`）。
- **单模型双任务统一（主线 C：Single-Checkpoint ASR + Zero-Shot TTS）**：同一套无编码器 2 层 MLP + 全部 LoRA 融合进主干后的单一 Transformer 权重，同时原生执行 ASR 与零样本 TTS，无需任何推理期 Adapter 切换。
- **训练期核心机制（Clean-Target Causal Mid-JEPA）**：在网络中层（`L_mid`，如 24 层网络的第 16 层 / 48 层网络的第 32 层）挂接仅训练期存在的轻量线性预测头，从残缺（`haar_coarse` 或带噪+20%遮挡）在线隐状态预测 **100% 干净全频带独立 EMA Teacher** 的多步未来表征（TTS: $\Delta \in \{0,1,2,4,8\}$；ASR: $\Delta \in \{0,1,2,3,4\}$），并在训练后段余弦退火至 `0.0` 完全退出；**导出推理权重时 100% 物理剥离 `jepa_predictor.*`、`ema_*` 与 `ctc_head.*`，实现严格 `+0` 额外推理参数、`+0 ms` 额外推理延迟**。

---

## 零、近期全量更新总览（相对于大型服务器启动前 / 科大 585h TTS 前版本）

相较于大型服务器首次启动前的基线版本，代码库已完成以下 **7 大模块升级与实验闭环**（各独立功能脚本严格分离、互不耦合）：

### 1. 新增与升级清单速览

| 模块编号 | 更新内容 | 涉及核心文件 |
| :--- | :--- | :--- |
| **① `8 × H200` 单节点显存与稳定性调优** | • 新增单节点 `8 × H200` 原生 VeOmni 配置（`GPUS=0..7`，整除批大小 `micro_batch_size=12, grad_accum=1` → 全局批大小 `96`）；<br>• 修复 `30B-A3B` 在长 ICL 参考前缀 + 双趟并行 `25% Scheduled Sampling` 下的激活峰值 OOM（开启 `grad_checkpointing: true` + `reshard_after_forward: true`）；<br>• `train_veomni_tts.py` 新增 `--eval-every-steps` 步级验证、每 500 步原子落盘 `last_tts.pt` + `train_progress.json`，以及 `--auto-resume` / `--init-tts-ckpt` 跨任务自动断点续训。 | `configs/veomni/h200_8gpu_qwen3_omni_30b_tts.yaml`<br>`scripts/train_veomni_tts.py` |
| **② `Libriheavy 50,000h` (`5whour`) 零拷贝 TTS 数据流与 8 卡训练管线** | • `data_p0_tts.py` 新增 `read_tts_audio_segment`（基于 `SoundFile.seek` 的 $O(1)$ 零拷贝局部 FLAC 寻址 + `16kHz → 24kHz` 有理数多相重采样，**0 字节音频重复拷贝**）；<br>• 新增 `IndexedJSONLTTSDataset` + `<manifest>.idx.npz` 二进制字节偏移与 CSR 同说话人索引（**`1,350 万`条 `50,000h` 语音仅占 `< 300 MB` 主机内存**，彻底消除多进程 Python 引用计数 CoW 爆内存）；<br>• 支持 `--max-hours-per-epoch` 无放回虚拟 Epoch 分片（默认 `2,500h / 虚拟轮 × 20 轮 = 100% 遍历 50,000h`，每 `2,500h` 规律验证与存档）；<br>• 新增独立数据准备脚本 `prepare_libriheavy_50kh.py`、按需下载脚本 `download_libriheavy_50kh.sh` 与 `8×H200` 一键训练脚本 `exp_h200_8gpu_veomni_tts_libriheavy50kh.sh`。 | `src/jepa_duplex/data_p0_tts.py`<br>`scripts/prepare_libriheavy_50kh.py`<br>`scripts/download_libriheavy_50kh.sh`<br>`scripts/exp_h200_8gpu_veomni_tts_libriheavy50kh.sh` |
| **③ 独立个人零样本 TTS 合成试听脚本** | • 传入 `--ckpt` (`best_tts.pt`)、`--ref-audio`、`--ref-text` 与 `--text`（或批量 `--text-file`），直接输出 `24 kHz` 克隆目标音频 `--out-wav`；<br>• 自动从同目录 `config.json` 推断全部模型超参与 `MVN` 统计量路径，同时支持单卡直跑与 `torchrun` 多卡 FSDP2 推理。 | `scripts/infer_custom_tts.py` |
| **④ 独立真实音频 `Whisper-large-v3` 基准误差评测脚本** | • 直接读取 `Libriheavy`（支持原始 `libriheavy_cuts_*.jsonl.gz` 或转换后 JSONL）或 `LibriTTS-R` 的**真实人声片段**，评测 `Whisper-large-v3` 的识别 WER 下界（含 `[4s, 10s]` 主口径与全长分段）；<br>• 可选 `--include-vocos-resyn` 同时测出 `24kHz Vocos` 声码器重合成 WER 上限，支持 `8` 卡并行分片秒级完成。 | `scripts/eval_gt_whisper_wer.py` |
| **⑤ 离线全集 `test-clean (4–10s, N=1,792)` 标准三指标评测套件** | • 严格对齐 VALL-E / MELLE / Mel-LLM Table VII 的 `LibriTTS-R test-clean [4s, 10s]` (`N = 1,792`) 主指标口径；<br>• 无需重训、100% 离线支持一次性并行测出 **`wer_4_10s` ↓ + `UTMOS` (`utmos22_strong`, 免 `fairseq`) ↑ + `SIM-o / SIM-r` (`wavlm-base-plus-sv`) ↑**。 | `scripts/eval_full_test_clean_1792.py`<br>`scripts/exp_h200_eval_full1792_utmos.sh` |
| **⑥ 主线 A 两阶段解耦无标注 Mid-JEPA ASR 升级** | • 定位联合训练中 $L_{\text{CE}}$ 与 $L_{\text{JEPA}}$ 在中层 LoRA 上的梯度干扰，升级为**两阶段完全解耦范式**：`Stage-0` 冻结高层、仅用带噪+20%遮挡纯音频 Clean-Target Mid-JEPA 预热底层 → `Stage-1` 100% 卸载 JEPA 纯跑 $L_{\text{CE}}$；<br>• 在零外部数据的 `960h` 同源无标签冷启动实验中将 `test-other` 压破 `20%`（**`19.77%`**），`0 dB` 强噪降至 **`21.43%`**。 | `src/jepa_duplex/qwen_p0_asr.py`<br>`scripts/train_veomni_asr.py` |
| **⑦ 主线 C 单模型双任务统一架构（Mode-2 融合）** | • 支持 `--merge-asr-lora-init`（将 Stage-A ASR LoRA 永久无损融合进冻结底座 $W_{\text{base}}' = W_0 + \frac{\alpha_A}{r_A}B_A A_A$，再分配全新共享 `LoRA_2`）+ `--asr-loss-verbatim`（原词级 ASR 联合监督，消除音素输出串扰）；<br>• 推理前调用 `merge_for_single_weight_inference()` 融合为单一纯 Transformer 权重，并新增双任务联合评测脚本 `eval_unified_dual_task.py`。 | `src/jepa_duplex/qwen_p0_tts.py`<br>`scripts/run_p0_2_qwen_tts.py`<br>`scripts/eval_unified_dual_task.py` |

### 2. 已完成实验核心结果汇总（大型服务器 `30B-A3B` & 科大服务器 `3B`）

#### (A) 主线 B：Zero-Shot Codec-Free TTS（主指标：`LibriTTS-R test-clean [4s, 10s]` `Whisper-large-v3` WER ↓）

| 实验体系 / 模型 | LLM 主干 | TTS 训练数据量 | 推理额外参数/延迟 | **`wer_4_10s` ↓ (主指标)** | 未停率 `hit_max` ↓ | 核心机制对比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| *Mel-LLM 论文参考 (`arXiv:2606.10231`)* | Qwen2.5-Omni-7B | **`50,000 h`** (Libriheavy) | — | *11.03% (MVN: 14.75%)* | — | 单趟 100% Teacher-Forcing + 0.5 PreNet Dropout |
| **`[T1]` 同底座朴素 MELLE 基线** | Qwen2.5-Omni-3B | `585 h` (仅 1.17% 数据) | `+0 / +0 ms` | `38.58%` *(1792 全集)* | `54.4%` | 100% Teacher-Forcing，小数据下温室效应导致无法停机 |
| **`[T2]` 抗漂移强基线（无 JEPA）** | Qwen2.5-Omni-3B | `585 h` | `+0 / +0 ms` | `11.11%` *(1792 全集)* | `4.0%` | + 双趟并行 **25% Scheduled Sampling** + `haar_coarse` + G2P |
| **`[T3-D0]` 单步去噪 JEPA 对照 ($\Delta=0$)** | Qwen2.5-Omni-3B | `585 h` | `+0 / +0 ms` | `12.69%` *(1792 全集)* | `6.8%` | 仅重构当前帧无前瞻规划，反与主生成头竞争容量 |
| **`[T3 ★]` 本文方案（多步前瞻 Mid-JEPA）** | Qwen2.5-Omni-3B | `585 h` | **`+0 / +0 ms`** | **`9.32%`** *(1792 全集)* / **`6.77%`** *(250句)* | **`3.2%`** | **+ Clean-Target Causal Mid-JEPA ($\Delta \in \{0,1,2,4,8\}$) + 80% 退出** |
| **`[T2-100h]` 极低资源抗漂移基线（无 JEPA）** | Qwen3-Omni-30B-A3B | `100 h` | `+0 / +0 ms` | `34.24%` | `46.0%` | 100h 极低资源下无 JEPA 仍易出现韵律失稳与不停止 |
| **`[T3-100h ★]` 极低资源多步前瞻 Mid-JEPA** | Qwen3-Omni-30B-A3B | `100 h` | **`+0 / +0 ms`** | **`13.52%`** *(直降 20.72%!)* | **`16.0%`** | 多步隐空间规划大幅压低 100h 极低资源长句失控率 |
| **`[T2-585h]` 大底座抗漂移基线（无 JEPA）** | Qwen3-Omni-30B-A3B | `585 h` | `+0 / +0 ms` | `10.12%` | `22.4%` | 无 JEPA 对照 |
| **`[T3-585h ★]` 大底座多步前瞻 Mid-JEPA** | Qwen3-Omni-30B-A3B | `585 h` | **`+0 / +0 ms`** | **`5.52%`** *(相对降错 45.5%!)* | **`15.2%`** | **仅用 1.17% 数据量（585h vs 50,000h）显著超越 Mel-LLM (11.03%)** |

#### (B) 主线 A：Zero-Conv Encoder-Free ASR（两阶段解耦 Clean-Target Mid-JEPA，`Qwen2.5-Omni-3B-Thinker-NoEncoder`）

| 实验组 | 有标注 ASR 数据 | Stage-0 纯音频无标签 JEPA 预热 | `test-clean` WER ↓ | `test-other` WER ↓ | `MUSAN 5dB` WER ↓ | `MUSAN 0dB` WER ↓ | `VoiceBench` Acc ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`[A1-Base]` 纯 MLP 基线** | LibriSpeech `100h` | 无 | `17.27%` | `35.12%` | `28.53%` | `39.18%` | `27.69%` |
| **`[A1-Decoupled ★]` 两阶段解耦 Mid-JEPA** | LibriSpeech `100h` | `860h` 纯音频（无文本标签） | **`15.28%`** *(-1.99%)* | **`32.31%`** *(-2.81%)* | **`25.43%`** *(-3.10%)* | **`36.32%`** *(-2.86%)* | **`28.13%`** |
| **`[A2-1]` 960h 纯 MLP 强基线** | LibriSpeech `960h` | 无 | `7.72%` | `20.13%` | `13.90%` | `21.76%` | `27.47%` |
| **`[A2-2v2 ★]` 零外部数据同源冷启动解耦 Mid-JEPA** | LibriSpeech `960h` | 同源 `960h` 纯音频 (`0` 外部数据) | **`7.65%`** | **`19.77%`** *(破 20%!)* | `13.98%` | **`21.43%`** *(-0.33%)* | `27.25%` |

---

## 一、新增独立功能与 `Libriheavy 50,000h` 详细使用手册

### 1. `Libriheavy 50,000h` (`5whour`) 零拷贝 TTS 数据流与单节点 `8 × H200` 训练

> **重要说明：为什么从 HuggingFace / ModelScope 下载 `pkufool/libriheavy` 后里面只有几个 `.jsonl.gz` 文件、没有音频？**
> - 这是 **Libriheavy 官方设计的正常结构**！官方 `pkufool/libriheavy` 仓库本身**只发布约 `2.6 GB` 的文本与时间戳对齐清单**（`libriheavy_cuts_{small,medium,large,dev,test_clean,test_other}.jsonl.gz`），**不包含音频本体**。
> - 它的全部 `50,000+` 小时音频本体直接复用 **Meta 官方的 `Libri-Light` 原始无标注有声书 `.flac` 数据集**（`small.tar` = 577h，`medium.tar` = 5,193h，`large.tar` = 51,934h；就连 `dev` / `test_clean` / `test_other` 里的 `recording.sources[0].source` 路径如 `download/librilight/large/10022/.../*.flac` 也是指向 `Libri-Light` 解压目录中被官方留出未进训练集的录音！）。
> - 每条 `.jsonl.gz` 记录了音频相对路径 `download/librilight/{small|medium|large}/.../*.flac`、起始秒数 `start`、时长 `duration` 以及带大小写与标点的原书真实文本 `supervisions[0].custom.texts[0]`（注：`texts[1]` 是官方对齐用的粗识别伪标签，脚本已严格只取 `texts[0]` 真实原书文本并自动剔除 `[193]` 等页码脚注号）。

针对 `Libriheavy` 全量 `50,000 小时`（约 `1,350 万`条语音、底层引用 `~3.05 TB` Meta `Libri-Light` 长章节 16 kHz `.flac` 音频），本管线专门解决了两大工程瓶颈：
1. **零磁盘冗余拷贝**：直接解析官方 `pkufool/libriheavy` 的 Lhotse Cuts 标注（`libriheavy_cuts_large.jsonl.gz`），记录 `(wav_path, start_sec, dur_sec)`，训练时通过 `sf.SoundFile.seek` $O(1)$ 毫秒级读取目标片段并实时多相重采样至 `24 kHz`，**不产生任何切片音频副本**；
2. **`< 300 MB` 零 CoW 内存索引**：`prepare_libriheavy_50kh.py` 在单趟流式扫描中同步生成 `<out>.idx.npz`（纯连续 NumPy 数组存储 `line_offsets`、`dur_secs` 与 CSR 压缩稀疏行同说话人索引），`8 卡 × 6 Workers = 48 进程` 并发下总内存占用不到 `300 MB`，并默认按 `MAX_HOURS_PER_EPOCH=2500` × `20` 个无放回虚拟 Epoch 100% 遍历完 `50,000h`。

#### Step 1A：（在大型服务器上）下载或关联 Libriheavy 数据并生成零拷贝索引

```bash
export DATA_ROOT=/data/jepa_duplex_data

# 方式零（★ 华为云 OBS / 本地小磁盘专用：边下载 -> 边在线解包 -> 边传 OBS -> 边删本地缓存！）：
# 无需在本地或 OBS 落盘 3.05 TB 的 large.tar（解决 OBS 不能桶内解压、不能删除及无双倍空间痛点）；
# 本地峰值磁盘占用严格 <= 10 GB（2 x 5 GB 双缓冲），且支持 512 字节级 HTTP Range 断点续传！
# （若 OBS 剩余空间不足 3 TB，可加 MAX_GB=1500 ONLY_FLAC=1 仅传指定容量的纯 .flac 音频，索引器会自动适配）
OBS_URI="obs://你的桶名/jepa_duplex_data/libri_light/" \
  BATCH_GB=5.0 DL_THREADS=8 UPLOAD_JOBS=16 \
  bash scripts/stream_librilight_to_obs.sh

# 方式一（本地大容量磁盘 >= 3.5 TB）：全自动断点续传下载官方标注 (~2.6 GB) + Meta Libri-Light large.tar 并生成索引
# （国内节点若连 HuggingFace 较慢，可加 HF_ENDPOINT=https://hf-mirror.com）
DATA_ROOT="${DATA_ROOT}" JOBS=8 bash scripts/download_libriheavy_50kh.sh

# 方式二：若大型服务器上已有解压好的 Libri-Light 音频目录与 libriheavy_cuts_large.jsonl.gz，直接单趟构建零拷贝清单与 .idx.npz（无需联网，约 3~5 分钟完成）：
PYTHONPATH=src python3 scripts/prepare_libriheavy_50kh.py \
  --mode lhotse_cuts \
  --cuts-jsonl /path/to/libriheavy_cuts_large.jsonl.gz \
  --librilight-root /path/to/libri_light \
  --out-jsonl "${DATA_ROOT}/manifests/libriheavy_50kh_tts.jsonl" \
  --out-t0-jsonl "${DATA_ROOT}/manifests/libriheavy_t0_warmup_1000h.jsonl" \
  --t0-hours 1000
```

#### Step 1B：单节点 `8 × H200` 启动 `Libriheavy 50,000h` 训练（支持自动断点续训）

```bash
# 一键串跑 T0 (1,000h 24kHz 热启动) -> T2 (50,000h 无 JEPA 基线) -> T3★ (50,000h Mid-JEPA) -> N=1,792 全集评测
GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models \
  bash scripts/exp_h200_8gpu_veomni_tts_libriheavy50kh.sh

# 若直接复用此前 585h 已经训好的 T0 权重（立省 T0 时间），直接单跑 50,000h T3★：
# （脚本默认开启 --auto-resume，若集群队列到达限时被杀，重新提交同一命令即可从最近 500 步的 last_tts.pt 自动续训！）
STAGE=t3 T0_CKPT=/path/to/t0_vocos585h_asr/best_inference.pt \
  GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models \
  bash scripts/exp_h200_8gpu_veomni_tts_libriheavy50kh.sh
```

---

### 2. 独立工具一：个人自定义零样本 TTS 语音合成与主观试听 (`scripts/infer_custom_tts.py`)

不依赖评测集，直接传入任意训好的 `best_tts.pt`、一段参考说话人音频（`3~6 秒`最佳，支持任意采样率 `.wav / .flac`）、参考音频对应的文本，以及你想让它合成的目标英文句子，脚本会自动读取 `best_tts.pt` 同目录下的 `config.json` 与 `MVN` 统计量并输出 `24 kHz` 合成音频：

```bash
# 1. 单句自定义克隆试听（单张 H200 / 80G 卡可直接跑 30B-A3B；3B/7B 任意显卡可跑）
PYTHONPATH=src python3 scripts/infer_custom_tts.py \
  --ckpt runs/b_veomni_omni30b_tts585h/t3_585h_antidrift_midjepa/best_tts.pt \
  --ref-audio /path/to/my_reference_prompt.wav \
  --ref-text "She opened the window and looked out across the quiet garden." \
  --text "Continuous latent prediction completely removes discrete neural audio codec artifacts." \
  --out-wav ./my_listen_tests/clone_t3_demo.wav

# 2. 批量试听多句（一次加载 30B 模型，批量合成 txt 文件中的每一行到指定目录）
PYTHONPATH=src python3 scripts/infer_custom_tts.py \
  --ckpt runs/b_veomni_omni30b_tts585h/t3_585h_antidrift_midjepa/best_tts.pt \
  --ref-audio /path/to/my_reference_prompt.wav \
  --ref-text "She opened the window and looked out across the quiet garden." \
  --text-file ./my_test_sentences.txt \
  --out-dir ./my_listen_tests/batch_t3

# （可选参数）：
#   --model-path / --vocos-dir / --mvn-path : 若将 best_tts.pt 搬移到了新目录，可显式指定底座与声码器路径
#   --whisper-dir /data/models/whisper-large-v3 : 合成后顺带在终端打印 Whisper 识别结果核对
#   --temp 0.8 (默认变分采样) / --temp 0.0 (均值确定性解码)
```

---

### 3. 独立工具二：直接测试 Libriheavy / LibriTTS-R 真实音频的 `Whisper-large-v3` 基准误差下界 (`scripts/eval_gt_whisper_wer.py`)

由于 TTS 智能度指标通过 `Whisper-large-v3` 转写合成音频计算，而 `Whisper-large-v3` 在**真实人类录音**上本身存在固有识别误差（且 `Libriheavy` 由有声书自动强制对齐构建，含少量古英语拼写或切分边界噪声），使用此独立脚本可直接测出真实音频在 `Whisper-large-v3`（以及可选 `24kHz Vocos` 声码器拷贝重合成）下的 `[4s, 10s]` 与全长分段 WER 下界：

```bash
# 1. 直接评测 Libriheavy 官方 test_clean 原始 Lhotse .jsonl.gz 真实人声（8 卡并行分片，< 1 分钟完成）：
PYTHONPATH=src torchrun --nproc_per_node=8 scripts/eval_gt_whisper_wer.py \
  --cuts-jsonl /data/jepa_duplex_data/libriheavy_cuts/libriheavy_cuts_test_clean.jsonl.gz \
  --librilight-root /data/jepa_duplex_data/libri_light \
  --whisper-dir /data/models/whisper-large-v3 \
  --out-json runs/gt_whisper_floor_libriheavy_test_clean.json

# 2. 从准备好的 50,000h 清单中均匀随机抽样 2,000 条真实人声，并同时测试 Vocos 24kHz 拷贝重合成误差上限：
PYTHONPATH=src torchrun --nproc_per_node=8 scripts/eval_gt_whisper_wer.py \
  --manifest /data/jepa_duplex_data/manifests/libriheavy_50kh_tts.jsonl \
  --max-samples 2000 \
  --whisper-dir /data/models/whisper-large-v3 \
  --include-vocos-resyn --vocos-dir /data/jepa_duplex_data/vocos_24khz \
  --out-json runs/gt_whisper_floor_libriheavy_50kh_sample2000.json

# 3. 对比评测 LibriTTS-R test-clean 真实人声的 Whisper-large-v3 误差下界：
PYTHONPATH=src torchrun --nproc_per_node=8 scripts/eval_gt_whisper_wer.py \
  --libritts-root /data/jepa_duplex_data/libritts_r --split test-clean \
  --whisper-dir /data/models/whisper-large-v3 \
  --out-json runs/gt_whisper_floor_libritts_r_test_clean.json
```

输出 JSON 中除 `wer_4_10s`、`wer_all` 与 `<4s / 4-10s / 10-20s / >=20s` 分桶明细外，还会自动列出 `top_error_examples`（误差最大的 15 条 `ref` vs `whisper_hyp` 对照），直观区分是书籍古词对齐差异还是 Whisper 转写差异。

---

### 4. 独立工具三：离线全集 `test-clean (4–10s, N=1,792)` `WER + UTMOS + SIM-o/SIM-r` 一键评测 (`scripts/exp_h200_eval_full1792_utmos.sh`)

无需重新训练，直接加载已有的 `T2 / T3` `best_tts.pt`，在 Mel-LLM Table VII / MELLE / VALL-E 标准 `LibriTTS-R test-clean [4s, 10s]`（共 `1,792` 句）上测出完整三项论文主表指标（纯 PyTorch + Torchaudio 离线加载 `utmos22_strong`，**完全不需要安装 `fairseq`**）：

```bash
# 若服务器无外网，预先把以下两个轻量文件拷入 ${MODEL_ROOT}/ 即可自动离线识别：
#   1) https://github.com/tarepan/SpeechMOS/archive/refs/tags/v1.2.0.zip  -> 解压为 ${MODEL_ROOT}/SpeechMOS-1.2.0
#   2) https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt -> ${MODEL_ROOT}/
#   3) (可选，测 SIM-o / SIM-r) HuggingFace `microsoft/wavlm-base-plus-sv` -> ${MODEL_ROOT}/wavlm-base-plus-sv

GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models \
  bash scripts/exp_h200_eval_full1792_utmos.sh
```

---

### 5. 主线 C：单一权重双任务（ASR + Zero-Shot TTS）联合训练与同权重评测

通过 Mode-2 架构（`--merge-asr-lora-init --asr-loss-verbatim`）将 Stage-A 24 kHz 解耦 Mid-JEPA ASR 的 LoRA 无损融入冻结主干，再在 Stage-B 联合训练零样本 TTS（含 Clean-Target Causal Mid-JEPA）与原词级 16k+24k ASR 回放，最终调用 `merge_for_single_weight_inference()` 导出**唯一一套纯 Transformer 权重**同时评测 ASR 与 TTS：

```bash
# 一键运行 Stage-A (24kHz 解耦 Mid-JEPA ASR) -> Stage-B (Mode-2 底座融合双任务 TTS+ASR) -> Stage-C (单权重双任务联合评测)
bash scripts/run_c_unified_dualtask_mode2_gpus59.sh
```

---

## 二、新服务器从零部署完整指南（Step-by-Step）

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

为严格对标原版 Mel-LLM（借用多模态预训练 LLM 内部的音文对齐先验，同时 **100% 物理删除语音编码器**），`download_models.py` 在下载 `Qwen/Qwen3-Omni-30B-A3B-Instruct`（或 `Qwen/Qwen2.5-Omni-3B / 7B`）后会自动调用 `scripts/extract_omni_backbone.py`，在磁盘上 **100% 剥离 `audio_tower`、`visual`、`talker` 与 `code2wav`**，仅导出纯净的 `Thinker-NoEncoder` 语言主干；同时模型代码对 `>=3B / MoE` 主干自动启用 **零底座复制的浅层/PEFT EMA（`+0.00 GB` 冻结底座冗余显存）**。

```bash
export DATA_ROOT=/data/jepa_duplex_data
export MODEL_ROOT=/data/models

python3 scripts/download_models.py \
  --model-root "${MODEL_ROOT}" \
  --data-root "${DATA_ROOT}" \
  --llms Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --delete-raw-omni-after-extract
```

---

### Step 3：所需数据集清单与一键下载指令

| 数据集 | 所属实验线 | 用途 | 语音规模 | 预计占用磁盘 | 获取方式 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **LibriSpeech-960h** | **主线 A + B + C** | 标注 ASR 训练（`100h` / `960h`）、验证/测试及 `T0` 热启动 | `960 h` + Dev/Test | `~65 GB` | `download_large_scale_datasets.sh` 自动拉取 (SLR12) |
| **MUSAN** | **主线 A + C** | 在线抗噪训练 + `5dB / 0dB` 强噪测试（文件级 85%/15% 严格无重叠隔离） | `~109 h` | `~11 GB` | `download_large_scale_datasets.sh` 自动拉取 (SLR17) |
| **Libri-Light (`small` / `medium` / `large`)** | **主线 A + B (`50kh`)** | 主线 A 无标注纯音频 JEPA（`text=""`）；`large` 配合 `libriheavy_cuts` 构成主线 B **`50,000h` 零拷贝 TTS 训练集** | `small`: `577 h`<br>`medium`: `5,193 h`<br>`large`: `51,934 h` | `~35 GB`<br>`~321 GB`<br>`~3.05 TB` | `small/medium` 由 `download_large_scale_datasets.sh` 拉取；`large` + Libriheavy 标注由 `download_libriheavy_50kh.sh` 按需拉取 |
| **LibriTTS-R (Full 585h)** | **主线 B + C ★** | `24 kHz` Codec-Free Zero-Shot TTS `585h` 训练及标准 `dev-clean / test-clean (N=1,792)` 评测 | `585 h` + Dev/Test | `~95 GB` | `download_large_scale_datasets.sh` 自动拉取 (SLR141) |
| **VoiceBench (`openbookqa`)** | **主线 A** | 端到端语音问答（Spoken QA）零样本评测（455 题） | `455` 条 | `~1 GB` | 已由 Step 2 `download_models.py` 自动下载 |

```bash
export DATA_ROOT=/data/jepa_duplex_data

# 下载常规全套（LibriSpeech-960h + MUSAN + Libri-Light small/medium + LibriTTS-R-585h）
DATA_ROOT="${DATA_ROOT}" JOBS=8 bash scripts/download_large_scale_datasets.sh

# （大型服务器跑 5 万小时 TTS 时按需执行）下载 Libriheavy 标注 + Libri-Light large 并生成零拷贝 .idx.npz 索引
# DATA_ROOT="${DATA_ROOT}" JOBS=8 bash scripts/download_libriheavy_50kh.sh
```

---

## 三、全套一键启动脚本速查表（`8 × H200` / `4 × H200` VeOmni 加速版 & 标准 DDP 版）

| 实验线与任务 | 一键启动脚本 / 独立工具 | 底层 Python 入口 | 典型启动命令 |
| :--- | :--- | :--- | :--- |
| **主线 B · `Libriheavy 50,000h` 8卡版 ★★★** | **`scripts/exp_h200_8gpu_veomni_tts_libriheavy50kh.sh`** | `prepare_libriheavy_50kh.py`<br>+ `train_veomni_tts.py` | `GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_8gpu_veomni_tts_libriheavy50kh.sh` |
| **主线 B · `LibriTTS-R 585h` 8卡/4卡版 ★★** | **`scripts/exp_h200_veomni_tts585h.sh`** | `train_veomni_tts.py`<br>+ `train_veomni_asr.py` | `GPUS=0,1,2,3,4,5,6,7 VEOMNI_CFG=configs/veomni/h200_8gpu_qwen3_omni_30b_tts.yaml BATCH_SIZE=12 GRAD_ACCUM=1 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_tts585h.sh` |
| **主线 B · `100h` 快速验证版** | **`scripts/exp_h200_veomni_tts100h_pilot.sh`** | `train_veomni_tts.py` | `GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_tts100h_pilot.sh` |
| **主线 B · 全集 `N=1,792` `WER+UTMOS+SIM` 评测** | **`scripts/exp_h200_eval_full1792_utmos.sh`** | `eval_full_test_clean_1792.py` | `GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_eval_full1792_utmos.sh` |
| **独立试听 · 个人自定义零样本语音克隆** | **`scripts/infer_custom_tts.py`** | `infer_custom_tts.py` | `PYTHONPATH=src python3 scripts/infer_custom_tts.py --ckpt .../best_tts.pt --ref-audio ref.wav --ref-text "..." --text "..." --out-wav out.wav` |
| **独立基准 · 真实音频 `Whisper-large-v3` WER 下界** | **`scripts/eval_gt_whisper_wer.py`** | `eval_gt_whisper_wer.py` | `PYTHONPATH=src torchrun --nproc_per_node=8 scripts/eval_gt_whisper_wer.py --cuts-jsonl .../libriheavy_cuts_test_clean.jsonl.gz --librilight-root .../libri_light --whisper-dir .../whisper-large-v3` |
| **主线 A · `100h / 960h` VeOmni 加速 ASR** | **`scripts/exp_h200_veomni_asr.sh`**<br>**`scripts/exp_h200_veomni_a2_960h.sh`** | `train_veomni_asr.py` | `GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_a2_960h.sh` |
| **主线 C · 单权重双任务（Mode-2 融合）** | **`scripts/run_c_unified_dualtask_mode2_gpus59.sh`** | `run_p0_2_qwen_tts.py`<br>+ `eval_unified_dual_task.py` | `bash scripts/run_c_unified_dualtask_mode2_gpus59.sh` |

---

## 四、训练监控、断点续训与产出文件说明

每个实验输出目录 `runs/<exp_name>/` 自动生成统一结构：

- `config.json`：完整命令行超参数与 `world_size` 快照（供 `infer_custom_tts.py` 与 `eval_full_test_clean_1792.py` 自动读取）；
- `metrics.jsonl`：实时逐行 JSON 日志（`tail -f runs/<exp_name>/metrics.jsonl`）：
  - `type="train"`：每 50 步记录 `loss_speech / loss_text`、`loss_stop`、`loss_jepa`、`jepa_cos`、`jepa_std`（防坍缩指标，正常 `> 0.35`）、有效 `sched_samp` 比例、学习率与 `peak_vram_gb`；
  - `type="dev_eval_step"` / `type="dev_eval"`：步级与轮级验证集指标（含 `wer_4_10s` 主指标、全长 `whisper_wer`、`hit_max_ticks_rate` 未停率与 `rep_4gram_rate` 复读率）；
- `last_tts.pt` + `train_progress.json`：每 500 步及每轮结束原子更新的最近断点；开启 `--auto-resume` 时自动读取续训；
- `best_inference.pt` / `best_tts.pt`：**100% 物理剥离 `jepa_predictor`、`ema_*` 与 `ctc_head` 后的纯推理权重（`+0` 推理参数、`+0 ms` 延迟）**；
- `eval_summary.json`：训练结束后自动在测试集上产出的最终成绩表及 `samples/test_final/*.wav` 样本。

---

## 五、仓库核心目录结构

```text
.
├── README.md                                            # 部署、50,000h 管线、独立试听/评测工具与全线实验完整手册（本文件）
├── requirements.txt                                     # Python / PyTorch 依赖清单
├── configs/veomni/
│   ├── h200_8gpu_qwen3_omni_30b_tts.yaml                # ★ 单节点 8×H200 Qwen3-Omni-30B-A3B TTS 稳定高吞吐配置 (585h & 50,000h)
│   ├── h200_4gpu_qwen3_omni_30b_tts.yaml                # 4×H200 Qwen3-Omni-30B-A3B TTS 配置
│   ├── h200_4gpu_qwen3_omni_30b_asr.yaml                # H200 Qwen3-Omni-30B-A3B ASR 配置
│   └── h200_4gpu_qwen25_omni_7b_tts.yaml                # Qwen2.5-Omni-7B TTS 配置
├── docs/
│   ├── jepa_mel_llm_design.md                           # 数学目标、前期配对实验总表与审计记录
│   ├── jepa_mel_llm_plan.html                           # 交互式矢量架构图谱
│   ├── p0_2_tts_design.md                               # Codec-Free 流式 TTS 机制与四维诊断协议
│   └── veomni_h200_guide.md                             # VeOmni / FSDP2 + Hopper Fused-MoE 加速说明
├── src/jepa_duplex/
│   ├── config.py                                        # 多规格声学前端预设 (16k_40ms / vocos24k_43ms 等)
│   ├── dist_utils.py                                    # torchrun 多卡通信、权重广播与分片并行评测工具
│   ├── veomni_accel.py                                  # VeOmni FSDP2 ZeRO-3、Hopper Grouped-GEMM MoE 与动态 Token 分桶采样器
│   ├── data_p0.py                                       # LibriSpeech / 零拷贝 Seek JSONL / 文件级隔离 MUSAN / VoiceBench 数据流
│   ├── data_p0_tts.py                                   # ★ LibriTTS-R + 零拷贝 SoundFile.seek + <300MB IndexedJSONLTTSDataset (50,000h)
│   ├── qwen_p0_asr.py                                   # Zero-Conv Encoder-Free Speech-LLM + 两阶段解耦纯音频 Clean-Target Mid-JEPA
│   └── qwen_p0_tts.py                                   # TrueMELLEHead TTS + 双趟 25% SchedSamp + Clean-Target Mid-JEPA + Mode-2 双任务融合
├── scripts/
│   ├── stream_librilight_to_obs.py                      # ★ [独立脚本] 零 tar 落盘流式下载 large.tar -> 在线解压 -> 传华为云 OBS -> 自动删本地
│   ├── stream_librilight_to_obs.sh                      # ★ [独立脚本] 华为云 OBS 流式搬运一键启动封装 (本地峰值磁盘 <= 10 GB，支持断点续传)
│   ├── prepare_libriheavy_50kh.py                       # ★ [独立脚本] Libriheavy 50,000h 零拷贝 JSONL + 二进制 CSR 索引 (.idx.npz) 构建器
│   ├── download_libriheavy_50kh.sh                      # ★ [独立脚本] 大型服务器按需下载 Libriheavy 标注与 Libri-Light large 并建索引
│   ├── exp_h200_8gpu_veomni_tts_libriheavy50kh.sh       # ★ [独立脚本] 单节点 8×H200 Libriheavy 50,000h (T0 -> T2 vs T3★ -> N=1792) 启动器
│   ├── infer_custom_tts.py                              # ★ [独立脚本] 个人自定义零样本 TTS 语音克隆试听 (best_tts.pt + ref_audio/text -> wav)
│   ├── eval_gt_whisper_wer.py                           # ★ [独立脚本] Libriheavy / LibriTTS-R 真实音频 Whisper-large-v3 基准 WER 下界评测
│   ├── eval_full_test_clean_1792.py                     # ★ [独立脚本] 离线全集 test-clean (4-10s, N=1,792) WER + UTMOS + SIM-o/SIM-r 评测器
│   ├── exp_h200_eval_full1792_utmos.sh                  # ★ 8×H200 一键批量评测已有 T2/T3 best_tts.pt 的 1,792 句 WER + UTMOS + SIM
│   ├── eval_unified_dual_task.py                        # ★ 主线 C 单一融合权重同时评测 ASR (Clean/Other/5dB/0dB) 与 Zero-Shot TTS
│   ├── run_c_unified_dualtask_mode2_gpus59.sh           # 主线 C Mode-2 单模型双任务端到端流水线脚本
│   ├── train_veomni_tts.py                              # VeOmni FSDP2 大规模 TTS 训练主入口 (支持 585h & 50,000h IndexedJSONL & 断点续训)
│   ├── train_veomni_asr.py                              # VeOmni FSDP2 大规模 ASR / 无标注 Mid-JEPA 训练主入口
│   ├── exp_h200_veomni_tts585h.sh                       # 主线 B LibriTTS-R 585h VeOmni 启动脚本
│   ├── exp_h200_veomni_tts100h_pilot.sh                 # 主线 B LibriTTS-R 100h VeOmni 快速验证脚本
│   ├── exp_h200_veomni_asr.sh                           # 主线 A1 100h + 无标注 JEPA VeOmni 启动脚本
│   ├── exp_h200_veomni_a2_960h.sh                       # 主线 A2 960h + 无标注 JEPA VeOmni 启动脚本
│   ├── extract_omni_backbone.py                         # 物理剥离 Qwen3-Omni / Qwen2.5-Omni 编码器与 Talker 导出纯 Thinker 主干
│   ├── download_models.py                               # 一键预下载模型底座、Vocos-24kHz、Whisper-large-v3 与 VoiceBench
│   ├── download_large_scale_datasets.sh                 # 一键并发下载 LibriSpeech / MUSAN / Libri-Light(small,medium) / LibriTTS-R
│   ├── build_large_scale_manifests.py                   # Libri-Light (VAD JSON) 与 GigaSpeech 无标注零拷贝 JSONL 生成器
│   ├── run_p0_3_qwen_jepa.py                            # 标准 DDP 版主线 A 训练与评测入口
│   ├── run_p0_2_qwen_tts.py                             # 标准 DDP 版主线 B / 主线 C 训练与评测入口
│   └── eval_p0_2_diagnostics.py                         # TTS Exp A/B/C/D 四维深度诊断工具
└── tests/
    ├── test_large_scale_upgrades.py                     # 全链路自动化单测
    ├── check_upper_jepa.py                              # JEPA 梯度流向、因果性与零开销导出校验
    └── test_causal_mel_and_playback.py                  # 因果 STFT/Mel 流式等价性测试
```
