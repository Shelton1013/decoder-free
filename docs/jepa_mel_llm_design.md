# Encoder-Free & Codec-Free Speech-LLM with Training-Only Causal JEPA：完整实验结论与大规模双线并行技术方案

> **Repository**: `https://github.com/Shelton1013/decoder-free`  
> **交互式论文级矢量图谱**: [`docs/jepa_mel_llm_plan.html`](./jepa_mel_llm_plan.html)  
> **核心代码**: `src/jepa_duplex/config.py`, `src/jepa_duplex/dist_utils.py`, `src/jepa_duplex/data_p0.py`, `src/jepa_duplex/data_p0_tts.py`, `src/jepa_duplex/qwen_p0_asr.py`, `src/jepa_duplex/qwen_p0_tts.py`, `scripts/run_p0_3_qwen_jepa.py`, `scripts/run_p0_2_qwen_tts.py`, `scripts/build_large_scale_manifests.py`, `scripts/download_large_scale_datasets.sh`

---

## 1. 核心科学定位：Align-First Clean-Target Self-Predictive Learning

本研究以 **原版 Mel-LLM (`arXiv:2606.10231`) & MELLE (`arXiv:2407.08551`)** 为严格对称基线，在**推理期 100% 零额外参数、零额外延迟**（训练辅助模块 `jepa_predictor.*`、`ema_*`、`ctc_head.*` 在导出时 100% 剥离）的前提下，系统研究 **Training-Only Clean-Target Causal JEPA** 对无编码器连续语音大模型（Encoder-Free Speech-LLM）的表征塑造规律：

1. **纯 Mel-LLM 的结构盲区**：原版 Mel-LLM 仅依赖末端文本交叉熵 $\mathcal{L}_{\text{CE}}$，既缺乏对输入音频时间步的密集预测监督，**更完全无法利用海量无标注纯音频（Unlabeled Speech）**。
2. **核心发现 1（Cold-Start 无标注自监督必崩 vs Align-First 半监督单调增益）**：
   - 在无独立语音编码器的 LLM 主干上，若**先做冷启动纯音频无标注 JEPA 再微调 ASR**（`Cold360`），即便隐状态方差健康（`online_std = 0.96`，零坍缩），也会将 `audio_proj + L0..15` 锁死在与冻结文本嵌入正交的纯声学流形中，导致 ASR WER 暴跌 **`+18.28% ~ +28.59%`**；
   - 反之，采用 **Align-First（少量标注数据锚定音文对齐子空间）→ 无标注纯音频 JEPA（`Bridge` 桥接或 `Joint` 联合）→ 中后期完全退出（Pure-CE Exit to `0.0`）**，仅引入 `3.6×` 无标注语音（`100h 标注 + 360h 无标注`）即可在全部评测集上单调超越纯 Mel-LLM（**Avg4 `-1.97%`、`test-other -1.72%`、`5dB -2.92%`、`0dB -2.78%`**），且显著超越仅用 `100h` 的有监督 JEPA。
3. **核心发现 2（全标注大数据上的多任务权衡与 P0 中途退出）**：
   - 在全标注充足（`460h`）条件下，持续预测未来声学隐态虽能稳定降低强噪退化率（`Δ_noise` 改善 `-0.5% ~ -0.7%`），但后期会因保留说话人/基频特征与词级不变性轻微竞争（Clean 微拖 `+0.3%`）；通过 **P0 中途余弦退火至 `0.0` 完全退出**（`F3c`）可消除后期拖累并保持抗噪优势。

---

## 2. 已完成的严格配对实证结果汇总（全部从共享 `resume_state.pt` 无损分叉）

> **配对控制标准**：所有对照实验组共享同一个 Stage-1 完整断点 `resume_state.pt`（含模型权重、AdamW 一二阶动量 `m_t/v_t`、精确 `LambdaLR` 步数及 CPU/CUDA RNG），采用每样本确定性加噪种子 `[train_seed, epoch, idx]`，并在完整 **10,800 条 LibriSpeech 测试语音**（`test-clean` 2,620 + `test-other` 2,939 + `5dB` 2,620 + `0dB` 2,620）与 **455 条 VoiceBench OpenBookQA** 上评测。

### 2.1 `0.5B` 有监督 `100h`（10 Epochs，9 组配对：JEPA `8/8` 全胜）

| 组别 | 配置摘要 | Clean ↓ | Other ↓ | 5dB ↓ | 0dB ↓ | **Avg4 ↓** | vs `A` | VB ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (`none`)** | 纯 Mel-LLM 基线 | `41.86%` | `68.42%` | `59.45%` | `68.48%` | `59.55%` | — (9/9) | `23.08%` |
| **D1** | Mid-Linear MSE All (`λ=0.2`) | `41.09%` | `67.65%` | **`57.40%`** | **`66.45%`** | **`58.15%`** | **`-1.41%`** | `20.44%` |
| **D3** | Mid-Linear Cos Noisy (`λ=0.2`) | **`41.01%`** | **`67.52%`** | `57.56%` | `66.80%` | `58.22%` | `-1.33%` | `20.00%` |
| **C3** | Upper-Linear Cos Noisy (`λ=0.2`) | `41.05%` | `68.13%` | `57.90%` | `67.11%` | `58.55%` | `-1.01%` | `20.66%` |
| **B1** | Mid-MLP MSE All (`λ=0.2`) | `41.58%` | `68.39%` | `57.55%` | `66.89%` | `58.60%` | `-0.95%` | `22.42%` |

### 2.2 `0.5B` 半监督无标注音频 JEPA（`100h` 标注 + `360h` 纯音频无标注 `text=""`）

| 组别 | 半监督范式 | Clean ↓ | Other ↓ | 5dB ↓ | 0dB ↓ | **Avg4 ↓** | vs `A_100h` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A_100h** | `0h` 无标注（纯 Mel-LLM） | `41.86%` | `68.42%` | `59.45%` | `68.48%` | `59.55%` | — |
| **D1_100h** | 仅 `100h` 自身 JEPA | `41.09%` | `67.65%` | `57.40%` | `66.45%` | `58.15%` | `-1.41%` |
| **Bridge360** | `100h Ep2` → `1ep 360h` 纯无标注桥接 → **纯 CE** | **`40.45%`** | `67.80%` | `57.20%` | `65.99%` | `57.86%` | **`-1.69%`** |
| **J2** | `1× 360h` 联合无标注 MSE (`λ=0.5`) | `40.92%` | `67.44%` | `57.25%` | **`65.70%`** | `57.83%` | **`-1.73%`** |
| **J3** | `1× 360h` 联合无标注 MSE (`λ=0.5`, `@80%` 退出) | `40.68%` | `67.28%` | `57.02%` | `65.92%` | `57.73%` | **`-1.83%`** |
| **J7 ★** | `2× 360h` 联合 (`Δ=0..4` + 20% 遮挡, `@80%` 退出) | `40.74%` | **`66.70%`** | **`56.53%`** | `66.38%` | **`57.59%`** | **`-1.97%`** |
| **Cold360_1ep** | **冷启动**先训 `1ep 360h` 无标注 → `100h` ASR | `60.20%` | `86.10%` | `78.59%` | `86.44%` | `77.83%` | `+18.28%` (崩) |
| **Cold360_2ep** | **冷启动**先训 `2ep 360h` 无标注 → `100h` ASR | `76.57%` | `93.36%` | `89.38%` | `93.26%` | `88.14%` | `+28.59%` (崩) |

### 2.3 `0.5B` 全标注 `460h`（4 Epochs，17 组含 P0 中途清零退出与 P1 遮挡去噪）

| 组别 | 日程与目标 | Clean ↓ | Other ↓ | 5dB ↓ | 0dB ↓ | **Avg4 ↓** | `Δ_noise` vs `A` | VB ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A_460h** | 纯 Mel-LLM（460h 全标注） | **`15.16%`** | **`40.05%`** | `29.06%` | `39.95%` | `31.05%` | `0.00%` | `24.84%` |
| **D1 (全程)** | Mid-Linear MSE All | `15.44%` | `40.54%` | `28.86%` | `39.84%` | `31.17%` | `-0.44%` | `24.62%` |
| **D1s (全程)** | Mid-Linear MSE All (`λ=0.5`) | `15.67%` | `40.78%` | `28.55%` | `40.07%` | `31.27%` | `-0.71%` | **`26.59%`** |
| **F2 (P0)** | `D1s` 于 `62.5%` 进度完全清零退出 | `15.42%` | `40.48%` | **`28.51%`** | `39.89%` | `31.07%` | `-0.57%` | `25.05%` |
| **F3c (P0 ★)** | `C3` 于 `55%` 进度完全清零退出 | `15.42%` | `40.57%` | `28.63%` | **`39.48%`** | **`31.02%`** | **`-0.71%`** | `24.62%` |

---

## 3. 大规模放量前工程审计与修复记录（Commit `c1dcd0e`）

1. **`P0-1`（消除中层 Hook 导致的 EMA 幽灵模型深拷贝）**：在 `qwen_p0_asr.py` 与 `qwen_p0_tts.py` 中统一改为**先执行 `_init_jepa_ema_teacher()` 深拷贝浅中层，再在在线层注册 `_hook_h_mid`**，通过 `gc.get_objects()` 单测验证额外模型实例为 `0`（避免 7B 模型每卡多耗 ~14 GB 显存）。
2. **`P0-2`（严格每样本加噪配对 + MUSAN 训练/评测文件级隔离）**：采用 `np.random.default_rng([train_seed, epoch, idx])` 确保跨实验组噪声 100% 配对一致；同时新增 `--musan-split-mode disjoint`，按文件将 MUSAN 固定切分为 **85% 训练池** 与 **15% 独立评测池**（强制 `assert isdisjoint`）。
3. **`P0-3`（`460h` Ep2 日志核验）**：经核查 `runs/p0_3_460h_s2/*/config.json` 与 `metrics.jsonl`，9 组均从共享 Ep1 `resume_state.pt` (`step=4142`) 恢复并显式设定 `noise_start_epoch=2, jepa_start_epoch=2`，Ep2 首步 (`step=4143`) 全部 9 组 `L_txt = 1.0818` 完全一致。
4. **多卡分布式与万小时流式扩展**：
   - `src/jepa_duplex/dist_utils.py`：平坦 FP32 桶化梯度 All-Reduce + 启动权重/EMA 广播，完美兼容 `--grad-checkpointing`（梯度误差 `<1e-6`）、`forward_unlabeled_jepa`、`compute_asr_loss` 与多卡并行分片评测；
   - `--audio-preset`：新增 `16k_40ms`（原生 16 kHz / 80-bin / `25 Hz` 高分辨率 ASR 前端）与 `vocos24k_43ms`（Vocos 24 kHz / 100-bin / `pf=4` `23.44 Hz` 听说统一前端，支持 `audio_proj + LoRA` 100% 零失配热启动 TTS）；
   - `scripts/build_large_scale_manifests.py` & `scripts/download_large_scale_datasets.sh`：一键并行下载 `LibriSpeech-960h`、`Libri-Light (small/medium)`、`LibriTTS-R-585h`、`MUSAN`，基于 VAD JSON 生成零拷贝 `SoundFile.seek` 流式清单。

---

## 4. 大规模多卡双线并行标准启动命令

### 4.1 数据准备（新机器一键并行拉取 + 生成 Libri-Light VAD 切片清单）

```bash
DATA_ROOT=/data/jepa_duplex_data JOBS=8 bash scripts/download_large_scale_datasets.sh
```

### 4.2 主线 A：大规模 Align-First + 万小时无标注 JEPA（`torchrun` 多卡 DDP，`16k_40ms`，`3B/7B`）

```bash
# Step A0: 建立共享 Stage-1 音文对齐起点（以 8 卡 Qwen2.5-3B, 100h 标注 Ep2 停机保存完整 resume_state.pt 为例）
PYTHONPATH=src torchrun --nproc_per_node=8 scripts/run_p0_3_qwen_jepa.py \
  --model-path Qwen/Qwen2.5-3B-Instruct --data-root /data/jepa_duplex_data \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 --train-splits train-clean-100 \
  --aux-mode none --epochs 12 --stop-after-epoch 2 --skip-final-test \
  --batch-size 8 --grad-accum 2 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --out-dir runs/scale_3b_100h_s1

# Step A1-Baseline: 纯 Mel-LLM 基线（从共享 resume_state.pt 无损恢复跑满 12 Ep）
PYTHONPATH=src torchrun --nproc_per_node=8 scripts/run_p0_3_qwen_jepa.py \
  --model-path Qwen/Qwen2.5-3B-Instruct --data-root /data/jepa_duplex_data \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 --train-splits train-clean-100 \
  --aux-mode none --epochs 12 --noise-start-epoch 3 --p-noise 0.5 \
  --batch-size 8 --grad-accum 2 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --resume-ckpt runs/scale_3b_100h_s1/resume_state.pt \
  --out-dir runs/scale_3b_100h_mel_llm

# Step A1-JEPA: Align-First + Libri-Light 5,000h 无标注纯音频 JEPA + 80% 退出（零推理开销）
PYTHONPATH=src torchrun --nproc_per_node=8 scripts/run_p0_3_qwen_jepa.py \
  --model-path Qwen/Qwen2.5-3B-Instruct --data-root /data/jepa_duplex_data \
  --audio-preset 16k_40ms --musan-split-mode disjoint --grad-checkpointing \
  --lora-rank 128 --lora-alpha 256 --train-splits train-clean-100 \
  --unlabeled-manifest /data/jepa_duplex_data/manifests/librilight_medium_unlab.jsonl \
  --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
  --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
  --jepa-start-epoch 3 --noise-start-epoch 3 --p-noise 0.5 \
  --lambda-aux 0.2 --lambda-unlab 1.0 --unlab-steps-per-opt 2 \
  --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
  --aux-warmup-steps 400 --aux-decay-start-frac 0.55 --aux-exit-frac 0.80 \
  --epochs 12 --batch-size 8 --grad-accum 2 --lr-proj 8e-4 --lr-lora 2e-4 \
  --dev-max-samples 2703 --dev-other-max-samples 2864 \
  --resume-ckpt runs/scale_3b_100h_s1/resume_state.pt \
  --out-dir runs/scale_3b_100h_jepa_ll5k
```

### 4.3 主线 B：统一 `vocos24k_43ms` 热启动 + `LibriTTS-R 585h` 全量抗漂移 TTS

```bash
# Step T0: 在 LibriSpeech-960h 上用统一 Vocos 24kHz pf=4 前端训练听说共享底座
PYTHONPATH=src torchrun --nproc_per_node=8 scripts/run_p0_3_qwen_jepa.py \
  --model-path Qwen/Qwen2.5-3B-Instruct --data-root /data/jepa_duplex_data \
  --vocos-dir /data/jepa_duplex_data/vocos_24khz --audio-preset vocos24k_43ms \
  --musan-split-mode disjoint --grad-checkpointing --lora-rank 128 --lora-alpha 256 \
  --train-splits train-clean-100,train-clean-360,train-other-500 \
  --aux-mode none --epochs 6 --batch-size 8 --grad-accum 2 \
  --lr-proj 8e-4 --lr-lora 2e-4 --dev-max-samples 2703 \
  --out-dir runs/unified_3b_vocos960_asr

# Step T2/T3: 零失配迁移 (audio_proj + LoRA) -> LibriTTS-R 585h 全量 + G2P + Haar-Coarse + Scheduled Sampling (+/- JEPA)
PYTHONPATH=src torchrun --nproc_per_node=8 scripts/run_p0_2_qwen_tts.py \
  --model-path Qwen/Qwen2.5-3B-Instruct \
  --data-root /data/jepa_duplex_data/libritts_r \
  --train-splits train-clean-100,train-clean-360,train-other-500 \
  --vocos-dir /data/jepa_duplex_data/vocos_24khz \
  --head-type melle --patch-frames 4 --sys-proj-type mlp2 \
  --lora-rank 128 --lora-alpha 256 --grad-checkpointing \
  --prompt-order melle_icl --use-g2p --ar-input-mode haar_coarse \
  --stop-tail-ticks 2 --sched-samp-prob 0.25 --sched-samp-start-frac 0.15 \
  --lambda-asr 0.25 --enable-ctc --ctc-upsample 2 --lambda-ctc 0.25 \
  --init-asr-lora-ckpt runs/unified_3b_vocos960_asr/best_inference.pt \
  --enable-jepa --jepa-predictor-mode mid_linear --jepa-horizons 0,1,2,4,8 \
  --jepa-ema-decay 0.998 --lambda-jepa 0.20 --jepa-cosine-decay \
  --epochs 12 --batch-size 8 --grad-accum 2 --lr-head 4e-4 --lr-lora 1.5e-4 \
  --out-dir runs/scale_3b_tts585_jepa
```

### 4.4 自动化回归单测

```bash
PYTHONPATH=src python tests/test_large_scale_upgrades.py
```
