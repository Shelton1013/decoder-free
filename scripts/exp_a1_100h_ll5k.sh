#!/usr/bin/env bash
# ==============================================================================
# 主线 A1 一键实验脚本：100h LibriSpeech 标注 + 5,193h Libri-Light 无标注纯音频 JEPA
# 默认已按 4 × H200 (50% 共享显存, 单卡峰值仅 ~28-30 GB) + Qwen2.5-Omni-7B 无编码器主干调优！
#
# 用法示例：
#   # 1. 默认用 0,1,2,3 号 4 张卡依次跑完 Stage-1 -> A1-Baseline -> A1-Joint5k (核心主表)
#   DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_a1_100h_ll5k.sh
#
#   # 2. 指定卡号或只跑其中某一步 (all | s1 | base | jepa | bridge | cold)
#   GPUS=4,5,6,7 STAGE=jepa DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_a1_100h_ll5k.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPUS="${GPUS:-0,1,2,3}"
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NPROC="${NPROC:-${#_GPU_ARR[@]}}"
MASTER_PORT="${MASTER_PORT:-29501}"
STAGE="${STAGE:-all}"  # all | s1 | base | sup_jepa | jepa | bridge | cold

DATA_ROOT="${DATA_ROOT:-/data/jepa_duplex_data}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
LLM_PATH="${LLM_PATH:-${MODEL_ROOT}/Qwen2.5-Omni-7B-Thinker-NoEncoder}"
UNLAB_MANIFEST="${UNLAB_MANIFEST:-${DATA_ROOT}/manifests/librilight_medium_unlab.jsonl}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/a1_omni7b_100h_ll5k}"

# 保证全局有效 Batch = 32 (每轮 891 步, 前 S1_EPOCHS 轮纯干净对齐)
BATCH_SIZE="${BATCH_SIZE:-$(( 32 / NPROC > 0 ? 32 / NPROC : 1 ))}"
GRAD_ACCUM="${GRAD_ACCUM:-$(( 32 / (NPROC * BATCH_SIZE) > 0 ? 32 / (NPROC * BATCH_SIZE) : 1 ))}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
EPOCHS="${EPOCHS:-16}"
S1_EPOCHS="${S1_EPOCHS:-3}"
NOISE_START_EPOCH="${NOISE_START_EPOCH:-$(( S1_EPOCHS + 1 ))}"
JEPA_START_EPOCH="${JEPA_START_EPOCH:-$(( S1_EPOCHS + 1 ))}"
DEV_MAX="${DEV_MAX:-800}"
DEV_OTHER_MAX="${DEV_OTHER_MAX:-800}"
UNLAB_PT_EPOCHS="${UNLAB_PT_EPOCHS:-0.2}"
S1_DIR="${S1_DIR:-${OUT_ROOT}/stage1_ep${S1_EPOCHS}}"
S1_RESUME="${S1_RESUME:-${S1_DIR}/resume_state.pt}"
S1_BEST="${S1_BEST:-${S1_DIR}/best_inference.pt}"

LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-256}"
LR_PROJ="${LR_PROJ:-6e-4}"
LR_LORA="${LR_LORA:-1.5e-4}"
NUM_WORKERS="${NUM_WORKERS:-6}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}/src"

echo "[EXP-A1] GPUS=${GPUS} (NPROC=${NPROC}) | bsz=${BATCH_SIZE} x accum=${GRAD_ACCUM} | eval_bsz=${EVAL_BATCH_SIZE} | epochs=${EPOCHS} (s1=${S1_EPOCHS}) | dev=${DEV_MAX}+${DEV_OTHER_MAX} | LLM=${LLM_PATH} | STAGE=${STAGE}"
mkdir -p "${OUT_ROOT}"

COMMON_ARGS=(
  --model-path "${LLM_PATH}"
  --data-root "${DATA_ROOT}"
  --audio-preset 16k_40ms
  --musan-split-mode disjoint
  --grad-checkpointing
  --lora-rank "${LORA_RANK}"
  --lora-alpha "${LORA_ALPHA}"
  --train-splits train-clean-100
  --batch-size "${BATCH_SIZE}"
  --grad-accum "${GRAD_ACCUM}"
  --eval-batch-size "${EVAL_BATCH_SIZE}"
  --lr-proj "${LR_PROJ}"
  --lr-lora "${LR_LORA}"
  --num-workers "${NUM_WORKERS}"
  --dev-max-samples "${DEV_MAX}"
  --dev-other-max-samples "${DEV_OTHER_MAX}"
)

run_s1() {
  echo ">>> [A1 Step 1/3] Shared Stage-1 Align-First Anchor (Ep1..${S1_EPOCHS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode none --epochs "${EPOCHS}" --stop-after-epoch "${S1_EPOCHS}" --skip-final-test \
    --out-dir "${S1_DIR}"
}

run_base() {
  echo ">>> [A1 Step 2/3] Pure Mel-LLM Baseline (100h only, resumed from ${S1_RESUME} -> Ep${EPOCHS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode none --epochs "${EPOCHS}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --resume-ckpt "${S1_RESUME}" \
    --out-dir "${OUT_ROOT}/arm_a_mel_llm_base"
}

run_sup_jepa() {
  echo ">>> [A1 Same-Data Control] 100h Same-Data Clean-Target JEPA + 80% Exit (Zero extra datasets!) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --jepa-start-epoch "${JEPA_START_EPOCH}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --lambda-aux 0.2 --aux-warmup-steps 400 --aux-decay-start-frac 0.55 --aux-exit-frac 0.80 \
    --epochs "${EPOCHS}" \
    --resume-ckpt "${S1_RESUME}" \
    --out-dir "${OUT_ROOT}/arm_d1_sup_100h"
}

run_jepa() {
  if [[ ! -f "${UNLAB_MANIFEST}" ]]; then
    echo "[ERROR] Missing unlabeled manifest: ${UNLAB_MANIFEST}" >&2
    exit 1
  fi
  echo ">>> [A1 Step 3/3] Align-First + Libri-Light Unlabeled JEPA + 80% Exit (Ep${JEPA_START_EPOCH}..${EPOCHS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    "${COMMON_ARGS[@]}" \
    --unlabeled-manifest "${UNLAB_MANIFEST}" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --jepa-start-epoch "${JEPA_START_EPOCH}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --lambda-aux 0.2 --lambda-unlab 1.0 --unlab-steps-per-opt 2 \
    --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
    --aux-warmup-steps 400 --aux-decay-start-frac 0.55 --aux-exit-frac 0.80 \
    --epochs "${EPOCHS}" \
    --resume-ckpt "${S1_RESUME}" \
    --out-dir "${OUT_ROOT}/arm_j7_joint_ll5k"
}

run_bridge() {
  if [[ ! -f "${UNLAB_MANIFEST}" ]]; then
    echo "[ERROR] Missing unlabeled manifest: ${UNLAB_MANIFEST}" >&2
    exit 1
  fi
  local rem_ep=$(( EPOCHS - S1_EPOCHS ))
  (( rem_ep < 1 )) && rem_ep=1
  echo ">>> [A1 Bridge] Align-First -> ${UNLAB_PT_EPOCHS} Ep Pure Unlabeled JEPA Bridge -> ${rem_ep} Ep Pure Mel-LLM CE ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    "${COMMON_ARGS[@]}" \
    --unlabeled-manifest "${UNLAB_MANIFEST}" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --unlab-pretrain-epochs "${UNLAB_PT_EPOCHS}" --unlab-pretrain-only-jepa \
    --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
    --epochs "${rem_ep}" --noise-start-epoch 1 --p-noise 0.5 \
    --ckpt "${S1_BEST}" \
    --out-dir "${OUT_ROOT}/arm_bridge_ll"
}

run_cold() {
  if [[ ! -f "${UNLAB_MANIFEST}" ]]; then
    echo "[ERROR] Missing unlabeled manifest: ${UNLAB_MANIFEST}" >&2
    exit 1
  fi
  echo ">>> [A1 Cold ★] Stage-0 Pure Unlabeled JEPA (${UNLAB_PT_EPOCHS} Ep, Upper Frozen) -> ${EPOCHS} Ep Pure 100h ASR ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    "${COMMON_ARGS[@]}" \
    --unlabeled-manifest "${UNLAB_MANIFEST}" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --unlab-pretrain-epochs "${UNLAB_PT_EPOCHS}" --unlab-pretrain-only-jepa \
    --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
    --epochs "${EPOCHS}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --out-dir "${OUT_ROOT}/arm_cold_ll"
}

case "${STAGE}" in
  all)      run_s1; run_base; run_jepa ;;
  s1)       run_s1 ;;
  base)     run_base ;;
  sup_jepa) run_sup_jepa ;;
  jepa)     run_jepa ;;
  bridge)   run_bridge ;;
  cold)     run_cold ;;
  *)        echo "Unknown STAGE=${STAGE} (expected: all|s1|base|sup_jepa|jepa|bridge|cold)" >&2; exit 1 ;;
esac

echo "[EXP-A1 DONE] Results saved under ${OUT_ROOT}"
