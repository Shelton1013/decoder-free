#!/usr/bin/env bash
# ==============================================================================
# VeOmni 加速版 · 主线 A2 一键实验脚本：960h LibriSpeech 全量标注 + 5,193h Libri-Light 无标注 JEPA
# 默认已按 4 × H200 (50% 共享显存 ~70GB/卡) + Qwen3-Omni-30B-A3B-Thinker-NoEncoder 调优！
#
# 用法：
#   # 1. 4×H200 一键跑完 960h Stage-1 (Ep1) -> 960h Mel-LLM 基线 -> 960h+5kh 无标签 JEPA
#   GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_a2_960h.sh
#
#   # 2. 若暂未上传 Libri-Light，可先跑同数据 960h JEPA 对照 (STAGE=sup_jepa) 或冷启动 (STAGE=cold)：
#   GPUS=0,1,2,3 STAGE=s1 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_a2_960h.sh
#   GPUS=0,1,2,3 STAGE=sup_jepa DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_a2_960h.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPUS="${GPUS:-0,1,2,3}"
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NPROC="${NPROC:-${#_GPU_ARR[@]}}"
MASTER_PORT="${MASTER_PORT:-29602}"
STAGE="${STAGE:-all}"  # all | s1 | base | sup_jepa | jepa | cold

DATA_ROOT="${DATA_ROOT:-/data/jepa_duplex_data}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
if [[ -z "${LLM_PATH:-}" ]]; then
  if [[ -d "${MODEL_ROOT}/Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder" ]]; then
    LLM_PATH="${MODEL_ROOT}/Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder"
  elif [[ -d "${MODEL_ROOT}/Qwen3-Omni-30B-A3B-Thinker-NoEncoder" ]]; then
    LLM_PATH="${MODEL_ROOT}/Qwen3-Omni-30B-A3B-Thinker-NoEncoder"
  else
    LLM_PATH="${MODEL_ROOT}/Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder"
  fi
fi
UNLAB_MANIFEST="${UNLAB_MANIFEST:-${DATA_ROOT}/manifests/librilight_medium_unlab.jsonl}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/a2_veomni_omni30b_960h}"
VEOMNI_CFG="${VEOMNI_CFG:-${REPO_ROOT}/configs/veomni/h200_4gpu_qwen3_omni_30b_asr.yaml}"
VEOMNI_SRC="${VEOMNI_SRC:-}"

BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-$(( 128 / (NPROC * BATCH_SIZE) > 0 ? 128 / (NPROC * BATCH_SIZE) : 1 ))}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-4096}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
EPOCHS="${EPOCHS:-8}"
S1_EPOCHS="${S1_EPOCHS:-1}"
NOISE_START_EPOCH="${NOISE_START_EPOCH:-$(( S1_EPOCHS + 1 ))}"
JEPA_START_EPOCH="${JEPA_START_EPOCH:-$(( S1_EPOCHS + 1 ))}"
DEV_MAX="${DEV_MAX:-800}"
DEV_OTHER_MAX="${DEV_OTHER_MAX:-800}"
UNLAB_PT_EPOCHS="${UNLAB_PT_EPOCHS:-0.25}"

S1_DIR="${S1_DIR:-${OUT_ROOT}/stage1_ep${S1_EPOCHS}}"
S1_RESUME="${S1_RESUME:-${S1_DIR}/resume_state.pt}"

LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-256}"
LR_PROJ="${LR_PROJ:-8e-4}"
LR_LORA="${LR_LORA:-2e-4}"
NUM_WORKERS="${NUM_WORKERS:-6}"

PY_PATH="${REPO_ROOT}/src"
[[ -d "${REPO_ROOT}/.pydeps" ]] && PY_PATH="${PY_PATH}:${REPO_ROOT}/.pydeps"
[[ -n "${VEOMNI_SRC}" && -d "${VEOMNI_SRC}" ]] && PY_PATH="${VEOMNI_SRC}:${PY_PATH}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PY_PATH}:${PYTHONPATH:-}"

echo "[VeOmni-A2-960h] GPUS=${GPUS} (NPROC=${NPROC}) | bsz=${BATCH_SIZE} x accum=${GRAD_ACCUM} (max_tok=${MAX_TOKENS_PER_GPU}) | LLM=${LLM_PATH} | STAGE=${STAGE}"
mkdir -p "${OUT_ROOT}"

COMMON_ARGS=(
  --veomni-config "${VEOMNI_CFG}"
  --model-path "${LLM_PATH}"
  --data-root "${DATA_ROOT}"
  --audio-preset 16k_40ms
  --musan-split-mode disjoint
  --lora-rank "${LORA_RANK}"
  --lora-alpha "${LORA_ALPHA}"
  --train-splits train-clean-100,train-clean-360,train-other-500
  --batch-size "${BATCH_SIZE}"
  --grad-accum "${GRAD_ACCUM}"
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
  --eval-batch-size "${EVAL_BATCH_SIZE}"
  --lr-proj "${LR_PROJ}"
  --lr-lora "${LR_LORA}"
  --num-workers "${NUM_WORKERS}"
  --dev-max-samples "${DEV_MAX}"
  --dev-other-max-samples "${DEV_OTHER_MAX}"
)

run_s1() {
  echo ">>> [VeOmni-A2 Step 1] Shared 960h Stage-1 Anchor (Ep1..${S1_EPOCHS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode none --epochs "${EPOCHS}" --stop-after-epoch "${S1_EPOCHS}" --skip-final-test \
    --out-dir "${S1_DIR}"
}

run_base() {
  echo ">>> [VeOmni-A2 Step 2] 960h Pure Mel-LLM Strong Baseline (resumed from ${S1_RESUME} -> Ep${EPOCHS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode none --epochs "${EPOCHS}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --resume-ckpt "${S1_RESUME}" \
    --out-dir "${OUT_ROOT}/arm_a_960h_mel_llm_base"
}

run_sup_jepa() {
  echo ">>> [VeOmni-A2 Same-Data Control] 960h Same-Data Clean-Target JEPA + 75% Exit ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --jepa-start-epoch "${JEPA_START_EPOCH}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --lambda-aux 0.15 --aux-warmup-steps 500 --aux-decay-start-frac 0.50 --aux-exit-frac 0.75 \
    --epochs "${EPOCHS}" \
    --resume-ckpt "${S1_RESUME}" \
    --out-dir "${OUT_ROOT}/arm_d1_960h_sup"
}

run_jepa() {
  if [[ ! -f "${UNLAB_MANIFEST}" ]]; then
    echo "[ERROR] Missing unlabeled manifest: ${UNLAB_MANIFEST}" >&2
    exit 1
  fi
  echo ">>> [VeOmni-A2 Step 3] 960h + Libri-Light 5,193h Unlabeled JEPA + 75% Exit ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    "${COMMON_ARGS[@]}" \
    --unlabeled-manifest "${UNLAB_MANIFEST}" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --jepa-start-epoch "${JEPA_START_EPOCH}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --lambda-aux 0.15 --lambda-unlab 0.75 --unlab-steps-per-opt 1 \
    --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
    --aux-warmup-steps 500 --aux-decay-start-frac 0.50 --aux-exit-frac 0.75 \
    --epochs "${EPOCHS}" \
    --resume-ckpt "${S1_RESUME}" \
    --out-dir "${OUT_ROOT}/arm_jepa_960h_ll5k"
}

run_cold() {
  if [[ ! -f "${UNLAB_MANIFEST}" ]]; then
    echo "[ERROR] Missing unlabeled manifest: ${UNLAB_MANIFEST}" >&2
    exit 1
  fi
  echo ">>> [VeOmni-A2 Cold ★] Stage-0 Pure Unlabeled Audio JEPA (${UNLAB_PT_EPOCHS} Ep, Upper Frozen) -> ${EPOCHS} Ep 960h ASR ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    "${COMMON_ARGS[@]}" \
    --unlabeled-manifest "${UNLAB_MANIFEST}" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --unlab-pretrain-epochs "${UNLAB_PT_EPOCHS}" --unlab-pretrain-only-jepa \
    --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
    --epochs "${EPOCHS}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --out-dir "${OUT_ROOT}/arm_cold_960h_ll5k"
}

case "${STAGE}" in
  all)      run_s1; run_base; run_jepa ;;
  s1)       run_s1 ;;
  base)     run_base ;;
  sup_jepa) run_sup_jepa ;;
  jepa)     run_jepa ;;
  cold)     run_cold ;;
  *)        echo "Unknown STAGE=${STAGE} (expected: all|s1|base|sup_jepa|jepa|cold)" >&2; exit 1 ;;
esac

echo "[VeOmni-A2-960h DONE] Results saved under ${OUT_ROOT}"
