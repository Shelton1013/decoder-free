#!/usr/bin/env bash
# ==============================================================================
# 主线 A2 一键实验脚本：960h LibriSpeech 全量标注 + 5,193h Libri-Light 无标注纯音频 JEPA
# 默认已按 4 × H200 (50% 共享显存, 单卡峰值仅 ~35-38 GB; 若想更低可传 BATCH_SIZE=8 GRAD_ACCUM=4)
# + Qwen2.5-Omni-7B 无编码器主干调优！
#
# 用法：
#   GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_a2_960h_ll5k.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPUS="${GPUS:-0,1,2,3}"
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NPROC="${NPROC:-${#_GPU_ARR[@]}}"
MASTER_PORT="${MASTER_PORT:-29502}"
STAGE="${STAGE:-all}"  # all | s1 | base | jepa

DATA_ROOT="${DATA_ROOT:-/data/jepa_duplex_data}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
LLM_PATH="${LLM_PATH:-${MODEL_ROOT}/Qwen2.5-Omni-7B-Thinker-NoEncoder}"
UNLAB_MANIFEST="${UNLAB_MANIFEST:-${DATA_ROOT}/manifests/librilight_medium_unlab.jsonl}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/a2_omni7b_960h_ll5k}"

BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-$(( 128 / (NPROC * BATCH_SIZE) > 0 ? 128 / (NPROC * BATCH_SIZE) : 1 ))}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
EPOCHS="${EPOCHS:-8}"
DEV_MAX="${DEV_MAX:-800}"
DEV_OTHER_MAX="${DEV_OTHER_MAX:-800}"
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-256}"
LR_PROJ="${LR_PROJ:-8e-4}"
LR_LORA="${LR_LORA:-2e-4}"
NUM_WORKERS="${NUM_WORKERS:-6}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}/src"

echo "[EXP-A2] GPUS=${GPUS} (NPROC=${NPROC}) | bsz=${BATCH_SIZE} x accum=${GRAD_ACCUM} | eval_bsz=${EVAL_BATCH_SIZE} | epochs=${EPOCHS} | dev=${DEV_MAX}+${DEV_OTHER_MAX} | LLM=${LLM_PATH} | STAGE=${STAGE}"
mkdir -p "${OUT_ROOT}"

COMMON_ARGS=(
  --model-path "${LLM_PATH}"
  --data-root "${DATA_ROOT}"
  --audio-preset 16k_40ms
  --musan-split-mode disjoint
  --grad-checkpointing
  --lora-rank "${LORA_RANK}"
  --lora-alpha "${LORA_ALPHA}"
  --train-splits train-clean-100,train-clean-360,train-other-500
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
  echo ">>> [A2 Step 1/3] Shared 960h Stage-1 Anchor (Ep1 = ~2,197 clean steps) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode none --epochs "${EPOCHS}" --stop-after-epoch 1 --skip-final-test \
    --out-dir "${OUT_ROOT}/stage1_ep1"
}

run_base() {
  echo ">>> [A2 Step 2/3] 960h Pure Mel-LLM Strong Baseline (Ep2..${EPOCHS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode none --epochs "${EPOCHS}" --noise-start-epoch 2 --p-noise 0.5 \
    --resume-ckpt "${OUT_ROOT}/stage1_ep1/resume_state.pt" \
    --out-dir "${OUT_ROOT}/arm_a_960h_mel_llm_base"
}

run_jepa() {
  echo ">>> [A2 Step 3/3] 960h + Libri-Light 5,193h Unlabeled JEPA + 75% Exit (Ep2..${EPOCHS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    "${COMMON_ARGS[@]}" \
    --unlabeled-manifest "${UNLAB_MANIFEST}" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --jepa-start-epoch 2 --noise-start-epoch 2 --p-noise 0.5 \
    --lambda-aux 0.15 --lambda-unlab 0.75 --unlab-steps-per-opt 1 \
    --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-var-reg 0.05 \
    --aux-warmup-steps 500 --aux-decay-start-frac 0.50 --aux-exit-frac 0.75 \
    --epochs "${EPOCHS}" \
    --resume-ckpt "${OUT_ROOT}/stage1_ep1/resume_state.pt" \
    --out-dir "${OUT_ROOT}/arm_jepa_960h_ll5k"
}

case "${STAGE}" in
  all)  run_s1; run_base; run_jepa ;;
  s1)   run_s1 ;;
  base) run_base ;;
  jepa) run_jepa ;;
  *)    echo "Unknown STAGE=${STAGE} (expected: all|s1|base|jepa)" >&2; exit 1 ;;
esac

echo "[EXP-A2 DONE] Results saved under ${OUT_ROOT}"
