#!/usr/bin/env bash
# ==============================================================================
# VeOmni 加速版 · 大规模 ASR + 无标签 JEPA 实验脚本（专为 4 × H200 ~70GB/卡 + Qwen3-Omni-30B-A3B 定制）
#
# 核心提速（相对原版 HF Eager DDP 预计整体提速 3x ~ 5x）：
#   1. FSDP2 分片 30B 基座：单卡基座显存从 61 GB 直降至 ~15.2 GB，自动关闭 grad_checkpointing 省去重算！
#   2. Hopper cuBLAS `torch._grouped_mm` / VeOmni Triton 融合 128 专家：消灭每步 6,192 次 CPU-GPU 同步阻塞！
#   3. 动态 Token 预算长度分桶采样（max_tokens_per_gpu=4096）+ FA3/FA2/Liger-Kernel 自动探测！
#   4. 100% 兼容已有非 FSDP 跑出的 Stage-1 `resume_state.pt` / `best_inference.pt` 无缝续跑！
#
# 用法：
#   # 1. 全流程 (Stage-1 -> Mel-LLM 基线 -> 无标签 JEPA)
#   GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_asr.sh
#
#   # 2. 直接复用已跑完的 Stage-1 resume_state.pt 极速跑同数据 JEPA 或无标签冷启动：
#   S1_RESUME=/path/to/stage1_ep3/resume_state.pt STAGE=sup_jepa GPUS=0,1,2,3 bash scripts/exp_h200_veomni_asr.sh
#   STAGE=cold TRAIN_SPLITS=train-clean-100 UNLAB_MANIFEST=/data/manifests/ll_5k.jsonl GPUS=0,1,2,3 bash scripts/exp_h200_veomni_asr.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPUS="${GPUS:-0,1,2,3}"
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NPROC="${NPROC:-${#_GPU_ARR[@]}}"
MASTER_PORT="${MASTER_PORT:-29601}"
STAGE="${STAGE:-all}"  # all | s1 | base | sup_jepa | jepa | bridge | cold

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
TRAIN_SPLITS="${TRAIN_SPLITS:-train-clean-100}"
UNLAB_MANIFEST="${UNLAB_MANIFEST:-${DATA_ROOT}/manifests/librilight_medium_unlab.jsonl}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/a_veomni_omni30b}"
VEOMNI_CFG="${VEOMNI_CFG:-${REPO_ROOT}/configs/veomni/h200_4gpu_qwen3_omni_30b_asr.yaml}"
VEOMNI_SRC="${VEOMNI_SRC:-}"

BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-4096}"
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

PY_PATH="${REPO_ROOT}/src"
[[ -d "${REPO_ROOT}/.pydeps" ]] && PY_PATH="${PY_PATH}:${REPO_ROOT}/.pydeps"
[[ -n "${VEOMNI_SRC}" && -d "${VEOMNI_SRC}" ]] && PY_PATH="${VEOMNI_SRC}:${PY_PATH}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PY_PATH}:${PYTHONPATH:-}"

echo "[VeOmni-ASR] GPUS=${GPUS} (NPROC=${NPROC}) | bsz=${BATCH_SIZE} x accum=${GRAD_ACCUM} (max_tok=${MAX_TOKENS_PER_GPU}) | LLM=${LLM_PATH} | STAGE=${STAGE}"
mkdir -p "${OUT_ROOT}"

COMMON_ARGS=(
  --veomni-config "${VEOMNI_CFG}"
  --model-path "${LLM_PATH}"
  --data-root "${DATA_ROOT}"
  --audio-preset 16k_40ms
  --musan-split-mode disjoint
  --lora-rank "${LORA_RANK}"
  --lora-alpha "${LORA_ALPHA}"
  --train-splits "${TRAIN_SPLITS}"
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
  echo ">>> [VeOmni-A Step 1] Shared Stage-1 Align-First Anchor (Ep1..${S1_EPOCHS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode none --epochs "${EPOCHS}" --stop-after-epoch "${S1_EPOCHS}" --skip-final-test \
    --out-dir "${S1_DIR}"
}

run_base() {
  echo ">>> [VeOmni-A Step 2] Pure Mel-LLM Baseline (resumed from ${S1_RESUME} -> Ep${EPOCHS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode none --epochs "${EPOCHS}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --resume-ckpt "${S1_RESUME}" \
    --out-dir "${OUT_ROOT}/arm_a_mel_llm_base"
}

run_sup_jepa() {
  echo ">>> [VeOmni-A Same-Data Control] Clean-Target Mid-JEPA + 80% Exit (resumed from ${S1_RESUME}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    "${COMMON_ARGS[@]}" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --jepa-start-epoch "${JEPA_START_EPOCH}" --noise-start-epoch "${NOISE_START_EPOCH}" --p-noise 0.5 \
    --lambda-aux 0.2 --aux-warmup-steps 400 --aux-decay-start-frac 0.55 --aux-exit-frac 0.80 \
    --epochs "${EPOCHS}" \
    --resume-ckpt "${S1_RESUME}" \
    --out-dir "${OUT_ROOT}/arm_d1_sup"
}

run_jepa() {
  echo ">>> [VeOmni-A Joint Unlabeled] Align-First + Unlabeled JEPA + 80% Exit ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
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
    --out-dir "${OUT_ROOT}/arm_j7_joint_ll"
}

run_bridge() {
  local rem_ep=$(( EPOCHS - S1_EPOCHS ))
  (( rem_ep < 1 )) && rem_ep=1
  echo ">>> [VeOmni-A Bridge] Stage-1 -> ${UNLAB_PT_EPOCHS} Ep Pure Unlabeled JEPA -> ${rem_ep} Ep ASR ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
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
  echo ">>> [VeOmni-A Cold ★] Stage-0 Pure Unlabeled Audio JEPA (${UNLAB_PT_EPOCHS} Ep, Upper Frozen) -> ${EPOCHS} Ep Pure ASR ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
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

echo "[VeOmni-ASR DONE] Results saved under ${OUT_ROOT}"
