#!/usr/bin/env bash
# ==============================================================================
# 主线 B 一键实验脚本：960h 统一 Vocos 底座 (T0) -> LibriTTS-R 585h 全量抗漂移 Zero-Shot TTS
# 默认已按 4 × H200 (50% 共享显存, 单卡峰值 ~32-36 GB) + Qwen2.5-Omni-7B 无编码器主干调优！
#
# 用法：
#   GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_b_tts585h.sh
#   # 或单独跑某一步 (all | t0 | t1 | t2 | t3 | diag)
#   GPUS=0,1,2,3 STAGE=t3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_b_tts585h.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPUS="${GPUS:-0,1,2,3}"
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NPROC="${NPROC:-${#_GPU_ARR[@]}}"
MASTER_PORT="${MASTER_PORT:-29503}"
STAGE="${STAGE:-all}"  # all | t0 | t1 | t2 | t3 | diag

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
VOCOS_DIR="${VOCOS_DIR:-${DATA_ROOT}/vocos_24khz}"
WHISPER_DIR="${WHISPER_DIR:-${MODEL_ROOT}/whisper-large-v3}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/b_omni30b_tts585h}"

BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-$(( 128 / (NPROC * BATCH_SIZE) > 0 ? 128 / (NPROC * BATCH_SIZE) : 1 ))}"
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-256}"
NUM_WORKERS="${NUM_WORKERS:-6}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}/src"

echo "[EXP-B] GPUS=${GPUS} (NPROC=${NPROC}) | bsz=${BATCH_SIZE} x accum=${GRAD_ACCUM} | LLM=${LLM_PATH} | STAGE=${STAGE}"
mkdir -p "${OUT_ROOT}"

run_t0() {
  local lt_dir="${DATA_ROOT}/libritts_r"
  local t0_data_args=()
  python3 - "${lt_dir}" << 'PY' || true
import os, sys
from jepa_duplex.data_p0_tts import load_libritts_r_manifest
lt = sys.argv[1]
if os.path.isdir(lt):
    for sp in ("train-clean-100", "train-clean-360", "train-other-500", "dev-clean", "test-clean"):
        try:
            load_libritts_r_manifest(lt, sp)
        except Exception:
            pass
PY
  if [[ -f "${lt_dir}/manifest_train-clean-100.jsonl" && -f "${lt_dir}/manifest_train-clean-360.jsonl" && -f "${lt_dir}/manifest_train-other-500.jsonl" ]]; then
    echo ">>> [B Step T0] Unified vocos24k_43ms Native-24kHz LibriTTS-R 585h Shared Backbone (3 Epochs) ..."
    t0_data_args=(
      --train-splits ""
      --train-manifest "${lt_dir}/manifest_train-clean-100.jsonl,${lt_dir}/manifest_train-clean-360.jsonl,${lt_dir}/manifest_train-other-500.jsonl"
    )
  else
    echo ">>> [B Step T0] Unified vocos24k_43ms LibriSpeech-960h Shared Backbone (3 Epochs) ..."
    t0_data_args=(--train-splits "train-clean-100,train-clean-360,train-other-500")
  fi
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_3_qwen_jepa.py \
    --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
    --vocos-dir "${VOCOS_DIR}" --audio-preset vocos24k_43ms \
    --musan-split-mode disjoint --grad-checkpointing \
    --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}" \
    "${t0_data_args[@]}" \
    --aux-mode none --epochs "${T0_EPOCHS:-3}" --p-noise 0.0 --skip-final-test \
    --batch-size 16 --grad-accum "$(( 128 / (NPROC * 16) > 0 ? 128 / (NPROC * 16) : 1 ))" \
    --eval-batch-size 32 --lr-proj 8e-4 --lr-lora 2e-4 --num-workers "${NUM_WORKERS}" \
    --dev-max-samples 800 \
    --out-dir "${OUT_ROOT}/t0_unified_vocos960_asr"
}

TTS_COMMON=(
  --model-path "${LLM_PATH}"
  --data-root "${DATA_ROOT}/libritts_r"
  --train-splits train-clean-100,train-clean-360,train-other-500
  --vocos-dir "${VOCOS_DIR}"
  --whisper-dir "${WHISPER_DIR}"
  --head-type melle --patch-frames 4 --sys-proj-type mlp2
  --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}" --grad-checkpointing
  --prompt-order melle_icl --stop-tail-ticks 2
  --lambda-asr 0.25 --enable-ctc --ctc-upsample 2 --lambda-ctc 0.25
  --init-asr-lora-ckpt "${OUT_ROOT}/t0_unified_vocos960_asr/best_inference.pt"
  --epochs "${TTS_EPOCHS:-10}" --batch-size "${BATCH_SIZE}" --grad-accum "${GRAD_ACCUM}"
  --lr-head 4e-4 --lr-lora 1.5e-4 --num-workers "${NUM_WORKERS}"
  --eval-samples "${EVAL_SAMPLES:-60}" --final-eval-samples "${FINAL_EVAL_SAMPLES:-200}"
  --eval-every-epochs "${EVAL_EVERY_EPOCHS:-1}"
)

run_t1() {
  echo ">>> [B Step T1] Scaled 585h MELLE Baseline (Raw BPE + Full AR, No JEPA) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_2_qwen_tts.py \
    "${TTS_COMMON[@]}" \
    --out-dir "${OUT_ROOT}/t1_585h_melle_bpe"
}

run_t2() {
  echo ">>> [B Step T2] Scaled 585h Anti-Drift Baseline (+ G2P + Haar-Coarse + SchedSamp, No JEPA) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_2_qwen_tts.py \
    "${TTS_COMMON[@]}" \
    --use-g2p --ar-input-mode haar_coarse --sched-samp-prob 0.25 --sched-samp-start-frac 0.15 \
    --out-dir "${OUT_ROOT}/t2_585h_antidrift_nojepa"
}

run_t3() {
  echo ">>> [B Step T3 ★] Scaled 585h Anti-Drift + Clean-Target Causal JEPA (0 Inference Overhead) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/run_p0_2_qwen_tts.py \
    "${TTS_COMMON[@]}" \
    --use-g2p --ar-input-mode haar_coarse --sched-samp-prob 0.25 --sched-samp-start-frac 0.15 \
    --enable-jepa --jepa-predictor-mode mid_linear --jepa-horizons 0,1,2,4,8 \
    --jepa-ema-decay 0.998 --lambda-jepa 0.20 --jepa-warmup-steps 400 \
    --jepa-decay-start-frac 0.55 --jepa-exit-frac 0.80 \
    --out-dir "${OUT_ROOT}/t3_585h_antidrift_jepa"
}

run_diag() {
  echo ">>> [B Step T-Diag] 4D Zero-Cost TTS Diagnostics on T2 vs T3 ..."
  for arm in t2_585h_antidrift_nojepa t3_585h_antidrift_jepa; do
    if [[ -f "${OUT_ROOT}/${arm}/best_tts.pt" ]]; then
      CUDA_VISIBLE_DEVICES="${_GPU_ARR[0]}" python3 scripts/eval_p0_2_diagnostics.py \
        --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}/libritts_r" \
        --vocos-dir "${VOCOS_DIR}" --whisper-dir "${WHISPER_DIR}" \
        --head-type melle --patch-frames 4 --sys-proj-type mlp2 \
        --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}" \
        --prompt-order melle_icl --use-g2p --ar-input-mode haar_coarse \
        --ckpt "${OUT_ROOT}/${arm}/best_tts.pt" \
        --out-json "${OUT_ROOT}/${arm}/diagnostics.json"
    fi
  done
}

case "${STAGE}" in
  all)  run_t0; run_t2; run_t3; run_diag ;;
  t0)   run_t0 ;;
  t1)   run_t1 ;;
  t2)   run_t2 ;;
  t3)   run_t3 ;;
  diag) run_diag ;;
  *)    echo "Unknown STAGE=${STAGE} (expected: all|t0|t1|t2|t3|diag)" >&2; exit 1 ;;
esac

echo "[EXP-B DONE] Results saved under ${OUT_ROOT}"
