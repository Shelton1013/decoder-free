#!/usr/bin/env bash
# ==============================================================================
# VeOmni 加速版 · 轻量 `train-clean-100` (53.8h) TTS 快速打通与小规模验证脚本
# 专为 4 × H200 (~70GB/卡) + Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder 定制！
#
# 仅需上传 3 个最小 LibriTTS-R 子集包（合计仅 ~18 GB，无需 360/500、无需 LibriSpeech/MUSAN）：
#   - train_clean_100.tar.gz  (~16 GB)
#   - dev_clean.tar.gz        (~1 GB)
#   - test_clean.tar.gz       (~1 GB)
# 放到 ${DATA_ROOT}/libritts_r/ 目录下（已解压或未解压 .tar.gz 均可，脚本会自动检测解压并建索引！）
#
# 两种一键运行模式：
#   1. 【强烈推荐先跑】5~8 分钟全链路冒烟打通验证（SMOKE=1，各跑 20 步 + 真实合成音频 + Whisper 评测）：
#      SMOKE=1 GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models \
#        bash scripts/exp_h200_veomni_tts100h_pilot.sh
#
#   2. `train-clean-100` (53.8h) 完整快速收敛对比实验（T0 3轮 -> T2 8轮 -> T3 8轮 -> Diagnostics）：
#      GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models \
#        bash scripts/exp_h200_veomni_tts100h_pilot.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPUS="${GPUS:-0,1,2,3}"
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NPROC="${NPROC:-${#_GPU_ARR[@]}}"
MASTER_PORT="${MASTER_PORT:-29605}"
STAGE="${STAGE:-all}"    # all | t0 | t2 | t3 | diag
SMOKE="${SMOKE:-0}"      # 1 = 20-step ultra-fast end-to-end pipeline verification (~5-8 mins)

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

LT_DIR="${LT_DIR:-${DATA_ROOT}/libritts_r}"
VOCOS_DIR="${VOCOS_DIR:-${DATA_ROOT}/vocos_24khz}"
WHISPER_DIR="${WHISPER_DIR:-${MODEL_ROOT}/whisper-large-v3}"
VEOMNI_CFG="${VEOMNI_CFG:-${REPO_ROOT}/configs/veomni/h200_4gpu_qwen3_omni_30b_tts.yaml}"
VEOMNI_SRC="${VEOMNI_SRC:-}"

if [[ "${SMOKE}" == "1" ]]; then
  OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/b_veomni_omni30b_tts100h_smoke}"
  T0_MAX_STEPS="${T0_MAX_STEPS:-20}"
  TTS_MAX_STEPS="${TTS_MAX_STEPS:-20}"
  T0_EPOCHS="${T0_EPOCHS:-1}"
  TTS_EPOCHS="${TTS_EPOCHS:-1}"
  DEV_MAX="${DEV_MAX:-32}"
  EVAL_SAMPLES="${EVAL_SAMPLES:-12}"
  FINAL_EVAL_SAMPLES="${FINAL_EVAL_SAMPLES:-12}"
  EVAL_EVERY_STEPS="${EVAL_EVERY_STEPS:-0}"
else
  OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/b_veomni_omni30b_tts100h_pilot}"
  T0_MAX_STEPS="${T0_MAX_STEPS:-0}"
  TTS_MAX_STEPS="${TTS_MAX_STEPS:-0}"
  T0_EPOCHS="${T0_EPOCHS:-3}"
  TTS_EPOCHS="${TTS_EPOCHS:-8}"
  DEV_MAX="${DEV_MAX:-400}"
  EVAL_SAMPLES="${EVAL_SAMPLES:-60}"
  FINAL_EVAL_SAMPLES="${FINAL_EVAL_SAMPLES:-200}"
  EVAL_EVERY_STEPS="${EVAL_EVERY_STEPS:-0}"
fi

BATCH_SIZE="${BATCH_SIZE:-12}"
GRAD_ACCUM="${GRAD_ACCUM:-$(( 96 / (NPROC * BATCH_SIZE) > 0 ? 96 / (NPROC * BATCH_SIZE) : 1 ))}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-3200}"
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-256}"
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

echo "[VeOmni-TTS100h-Pilot] SMOKE=${SMOKE} | GPUS=${GPUS} (NPROC=${NPROC}) | bsz=${BATCH_SIZE} x accum=${GRAD_ACCUM} | LLM=${LLM_PATH} | LT_DIR=${LT_DIR} | STAGE=${STAGE}"
mkdir -p "${OUT_ROOT}" "${LT_DIR}"

# Auto-extract tarballs if user uploaded raw OpenSLR .tar.gz archives into ${LT_DIR} or ${DATA_ROOT}
for pair in "train-clean-100:train_clean_100.tar.gz" "dev-clean:dev_clean.tar.gz" "test-clean:test_clean.tar.gz"; do
  sp="${pair%%:*}"
  tgz="${pair##*:}"
  if [[ ! -d "${LT_DIR}/${sp}" && ! -d "${LT_DIR}/LibriTTS_R/${sp}" ]]; then
    for cand_tgz in "${LT_DIR}/${tgz}" "${DATA_ROOT}/${tgz}" "${DATA_ROOT}/_archives/${tgz}"; do
      if [[ -f "${cand_tgz}" ]]; then
        echo "[Auto-Extract] Extracting ${cand_tgz} -> ${LT_DIR} ..."
        tar -xzf "${cand_tgz}" -C "${LT_DIR}"
        break
      fi
    done
  fi
done

# Pre-build JSONL manifests for train-clean-100, dev-clean, test-clean so T0 & TTS work with 0 LibriSpeech files!
python3 - "${LT_DIR}" << 'PY'
import sys
from jepa_duplex.data_p0_tts import load_libritts_r_manifest

lt_dir = sys.argv[1]
for sp in ("train-clean-100", "dev-clean", "test-clean"):
    items = load_libritts_r_manifest(lt_dir, sp)
    print(f"[Manifest-Ready] {sp}: {len(items)} utterances indexed under {lt_dir}")
PY

run_t0() {
  echo ">>> [Pilot Step T0] Native-24kHz LibriTTS-R train-clean-100 (53.8h) Warm-Start (epochs=${T0_EPOCHS}, max_steps=${T0_MAX_STEPS}) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    --veomni-config "${VEOMNI_CFG}" \
    --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
    --vocos-dir "${VOCOS_DIR}" --audio-preset vocos24k_43ms \
    --musan-split-mode disjoint \
    --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}" \
    --train-splits "" \
    --train-manifest "${LT_DIR}/manifest_train-clean-100.jsonl" \
    --aux-mode none --epochs "${T0_EPOCHS}" --max-steps "${T0_MAX_STEPS}" \
    --p-noise 0.0 --skip-final-test \
    --batch-size 16 --grad-accum 1 --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}" \
    --eval-batch-size 32 --lr-proj 8e-4 --lr-lora 2e-4 --num-workers "${NUM_WORKERS}" \
    --dev-max-samples "${DEV_MAX}" --dev-other-max-samples 0 \
    --out-dir "${OUT_ROOT}/t0_vocos100h_asr"
}

TTS_COMMON=(
  --veomni-config "${VEOMNI_CFG}"
  --model-path "${LLM_PATH}"
  --data-root "${LT_DIR}"
  --train-splits train-clean-100
  --vocos-dir "${VOCOS_DIR}"
  --whisper-dir "${WHISPER_DIR}"
  --head-type melle --patch-frames 4 --sys-proj-type mlp2
  --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}"
  --prompt-order melle_icl --stop-tail-ticks 2
  --lambda-asr 0.25 --enable-ctc --ctc-upsample 2 --lambda-ctc 0.25
  --init-asr-lora-ckpt "${OUT_ROOT}/t0_vocos100h_asr/best_inference.pt"
  --epochs "${TTS_EPOCHS}" --max-steps "${TTS_MAX_STEPS}"
  --batch-size "${BATCH_SIZE}" --grad-accum "${GRAD_ACCUM}"
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
  --lr-head 4e-4 --lr-lora 1.5e-4 --num-workers "${NUM_WORKERS}"
  --eval-samples "${EVAL_SAMPLES}" --final-eval-samples "${FINAL_EVAL_SAMPLES}"
  --eval-every-epochs "${EVAL_EVERY_EPOCHS:-1}" --eval-every-steps "${EVAL_EVERY_STEPS}"
)

run_t2() {
  echo ">>> [Pilot Step T2] train-clean-100 Anti-Drift Baseline (G2P + Haar-Coarse + SchedSamp, No JEPA) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_tts.py \
    "${TTS_COMMON[@]}" \
    --use-g2p --ar-input-mode haar_coarse --sched-samp-prob 0.25 --sched-samp-start-frac 0.15 \
    --out-dir "${OUT_ROOT}/t2_100h_antidrift_nojepa"
}

run_t3() {
  echo ">>> [Pilot Step T3 ★] train-clean-100 Anti-Drift + Clean-Target Causal Mid-JEPA + 80% Exit ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_tts.py \
    "${TTS_COMMON[@]}" \
    --use-g2p --ar-input-mode haar_coarse --sched-samp-prob 0.25 --sched-samp-start-frac 0.15 \
    --enable-jepa --jepa-predictor-mode mid_linear --jepa-horizons 0,1,2,4,8 \
    --jepa-ema-decay 0.998 --lambda-jepa 0.20 --jepa-warmup-steps 200 \
    --jepa-decay-start-frac 0.55 --jepa-exit-frac 0.80 \
    --out-dir "${OUT_ROOT}/t3_100h_antidrift_midjepa"
}

run_diag() {
  if [[ "${SMOKE}" == "1" ]]; then
    echo "[SMOKE=1] Skipping heavy 4D diagnostics in smoke mode (T0 + T2 + T3 + Whisper eval all verified!)."
    return
  fi
  echo ">>> [Pilot Step T-Diag] 4D Zero-Cost TTS Diagnostics on T2 vs T3 ..."
  for arm in t2_100h_antidrift_nojepa t3_100h_antidrift_midjepa; do
    if [[ -f "${OUT_ROOT}/${arm}/best_tts.pt" ]]; then
      CUDA_VISIBLE_DEVICES="${GPUS}" python3 scripts/eval_p0_2_diagnostics.py \
        --model-path "${LLM_PATH}" --data-root "${LT_DIR}" \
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
  t2)   run_t2 ;;
  t3)   run_t3 ;;
  diag) run_diag ;;
  *)    echo "Unknown STAGE=${STAGE} (expected: all|t0|t2|t3|diag)" >&2; exit 1 ;;
esac

echo "[VeOmni-TTS100h-Pilot DONE] Results saved under ${OUT_ROOT}"
