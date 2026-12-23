#!/usr/bin/env bash
# ==============================================================================
# VeOmni 加速版 · 主线 B 一键实验脚本（专为 4 × H200 50% 共享显存 ~70GB/卡 定制）
# 主干默认：Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder（48 层 128 专家 Top-8 MoE 无编码器主干）
#
# 启用加速项：
#   1. VeOmni / FSDP2 权重分片（30B 基座从 61 GB 压至 ~15.2 GB/卡，自动关闭 grad_checkpointing 提速 ~30%）
#   2. Hopper cuBLAS `torch._grouped_mm` / VeOmni Triton 128 专家融合算子（消灭每步上万次 CPU-GPU 同步阻塞）
#   3. 动态 Token 预算长度分桶采样（max_tokens_per_gpu=3200，消除 40%+ Mel Padding 空算）
#   4. 自动探测启用 FlashAttention-3 / FlashAttention-2 + Liger-Kernel 融合算子
#
# 用法：
#   # 一键跑完 T0 -> T2 (无 JEPA) -> T3 (Mid-JEPA + 80% 退出) -> Diagnostics
#   GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_tts585h.sh
#
#   # 如果离线上传了 ByteDance-Seed/VeOmni 源码目录（免编译挂载）：
#   VEOMNI_SRC=/data/VeOmni GPUS=0,1,2,3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_tts585h.sh
#
#   # 也可以在完成 T0 后，拆成 2×H200 vs 2×H200 同时并行跑 T2 和 T3：
#   GPUS=0,1,2,3 STAGE=t0 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_tts585h.sh
#   GPUS=0,1 MASTER_PORT=29611 STAGE=t2 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_tts585h.sh &
#   GPUS=2,3 MASTER_PORT=29612 STAGE=t3 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models bash scripts/exp_h200_veomni_tts585h.sh &
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPUS="${GPUS:-0,1,2,3}"
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NPROC="${NPROC:-${#_GPU_ARR[@]}}"
MASTER_PORT="${MASTER_PORT:-29603}"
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
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/b_veomni_omni30b_tts585h}"
VEOMNI_CFG="${VEOMNI_CFG:-${REPO_ROOT}/configs/veomni/h200_4gpu_qwen3_omni_30b_tts.yaml}"
VEOMNI_SRC="${VEOMNI_SRC:-}"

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

echo "[VeOmni-TTS585h] GPUS=${GPUS} (NPROC=${NPROC}) | bsz=${BATCH_SIZE} x accum=${GRAD_ACCUM} (max_tok=${MAX_TOKENS_PER_GPU}) | LLM=${LLM_PATH} | CFG=${VEOMNI_CFG} | STAGE=${STAGE}"
mkdir -p "${OUT_ROOT}"

run_t0() {
  local lt_dir="${DATA_ROOT}/libritts_r"
  local t0_data_args=()
  # Auto-index freshly extracted LibriTTS-R directories into manifest_*.jsonl if not yet built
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
    echo ">>> [VeOmni-B Step T0] Native-24kHz LibriTTS-R 585h Shared Backbone (${T0_EPOCHS:-2} Epochs) ..."
    t0_data_args=(
      --train-splits ""
      --train-manifest "${lt_dir}/manifest_train-clean-100.jsonl,${lt_dir}/manifest_train-clean-360.jsonl,${lt_dir}/manifest_train-other-500.jsonl"
    )
  else
    echo ">>> [VeOmni-B Step T0] LibriSpeech-960h vocos24k_43ms Shared Backbone (${T0_EPOCHS:-2} Epochs) ..."
    t0_data_args=(--train-splits "train-clean-100,train-clean-360,train-other-500")
  fi
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    --veomni-config "${VEOMNI_CFG}" \
    --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
    --vocos-dir "${VOCOS_DIR}" --audio-preset vocos24k_43ms \
    --musan-split-mode disjoint \
    --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}" \
    "${t0_data_args[@]}" \
    --aux-mode none --epochs "${T0_EPOCHS:-2}" --p-noise 0.0 --skip-final-test \
    --batch-size 16 --grad-accum 1 --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}" \
    --eval-batch-size 32 --lr-proj 8e-4 --lr-lora 2e-4 --num-workers "${NUM_WORKERS}" \
    --dev-max-samples 800 --dev-other-max-samples 0 \
    --out-dir "${OUT_ROOT}/t0_vocos585h_asr"
}

TTS_COMMON=(
  --veomni-config "${VEOMNI_CFG}"
  --model-path "${LLM_PATH}"
  --data-root "${DATA_ROOT}/libritts_r"
  --train-splits train-clean-100,train-clean-360,train-other-500
  --vocos-dir "${VOCOS_DIR}"
  --whisper-dir "${WHISPER_DIR}"
  --head-type melle --patch-frames 4 --sys-proj-type mlp2
  --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}"
  --prompt-order melle_icl --stop-tail-ticks 2
  --lambda-asr 0.25 --enable-ctc --ctc-upsample 2 --lambda-ctc 0.25
  --init-asr-lora-ckpt "${OUT_ROOT}/t0_vocos585h_asr/best_inference.pt"
  --epochs "${TTS_EPOCHS:-6}" --batch-size "${BATCH_SIZE}" --grad-accum "${GRAD_ACCUM}"
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
  --lr-head 4e-4 --lr-lora 1.5e-4 --num-workers "${NUM_WORKERS}"
  --eval-samples "${EVAL_SAMPLES:-80}" --final-eval-samples "${FINAL_EVAL_SAMPLES:-250}"
  --eval-every-epochs "${EVAL_EVERY_EPOCHS:-1}" --eval-every-steps "${EVAL_EVERY_STEPS:-1500}"
)

run_t1() {
  echo ">>> [VeOmni-B Step T1] Scaled 585h MELLE Baseline (Raw BPE + Full AR, No JEPA) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_tts.py \
    "${TTS_COMMON[@]}" \
    --ar-input-mode full \
    --out-dir "${OUT_ROOT}/t1_585h_melle_bpe"
}

run_t2() {
  echo ">>> [VeOmni-B Step T2] Scaled 585h Anti-Drift Baseline (G2P + Haar-Coarse + SchedSamp, No JEPA) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_tts.py \
    "${TTS_COMMON[@]}" \
    --use-g2p --ar-input-mode haar_coarse --sched-samp-prob 0.25 --sched-samp-start-frac 0.15 \
    --out-dir "${OUT_ROOT}/t2_585h_antidrift_nojepa"
}

run_t3() {
  echo ">>> [VeOmni-B Step T3 ★] Scaled 585h Anti-Drift + Clean-Target Causal Mid-JEPA + 80% Exit ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_tts.py \
    "${TTS_COMMON[@]}" \
    --use-g2p --ar-input-mode haar_coarse --sched-samp-prob 0.25 --sched-samp-start-frac 0.15 \
    --enable-jepa --jepa-predictor-mode mid_linear --jepa-horizons 0,1,2,4,8 \
    --jepa-ema-decay 0.998 --lambda-jepa 0.20 --jepa-warmup-steps 400 \
    --jepa-decay-start-frac 0.55 --jepa-exit-frac 0.80 \
    --out-dir "${OUT_ROOT}/t3_585h_antidrift_midjepa"
}

run_diag() {
  echo ">>> [VeOmni-B Step T-Diag] 4D Zero-Cost TTS Diagnostics on T2 vs T3 ..."
  for arm in t2_585h_antidrift_nojepa t3_585h_antidrift_midjepa; do
    if [[ -f "${OUT_ROOT}/${arm}/best_tts.pt" ]]; then
      CUDA_VISIBLE_DEVICES="${GPUS}" python3 scripts/eval_p0_2_diagnostics.py \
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

echo "[VeOmni-TTS585h DONE] Results saved under ${OUT_ROOT}"
