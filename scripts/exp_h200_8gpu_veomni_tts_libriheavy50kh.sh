#!/usr/bin/env bash
# ==============================================================================
# VeOmni 加速版 · Libriheavy 50,000h (`5whour`) 零拷贝超大规模 TTS 一键训练脚本（单节点 8 × H200）
# 主干默认：Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder
#
# 核心特性：
#   1. 零拷贝局部 FLAC 寻址 + `<300 MB` 二进制 CSR 索引（`IndexedJSONLTTSDataset`，彻底杜绝 1350 万条样本爆内存）
#   2. 无放回虚拟 Epoch 分片（默认 `MAX_HOURS_PER_EPOCH=2500`，`TTS_EPOCHS=20` 轮恰好 100% 遍历完 `50,000h`，
#      每 2,500h 自动验证落盘，每 500 步原子更新 `last_tts.pt` + `train_progress.json`，支持 `--auto-resume` 自动续训）
#   3. 可直接复用已有 585h `T0` 热启动权重（通过 `T0_CKPT=/path/to/best_inference.pt` 指定），
#      或自动在 `libriheavy_t0_warmup_1000h.jsonl` 上快速预热 1 轮 `T0`
#
# 用法示例（单节点 8 × H200）：
#   # 0. （首次运行）从已下载的 Libri-Light + libriheavy_cuts_large.jsonl.gz 生成零拷贝清单与 .idx.npz：
#   STAGE=prep DATA_ROOT=/data/jepa_duplex_data bash scripts/exp_h200_8gpu_veomni_tts_libriheavy50kh.sh
#
#   # 1. 一键串跑 T0 -> T2 (无 JEPA) -> T3★ (Mid-JEPA + 80% 余弦退出) -> N=1792 全集评测：
#   GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models \
#     bash scripts/exp_h200_8gpu_veomni_tts_libriheavy50kh.sh
#
#   # 2. 若直接复用之前跑好的 585h T0 权重，单独启动 50,000h T3★（支持任务超时重提自动断点续训）：
#   STAGE=t3 T0_CKPT=/path/to/t0_vocos585h_asr/best_inference.pt \
#     GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models \
#     bash scripts/exp_h200_8gpu_veomni_tts_libriheavy50kh.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NPROC="${NPROC:-${#_GPU_ARR[@]}}"
MASTER_PORT="${MASTER_PORT:-29623}"
STAGE="${STAGE:-all}"  # prep | t0 | t2 | t3 | eval1792 | all

DATA_ROOT="${DATA_ROOT:-/data/jepa_duplex_data}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
LIBRILIGHT_ROOT="${LIBRILIGHT_ROOT:-${DATA_ROOT}/libri_light}"
LH_CUTS_JSONL="${LH_CUTS_JSONL:-${DATA_ROOT}/libriheavy_cuts/libriheavy_cuts_large.jsonl.gz}"
LH_MANIFEST="${LH_MANIFEST:-${DATA_ROOT}/manifests/libriheavy_50kh_tts.jsonl}"
LH_T0_MANIFEST="${LH_T0_MANIFEST:-${DATA_ROOT}/manifests/libriheavy_t0_warmup_1000h.jsonl}"
LIBRITTS_EVAL_ROOT="${LIBRITTS_EVAL_ROOT:-${DATA_ROOT}/libritts_r}"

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
UTMOS_REPO_DIR="${UTMOS_REPO_DIR:-${MODEL_ROOT}/utmos_offline/SpeechMOS-1.2.0}"
UTMOS_CKPT="${UTMOS_CKPT:-${MODEL_ROOT}/utmos_offline/utmos22_strong_step7459_v1.pt}"
WAVLM_SV_DIR="${WAVLM_SV_DIR:-${MODEL_ROOT}/wavlm-base-plus-sv}"

OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/b_veomni_omni30b_libriheavy50kh}"
VEOMNI_CFG="${VEOMNI_CFG:-${REPO_ROOT}/configs/veomni/h200_8gpu_qwen3_omni_30b_tts.yaml}"
VEOMNI_SRC="${VEOMNI_SRC:-}"

BATCH_SIZE="${BATCH_SIZE:-12}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-3200}"
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-256}"
NUM_WORKERS="${NUM_WORKERS:-6}"

# 20 virtual epochs x 2,500h/epoch = 100% non-overlapping coverage of 50,000h!
MAX_HOURS_PER_EPOCH="${MAX_HOURS_PER_EPOCH:-2500}"
TTS_EPOCHS="${TTS_EPOCHS:-20}"
EVAL_EVERY_STEPS="${EVAL_EVERY_STEPS:-2500}"
MVN_PATH="${MVN_PATH:-${OUT_ROOT}/mvn_libriheavy_vocos100.npz}"
T0_CKPT="${T0_CKPT:-${OUT_ROOT}/t0_vocos_lh1000h_asr/best_inference.pt}"

PY_PATH="${REPO_ROOT}/src"
[[ -d "${REPO_ROOT}/.pydeps" ]] && PY_PATH="${PY_PATH}:${REPO_ROOT}/.pydeps"
[[ -n "${VEOMNI_SRC}" && -d "${VEOMNI_SRC}" ]] && PY_PATH="${VEOMNI_SRC}:${PY_PATH}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PY_PATH}:${PYTHONPATH:-}"

echo "[VeOmni-Libriheavy50kh] GPUS=${GPUS} (NPROC=${NPROC}) | bsz=${BATCH_SIZE}x${GRAD_ACCUM} | virtual_ep=${MAX_HOURS_PER_EPOCH}h x ${TTS_EPOCHS} | STAGE=${STAGE}"
mkdir -p "${OUT_ROOT}"

run_prep() {
  echo ">>> [Step Prep] Building Zero-Copy Libriheavy 50,000h JSONL + Binary CSR Index (.idx.npz) ..."
  python3 scripts/prepare_libriheavy_50kh.py \
    --mode lhotse_cuts \
    --cuts-jsonl "${LH_CUTS_JSONL}" \
    --librilight-root "${LIBRILIGHT_ROOT}" \
    --out-jsonl "${LH_MANIFEST}" \
    --out-t0-jsonl "${LH_T0_MANIFEST}" \
    --t0-hours "${T0_HOURS:-1000}"
}

run_t0() {
  if [[ -f "${T0_CKPT}" ]]; then
    echo ">>> [Step T0] Reusing existing T0 ASR warm-start checkpoint: ${T0_CKPT}"
    return 0
  fi
  if [[ ! -f "${LH_T0_MANIFEST}" ]]; then
    echo "[Step T0] ${LH_T0_MANIFEST} not found; running Step Prep first ..."
    run_prep
  fi
  echo ">>> [Step T0] Native-24kHz Vocos pf=4 Libriheavy 1,000h Shared Backbone Warmup (${T0_EPOCHS:-1} Epoch) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_asr.py \
    --veomni-config "${VEOMNI_CFG}" \
    --model-path "${LLM_PATH}" --data-root "${DATA_ROOT}" \
    --vocos-dir "${VOCOS_DIR}" --mvn-path "${MVN_PATH}" --audio-preset vocos24k_43ms \
    --musan-split-mode disjoint --grad-checkpointing \
    --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}" \
    --train-splits "" --train-manifest "${LH_T0_MANIFEST}" \
    --aux-mode none --epochs "${T0_EPOCHS:-1}" --p-noise 0.0 --skip-final-test \
    --batch-size 16 --grad-accum 1 --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}" \
    --eval-batch-size 32 --lr-proj 8e-4 --lr-lora 2e-4 --num-workers "${NUM_WORKERS}" \
    --dev-max-samples 800 --dev-other-max-samples 0 \
    --out-dir "${OUT_ROOT}/t0_vocos_lh1000h_asr"
}

TTS_LH_COMMON=(
  --veomni-config "${VEOMNI_CFG}"
  --model-path "${LLM_PATH}"
  --data-root "${LIBRITTS_EVAL_ROOT}"
  --train-splits ""
  --train-manifest "${LH_MANIFEST}"
  --mvn-path "${MVN_PATH}"
  --max-hours-per-epoch "${MAX_HOURS_PER_EPOCH}"
  --vocos-dir "${VOCOS_DIR}"
  --whisper-dir "${WHISPER_DIR}"
  --head-type melle --patch-frames 4 --sys-proj-type mlp2
  --lora-rank "${LORA_RANK}" --lora-alpha "${LORA_ALPHA}"
  --grad-checkpointing
  --prompt-order melle_icl --stop-tail-ticks 2
  --lambda-asr 0.25 --enable-ctc --ctc-upsample 2 --lambda-ctc 0.25
  --init-asr-lora-ckpt "${T0_CKPT}"
  --auto-resume
  --epochs "${TTS_EPOCHS}" --batch-size "${BATCH_SIZE}" --grad-accum "${GRAD_ACCUM}"
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
  --lr-head 4e-4 --lr-lora 1.5e-4 --num-workers "${NUM_WORKERS}"
  --eval-samples "${EVAL_SAMPLES:-80}" --final-eval-samples "${FINAL_EVAL_SAMPLES:-250}"
  --eval-every-epochs 1 --eval-every-steps "${EVAL_EVERY_STEPS}"
)

run_t2() {
  if [[ ! -f "${LH_MANIFEST}" ]]; then
    run_prep
  fi
  echo ">>> [Step T2] Libriheavy 50,000h Anti-Drift Baseline (G2P + Haar-Coarse + 25% SchedSamp, No JEPA) ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_tts.py \
    "${TTS_LH_COMMON[@]}" \
    --use-g2p --ar-input-mode haar_coarse --sched-samp-prob 0.25 --sched-samp-start-frac 0.10 \
    --out-dir "${OUT_ROOT}/t2_lh50kh_antidrift_nojepa"
}

run_t3() {
  if [[ ! -f "${LH_MANIFEST}" ]]; then
    run_prep
  fi
  echo ">>> [Step T3 ★] Libriheavy 50,000h Anti-Drift + Clean-Target Causal Mid-JEPA + 80% Exit ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/train_veomni_tts.py \
    "${TTS_LH_COMMON[@]}" \
    --use-g2p --ar-input-mode haar_coarse --sched-samp-prob 0.25 --sched-samp-start-frac 0.10 \
    --enable-jepa --jepa-predictor-mode mid_linear --jepa-horizons 0,1,2,4,8 \
    --jepa-ema-decay 0.998 --lambda-jepa 0.20 --jepa-warmup-steps 800 \
    --jepa-decay-start-frac 0.55 --jepa-exit-frac 0.80 \
    --out-dir "${OUT_ROOT}/t3_lh50kh_antidrift_midjepa"
}

run_eval1792() {
  local ckpt_list=()
  [[ -f "${OUT_ROOT}/t2_lh50kh_antidrift_nojepa/best_tts.pt" ]] && ckpt_list+=("T2_lh50kh_nojepa=${OUT_ROOT}/t2_lh50kh_antidrift_nojepa/best_tts.pt")
  [[ -f "${OUT_ROOT}/t3_lh50kh_antidrift_midjepa/best_tts.pt" ]] && ckpt_list+=("T3_lh50kh_midjepa=${OUT_ROOT}/t3_lh50kh_antidrift_midjepa/best_tts.pt")
  if [[ ${#ckpt_list[@]} -eq 0 ]]; then
    echo "[WARN] No best_tts.pt found under ${OUT_ROOT} for eval1792." >&2
    return 1
  fi
  local ckpt_csv
  ckpt_csv="$(IFS=','; echo "${ckpt_list[*]}")"
  echo ">>> [Step Eval-1792] Full test-clean (4-10s, N=1,792) WER + UTMOS + SIM-o/SIM-r ..."
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/eval_full_test_clean_1792.py \
    --veomni-config "${VEOMNI_CFG}" \
    --model-path "${LLM_PATH}" \
    --data-root "${LIBRITTS_EVAL_ROOT}" \
    --vocos-dir "${VOCOS_DIR}" \
    --whisper-dir "${WHISPER_DIR}" \
    --utmos-repo-dir "${UTMOS_REPO_DIR}" \
    --utmos-ckpt "${UTMOS_CKPT}" \
    --wavlm-sv-dir "${WAVLM_SV_DIR}" \
    --ckpts "${ckpt_csv}" \
    --out-json "${OUT_ROOT}/eval_full_test_clean_1792_lh50kh.json"
}

case "${STAGE}" in
  prep)     run_prep ;;
  t0)       run_t0 ;;
  t2)       run_t2 ;;
  t3)       run_t3 ;;
  eval1792) run_eval1792 ;;
  all)      run_t0; run_t2; run_t3; run_eval1792 ;;
  *)        echo "Unknown STAGE=${STAGE} (expected: prep|t0|t2|t3|eval1792|all)" >&2; exit 1 ;;
esac

echo "[VeOmni-Libriheavy50kh DONE] Outputs saved under ${OUT_ROOT}"
