#!/usr/bin/env bash
# ==============================================================================
# 8 × H200 / 4 × H200 离线全集 `test-clean (4–10s)` (N = 1,792) 一键评测脚本
# 无需重训，直接读取已训好的 `best_tts.pt`，5~8 分钟一次性测出：
#   1. 标准区间 (4–10s) Whisper-large-v3 WER ↓  (对标 VALL-E / MELLE / Mel-LLM 表 VII)
#   2. UTMOS 语音自然度得分 (1~5 分 ↑)           (对标 Mel-LLM 表 VII)
#   3. SIM-o / SIM-r 说话人音色相似度 ↑          (若上传了 wavlm-base-plus-sv 则自动测；未传自动跳过)
#
# 【离线大服务器准备（放到 ${MODEL_ROOT}/ 目录下即可自动识别）】：
#   1. UTMOS 轻量源码包解压目录：${MODEL_ROOT}/SpeechMOS-1.2.0
#      下载：https://github.com/tarepan/SpeechMOS/archive/refs/tags/v1.2.0.zip
#   2. UTMOS 权重单文件（~380MB）：${MODEL_ROOT}/utmos22_strong_step7459_v1.pt
#      下载：https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt
#   3. (可选) WavLM 声纹模型目录：${MODEL_ROOT}/wavlm-base-plus-sv
#      HuggingFace 仓库：https://huggingface.co/microsoft/wavlm-base-plus-sv
#
# 用法（默认 8 卡并行，自动扫描 585h 与 100h 已存在的 T2 / T3 best_tts.pt）：
#   GPUS=0,1,2,3,4,5,6,7 DATA_ROOT=/data/jepa_duplex_data MODEL_ROOT=/data/models \
#     bash scripts/exp_h200_eval_full1792_utmos.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NPROC="${NPROC:-${#_GPU_ARR[@]}}"
MASTER_PORT="${MASTER_PORT:-29648}"

DATA_ROOT="${DATA_ROOT:-/data/jepa_duplex_data}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
if [[ -z "${LLM_PATH:-}" ]]; then
  if [[ -d "${MODEL_ROOT}/Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder" ]]; then
    LLM_PATH="${MODEL_ROOT}/Qwen3-Omni-30B-A3B-Instruct-Thinker-NoEncoder"
  else
    LLM_PATH="${MODEL_ROOT}/Qwen3-Omni-30B-A3B-Thinker-NoEncoder"
  fi
fi

VOCOS_DIR="${VOCOS_DIR:-${DATA_ROOT}/vocos_24khz}"
WHISPER_DIR="${WHISPER_DIR:-${MODEL_ROOT}/whisper-large-v3}"
if [[ "${NPROC}" -ge 8 && -f "${REPO_ROOT}/configs/veomni/h200_8gpu_qwen3_omni_30b_tts.yaml" ]]; then
  VEOMNI_CFG="${VEOMNI_CFG:-${REPO_ROOT}/configs/veomni/h200_8gpu_qwen3_omni_30b_tts.yaml}"
else
  VEOMNI_CFG="${VEOMNI_CFG:-${REPO_ROOT}/configs/veomni/h200_4gpu_qwen3_omni_30b_tts.yaml}"
fi

# Auto-detect offline SpeechMOS repo & utmos22_strong_step7459_v1.pt under ${MODEL_ROOT} or ${DATA_ROOT}
UTMOS_REPO_DIR="${UTMOS_REPO_DIR:-}"
if [[ -z "${UTMOS_REPO_DIR}" ]]; then
  for cand in "${MODEL_ROOT}/SpeechMOS-1.2.0" "${MODEL_ROOT}/SpeechMOS" "${DATA_ROOT}/SpeechMOS-1.2.0"; do
    if [[ -f "${cand}/hubconf.py" ]]; then
      UTMOS_REPO_DIR="${cand}"
      break
    fi
  done
fi

UTMOS_CKPT="${UTMOS_CKPT:-}"
if [[ -z "${UTMOS_CKPT}" ]]; then
  for cand in \
    "${MODEL_ROOT}/utmos22_strong_step7459_v1.pt" \
    "${UTMOS_REPO_DIR}/utmos22_strong_step7459_v1.pt" \
    "${DATA_ROOT}/utmos22_strong_step7459_v1.pt"; do
    if [[ -f "${cand}" ]]; then
      UTMOS_CKPT="${cand}"
      break
    fi
  done
fi

WAVLM_SV_DIR="${WAVLM_SV_DIR:-}"
if [[ -z "${WAVLM_SV_DIR}" ]]; then
  for cand in "${MODEL_ROOT}/wavlm-base-plus-sv" "${MODEL_ROOT}/models--microsoft--wavlm-base-plus-sv"; do
    if [[ -d "${cand}" ]]; then
      WAVLM_SV_DIR="${cand}"
      break
    fi
  done
fi

# Auto-collect all finished T2 / T3 checkpoints (585h & 100h) unless CKPTS is explicitly passed
if [[ -z "${CKPTS:-}" ]]; then
  CKPT_LIST=()
  for pair in \
    "T3_lh50kh_midjepa:${REPO_ROOT}/runs/b_veomni_omni30b_libriheavy50kh/t3_lh50kh_antidrift_midjepa/best_tts.pt" \
    "T2_lh50kh_nojepa:${REPO_ROOT}/runs/b_veomni_omni30b_libriheavy50kh/t2_lh50kh_antidrift_nojepa/best_tts.pt" \
    "T3_585h_midjepa:${REPO_ROOT}/runs/b_veomni_omni30b_tts585h/t3_585h_antidrift_midjepa/best_tts.pt" \
    "T2_585h_nojepa:${REPO_ROOT}/runs/b_veomni_omni30b_tts585h/t2_585h_antidrift_nojepa/best_tts.pt" \
    "T3_100h_midjepa:${REPO_ROOT}/runs/b_veomni_omni30b_tts100h_pilot/t3_100h_antidrift_midjepa/best_tts.pt" \
    "T2_100h_nojepa:${REPO_ROOT}/runs/b_veomni_omni30b_tts100h_pilot/t2_100h_antidrift_nojepa/best_tts.pt"; do
    tag="${pair%%:*}"
    cp="${pair#*:}"
    if [[ -f "${cp}" ]]; then
      CKPT_LIST+=("${tag}=${cp}")
    fi
  done
  IFS=',' eval 'CKPTS="${CKPT_LIST[*]}"'
fi

if [[ -z "${CKPTS}" ]]; then
  echo "[ERROR] No best_tts.pt found automatically. Pass CKPTS='T3=/path/to/t3/best_tts.pt,T2=/path/to/t2/best_tts.pt'" >&2
  exit 1
fi

OUT_JSON="${OUT_JSON:-${REPO_ROOT}/runs/full_test_clean_1792_utmos_summary.json}"
STOP_THRESHOLDS="${STOP_THRESHOLDS:-0.5}"

PY_PATH="${REPO_ROOT}/src"
[[ -d "${REPO_ROOT}/.pydeps" ]] && PY_PATH="${PY_PATH}:${REPO_ROOT}/.pydeps"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PY_PATH}:${PYTHONPATH:-}"

echo "[Eval-Full1792] GPUS=${GPUS} (NPROC=${NPROC})"
echo "  LLM_PATH       = ${LLM_PATH}"
echo "  UTMOS_REPO_DIR = ${UTMOS_REPO_DIR:-<not found, skip UTMOS>}"
echo "  UTMOS_CKPT     = ${UTMOS_CKPT:-<not found, skip UTMOS>}"
echo "  WAVLM_SV_DIR   = ${WAVLM_SV_DIR:-<not found, skip SIM>}"
echo "  CKPTS          = ${CKPTS}"
echo "  OUT_JSON       = ${OUT_JSON}"

torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" scripts/eval_full_test_clean_1792.py \
  --veomni-config "${VEOMNI_CFG}" \
  --model-path "${LLM_PATH}" \
  --data-root "${DATA_ROOT}/libritts_r" \
  --vocos-dir "${VOCOS_DIR}" \
  --whisper-dir "${WHISPER_DIR}" \
  --utmos-repo-dir "${UTMOS_REPO_DIR}" \
  --utmos-ckpt "${UTMOS_CKPT}" \
  --wavlm-sv-dir "${WAVLM_SV_DIR}" \
  --stop-thresholds "${STOP_THRESHOLDS}" \
  --ckpts "${CKPTS}" \
  --out-json "${OUT_JSON}"
