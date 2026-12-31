#!/usr/bin/env bash
# ==============================================================================
# Libriheavy 50,000h (`5whour`) 大型服务器专用下载与零拷贝索引构建脚本
# （注意：仅在拥有 >= 3.5 TB 磁盘空间的大型服务器上按需执行！不会默认自动运行）
#
# 数据构成：
#   1. 音频源（Meta Libri-Light 原始 16kHz 长章节 FLAC，零重复拷贝）：
#      - large.tar  (~3.05 TB, 51,934 h)  [默认开启 DOWNLOAD_LARGE=1]
#      - medium.tar (~321 GB,   5,193 h)  [可选开启 DOWNLOAD_MEDIUM=1]
#      - small.tar  (~35 GB,      577 h)  [可选开启 DOWNLOAD_SMALL=1]
#   2. 官方带标点大小写对齐标注（Xiaomi k2-fsa / pkufool/libriheavy Lhotse Cuts）：
#      - libriheavy_cuts_{small,medium,large,dev,test_clean,test_other}.jsonl.gz (~2.6 GB)
#
# 用法（在大型服务器上运行）：
#   # 仅下载 50,000h large 子集 + 官方标注并生成零拷贝 JSONL 与 <300MB 二进制 .idx.npz 索引：
#   DATA_ROOT=/data/jepa_duplex_data JOBS=8 bash scripts/download_libriheavy_50kh.sh
#
#   # 若国内服务器连接 HuggingFace 较慢，可开启镜像源：
#   HF_ENDPOINT=https://hf-mirror.com DATA_ROOT=/data/jepa_duplex_data bash scripts/download_libriheavy_50kh.sh
#
#   # 若大型服务器上已有解压好的 Libri-Light 音频目录，仅需下载 2.6GB 标注并构建索引：
#   SKIP_AUDIO_DOWNLOAD=1 LIBRILIGHT_ROOT=/path/to/libri_light DATA_ROOT=/data/jepa_duplex_data \
#     bash scripts/download_libriheavy_50kh.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

DATA_ROOT="${DATA_ROOT:-/data/jepa_duplex_data}"
LIBRILIGHT_ROOT="${LIBRILIGHT_ROOT:-${DATA_ROOT}/libri_light}"
LH_CUTS_DIR="${LH_CUTS_DIR:-${DATA_ROOT}/libriheavy_cuts}"
MANIFEST_DIR="${MANIFEST_DIR:-${DATA_ROOT}/manifests}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${DATA_ROOT}/_archives}"

HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
JOBS="${JOBS:-8}"
SKIP_AUDIO_DOWNLOAD="${SKIP_AUDIO_DOWNLOAD:-0}"
DOWNLOAD_SMALL="${DOWNLOAD_SMALL:-0}"
DOWNLOAD_MEDIUM="${DOWNLOAD_MEDIUM:-0}"
DOWNLOAD_LARGE="${DOWNLOAD_LARGE:-1}"
T0_HOURS="${T0_HOURS:-1000}"

mkdir -p "${LIBRILIGHT_ROOT}" "${LH_CUTS_DIR}" "${MANIFEST_DIR}" "${ARCHIVE_DIR}"

fetch_file() {
  local url="$1"
  local dst="$2"
  if [[ -f "${dst}" && -s "${dst}" ]]; then
    echo "[SKIP] Exists: ${dst}"
    return 0
  fi
  echo "[FETCH] ${url} -> ${dst}"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -c -x "${JOBS}" -s "${JOBS}" -k 4M --dir="$(dirname "${dst}")" --out="$(basename "${dst}")" "${url}"
  else
    wget -c -O "${dst}" "${url}"
  fi
}

# 1. 下载官方 k2-fsa / pkufool/libriheavy Lhotse Cuts 标注文件 (~2.6 GB)
CUT_SPLITS=("dev" "test_clean" "test_other")
[[ "${DOWNLOAD_SMALL}" == "1" ]]  && CUT_SPLITS+=("small")
[[ "${DOWNLOAD_MEDIUM}" == "1" ]] && CUT_SPLITS+=("medium")
[[ "${DOWNLOAD_LARGE}" == "1" ]]  && CUT_SPLITS+=("large")

for sp in "${CUT_SPLITS[@]}"; do
  fname="libriheavy_cuts_${sp}.jsonl.gz"
  fetch_file "${HF_ENDPOINT}/datasets/pkufool/libriheavy/resolve/main/${fname}" "${LH_CUTS_DIR}/${fname}"
done

# 2. 按需下载并解压 Meta Libri-Light 原始音频包
if [[ "${SKIP_AUDIO_DOWNLOAD}" != "1" ]]; then
  LL_SPLITS=()
  [[ "${DOWNLOAD_SMALL}" == "1" ]]  && LL_SPLITS+=("small")
  [[ "${DOWNLOAD_MEDIUM}" == "1" ]] && LL_SPLITS+=("medium")
  [[ "${DOWNLOAD_LARGE}" == "1" ]]  && LL_SPLITS+=("large")

  for sp in "${LL_SPLITS[@]}"; do
    if [[ -d "${LIBRILIGHT_ROOT}/${sp}" ]]; then
      echo "[SKIP] Extracted audio directory exists: ${LIBRILIGHT_ROOT}/${sp}"
    else
      tar_dst="${ARCHIVE_DIR}/librilight_${sp}.tar"
      fetch_file "https://dl.fbaipublicfiles.com/librilight/data/${sp}.tar" "${tar_dst}"
      echo "[EXTRACT] ${tar_dst} -> ${LIBRILIGHT_ROOT}/ ..."
      tar -xf "${tar_dst}" -C "${LIBRILIGHT_ROOT}"
    fi
  done
fi

# 3. 单趟流式构建零拷贝 TTS JSONL + <300MB 二进制 CSR 索引 (.idx.npz) + 1000h T0 热启动子集
TRAIN_CUTS=()
[[ -f "${LH_CUTS_DIR}/libriheavy_cuts_small.jsonl.gz" && "${DOWNLOAD_SMALL}" == "1" ]]   && TRAIN_CUTS+=("${LH_CUTS_DIR}/libriheavy_cuts_small.jsonl.gz")
[[ -f "${LH_CUTS_DIR}/libriheavy_cuts_medium.jsonl.gz" && "${DOWNLOAD_MEDIUM}" == "1" ]] && TRAIN_CUTS+=("${LH_CUTS_DIR}/libriheavy_cuts_medium.jsonl.gz")
[[ -f "${LH_CUTS_DIR}/libriheavy_cuts_large.jsonl.gz" && "${DOWNLOAD_LARGE}" == "1" ]]   && TRAIN_CUTS+=("${LH_CUTS_DIR}/libriheavy_cuts_large.jsonl.gz")

if [[ ${#TRAIN_CUTS[@]} -gt 0 ]]; then
  CUTS_CSV="$(IFS=','; echo "${TRAIN_CUTS[*]}")"
  PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}" python3 scripts/prepare_libriheavy_50kh.py \
    --mode lhotse_cuts \
    --cuts-jsonl "${CUTS_CSV}" \
    --librilight-root "${LIBRILIGHT_ROOT}" \
    --out-jsonl "${MANIFEST_DIR}/libriheavy_50kh_tts.jsonl" \
    --out-t0-jsonl "${MANIFEST_DIR}/libriheavy_t0_warmup_${T0_HOURS}h.jsonl" \
    --t0-hours "${T0_HOURS}"
fi

echo "[Libriheavy 50,000h READY] Manifest & CSR index saved under: ${MANIFEST_DIR}/libriheavy_50kh_tts.jsonl(.idx.npz)"
