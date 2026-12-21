#!/usr/bin/env bash
# Resumable parallel downloader & zero-copy manifest builder for Large-Scale Dual-Track Experiments:
#   1. LibriSpeech-960h (train-clean-100, train-clean-360, train-other-500, dev-clean, dev-other, test-clean, test-other)
#   2. MUSAN noise corpus (partitioned automatically into disjoint train 85% / eval 15% pools)
#   3. Libri-Light unlabeled speech (`small` 577h and/or `medium` 5,193h -> zero-copy 4-16s VAD seek JSONL)
#   4. LibriTTS-R full 585h (train_clean_100, train_clean_360, train_other_500, dev_clean, test_clean)
#
# Usage:
#   DATA_ROOT=/data/jepa_large ENABLE_LIBRILIGHT_MEDIUM=1 bash scripts/download_large_scale_datasets.sh

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/jepa_duplex_data}"
JOBS="${JOBS:-6}"
ENABLE_LIBRISPEECH_960="${ENABLE_LIBRISPEECH_960:-1}"
ENABLE_MUSAN="${ENABLE_MUSAN:-1}"
ENABLE_LIBRILIGHT_SMALL="${ENABLE_LIBRILIGHT_SMALL:-1}"
ENABLE_LIBRILIGHT_MEDIUM="${ENABLE_LIBRILIGHT_MEDIUM:-1}"
ENABLE_LIBRITTS_R_585="${ENABLE_LIBRITTS_R_585:-1}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${DATA_ROOT}/_archives" "${DATA_ROOT}/manifests" "${DATA_ROOT}/librispeech" "${DATA_ROOT}/libritts_r" "${DATA_ROOT}/libri_light"

fetch_url() {
  local url="$1"
  local dst="$2"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -c -x 8 -s 8 -d "$(dirname "$dst")" -o "$(basename "$dst")" "$url"
  else
    wget -c -O "$dst" "$url"
  fi
}

fetch_and_extract() {
  local url="$1"
  local target_dir="$2"
  local marker="$3"
  local fname
  fname="$(basename "$url")"
  local arc="${DATA_ROOT}/_archives/${fname}"
  if [[ -e "${target_dir}/${marker}" ]]; then
    echo "[SKIP] ${target_dir}/${marker} already extracted."
    return 0
  fi
  echo "[DOWNLOAD] ${url} -> ${arc}"
  fetch_url "$url" "$arc"
  echo "[EXTRACT] ${arc} -> ${target_dir}"
  case "$fname" in
    *.tar.gz|*.tgz) tar -xzf "$arc" -C "$target_dir" ;;
    *.tar)          tar -xf "$arc" -C "$target_dir" ;;
    *)              echo "Unknown archive format: $fname" >&2; return 1 ;;
  esac
}

export -f fetch_url fetch_and_extract
export DATA_ROOT

TASKS_FILE="$(mktemp)"
trap 'rm -f "$TASKS_FILE"' EXIT

if [[ "$ENABLE_LIBRISPEECH_960" == "1" ]]; then
  for sp in train-clean-100 train-clean-360 train-other-500 dev-clean dev-other test-clean test-other; do
    echo "https://www.openslr.org/resources/12/${sp}.tar.gz|${DATA_ROOT}/librispeech|LibriSpeech/${sp}" >> "$TASKS_FILE"
  done
fi

if [[ "$ENABLE_MUSAN" == "1" ]]; then
  echo "https://www.openslr.org/resources/17/musan.tar.gz|${DATA_ROOT}|musan/noise" >> "$TASKS_FILE"
fi

if [[ "$ENABLE_LIBRILIGHT_SMALL" == "1" ]]; then
  echo "https://dl.fbaipublicfiles.com/librilight/data/small.tar|${DATA_ROOT}/libri_light|small" >> "$TASKS_FILE"
fi

if [[ "$ENABLE_LIBRILIGHT_MEDIUM" == "1" ]]; then
  echo "https://dl.fbaipublicfiles.com/librilight/data/medium.tar|${DATA_ROOT}/libri_light|medium" >> "$TASKS_FILE"
fi

if [[ "$ENABLE_LIBRITTS_R_585" == "1" ]]; then
  for sp in train_clean_100 train_clean_360 train_other_500 dev_clean test_clean; do
    split_dash="${sp//_/-}"
    echo "https://www.openslr.org/resources/141/${sp}.tar.gz|${DATA_ROOT}/libritts_r|LibriTTS_R/${split_dash}" >> "$TASKS_FILE"
  done
fi

echo "[INFO] Running $(wc -l < "$TASKS_FILE") dataset download+extract tasks with JOBS=${JOBS} into ${DATA_ROOT}..."
cat "$TASKS_FILE" | xargs -P "${JOBS}" -I {} bash -c '
  IFS="|" read -r url tgt mrk <<< "{}"
  fetch_and_extract "$url" "$tgt" "$mrk"
'

if [[ -d "${DATA_ROOT}/libri_light/small" ]]; then
  python3 "${REPO_ROOT}/scripts/build_large_scale_manifests.py" \
    --mode librilight \
    --input-root "${DATA_ROOT}/libri_light/small" \
    --out-jsonl "${DATA_ROOT}/manifests/librilight_small_unlab.jsonl" \
    --min-sec 4.0 --target-sec 12.0 --max-sec 16.0
fi

if [[ -d "${DATA_ROOT}/libri_light/medium" ]]; then
  python3 "${REPO_ROOT}/scripts/build_large_scale_manifests.py" \
    --mode librilight \
    --input-root "${DATA_ROOT}/libri_light/medium" \
    --out-jsonl "${DATA_ROOT}/manifests/librilight_medium_unlab.jsonl" \
    --min-sec 4.0 --target-sec 12.0 --max-sec 16.0
fi

echo "[DONE] All requested datasets & zero-copy manifests are ready under ${DATA_ROOT}!"
