#!/usr/bin/env bash
# ==============================================================================
# Libri-Light `large.tar` (3.05 TB / 51,934h) 零本地 tar 落盘 · 边下边解边传华为云 OBS 边删脚本
#
# 解决痛点：
#   1. 华为云 OBS 无法在桶内直接解压 `.tar`，且无删除权限或无 6.1 TB 双倍空间；
#   2. 本地机器/容器无需预留 3 TB 磁盘 —— 默认每满 5 GB 音频自动上传 OBS 并立即删空本地缓存，
#      双缓冲流水线（一边上传上一批 5 GB，一边并发下载解压下一批 5 GB），本地峰值占用严格 <= 10 GB！
#   3. 支持 HTTP Range 512 字节级精准断点续传（随时中断/断网重跑，自动从上一批确认进度继续，绝不重下重传）。
#
# 前置准备（任选一种华为云 OBS 认证方式）：
#   方式 A（推荐，华为官方 obsutil 命令行）：
#     wget https://obs-community.obs.cn-north-1.myhuaweicloud.com/obsutil/current/obsutil_linux_amd64.tar.gz
#     tar -xzf obsutil_linux_amd64.tar.gz && chmod +x obsutil_linux_amd64_*/obsutil
#     ./obsutil_linux_amd64_*/obsutil config -i=<你的AK> -k=<你的SK> -e=obs.cn-north-4.myhuaweicloud.com
#
#   方式 B（ModelArts 容器内置 moxing，无需安装 obsutil，脚本会自动识别！）
#
#   方式 C（Python SDK `pip install esdk-obs-python`，设置环境变量 OBS_AK / OBS_SK / OBS_ENDPOINT）
#
# 用法示例：
#   # 1. 全量流式传输 large.tar 到 OBS（本地峰值磁盘 <= 10 GB）：
#   OBS_URI="obs://你的桶名/jepa_duplex_data/libri_light/" \
#     bash scripts/stream_librilight_to_obs.sh
#
#   # 2. 若你的 OBS 剩余总空间不足 3.05 TB（例如只想先传 1,500 GB ≈ 2.5 万小时，且只传 .flac 音频跳过 .json）：
#   OBS_URI="obs://你的桶名/jepa_duplex_data/libri_light/" MAX_GB=1500 ONLY_FLAC=1 \
#     bash scripts/stream_librilight_to_obs.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

TAR_URL="${TAR_URL:-https://dl.fbaipublicfiles.com/librilight/data/large.tar}"
OBS_URI="${OBS_URI:-}"
if [[ -z "${OBS_URI}" ]]; then
  echo "[ERROR] 请通过环境变量指定目标华为云 OBS 路径，例如：" >&2
  echo "  OBS_URI=\"obs://your-bucket/jepa_duplex_data/libri_light/\" bash scripts/stream_librilight_to_obs.sh" >&2
  exit 1
fi

WORK_DIR="${WORK_DIR:-/tmp/librilight_obs_stream}"
CHECKPOINT_FILE="${CHECKPOINT_FILE:-${REPO_ROOT}/runs/librilight_large_obs_checkpoint.json}"
BATCH_GB="${BATCH_GB:-5.0}"
MAX_GB="${MAX_GB:-0}"
DL_THREADS="${DL_THREADS:-8}"
CHUNK_MB="${CHUNK_MB:-16}"
UPLOAD_JOBS="${UPLOAD_JOBS:-16}"
BACKEND="${BACKEND:-auto}"
OBSUTIL_BIN="${OBSUTIL_BIN:-}"
ONLY_FLAC="${ONLY_FLAC:-0}"
NO_PIPELINE="${NO_PIPELINE:-0}"

EXTRA_ARGS=()
[[ -n "${OBSUTIL_BIN}" ]] && EXTRA_ARGS+=(--obsutil-bin "${OBSUTIL_BIN}")
[[ "${ONLY_FLAC}" == "1" ]] && EXTRA_ARGS+=(--only-flac)
[[ "${NO_PIPELINE}" == "1" ]] && EXTRA_ARGS+=(--no-pipeline)

python3 scripts/stream_librilight_to_obs.py \
  --url "${TAR_URL}" \
  --obs-uri "${OBS_URI}" \
  --work-dir "${WORK_DIR}" \
  --checkpoint-file "${CHECKPOINT_FILE}" \
  --batch-gb "${BATCH_GB}" \
  --max-gb "${MAX_GB}" \
  --dl-threads "${DL_THREADS}" \
  --chunk-mb "${CHUNK_MB}" \
  --upload-jobs "${UPLOAD_JOBS}" \
  --backend "${BACKEND}" \
  "${EXTRA_ARGS[@]}"
