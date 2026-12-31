#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Mainline C (GPUs 5..9): Mode-2 Unified Single-Checkpoint Dual-Task Verification
#   Mode 2:
#     1. Wait cleanly for GPUs 5..9 [A2-2v2 ★] 960h ASR (PID 3555308) to finish
#     2. Stage A (`c1_stageA_24k_jepa_asr`):
#          Unified 24kHz 100-bin Vocos Mel (pf=4 -> 400-dim, shared MVN)
#          Two-Stage Decoupled Clean-Target Mid-JEPA (360h unlab noisy+20%mask)
#          -> 100h (16k LibriSpeech + 24k LibriTTS-R) + MUSAN Noisy ASR (`L_CE`)
#     3. Stage B (`c1_stageB_mode2_unified_dualtask`):
#          Mode-2 `--merge-asr-lora-init`:
#            Permanently merge Stage-A `LoRA_ASR` into frozen Qwen2.5-Omni-3B base
#            (`W_1 = W_0 + B_1 A_1`), transfer 100% `2-Layer MLP (400->d)`,
#            attach fresh zero-initialized `LoRA_2`, and jointly train:
#              - Zero-Shot TTS (`T3 ★`: G2P + 3s ICL + Haar + 25% SS + CTC + Mid-JEPA Δ=0,1,2,4,8)
#              - Verbatim English Word-Level `L_ASR` (`--lambda-asr 0.35 --asr-loss-verbatim`,
#                50/50 24kHz LibriTTS-R & noisy/clean 16kHz LibriSpeech replay)
#     4. Stage C (`eval_unified_dual_task.py` + `eval_full_test_clean_1792.py`):
#          Fuse `W_final = W_0 + B_1 A_1 + B_2 A_2` into ONE single merged Transformer
#          (`remaining_peft_lora_params == 0`!) and evaluate BOTH:
#            - Task A (ASR): LibriSpeech test-clean, test-other, SNR 5dB, SNR 0dB, LibriTTS-R 24k
#            - Task B (Zero-Shot TTS): full N=1,792 test-clean (4-10s) WER, UTMOS, SIM-o, SIM-r
#     5. Bonus: Run full N=1,792 UTMOS + SIM + WER evaluation on completed 3B 585h T1/T2/T3-D0/T3★!
# ==============================================================================

REPO="/home/pxieaf/home2/jepa_duplex"
PY="/home/pxieaf/home2/envs/qwen3omni/bin/python3.10"
TORCHRUN="/home/pxieaf/home2/envs/qwen3omni/bin/torchrun"
MODEL="/home/pxieaf/home2/model/Qwen2.5-Omni-3B-Thinker-NoEncoder"
DATA_ROOT="/home/pxieaf/home2/jepa_duplex_data"
VOCOS_DIR="${DATA_ROOT}/vocos_24khz"
SHARED_MVN="${DATA_ROOT}/libritts_r/mvn_libritts_r_vocos100.npz"
WHISPER_DIR="/home/pxieaf/home2/hf_cache/hub/models--openai--whisper-large-v3/snapshots"
WAVLM_DIR="/home/pxieaf/home2/hf_cache/hub/models--microsoft--wavlm-base-plus-sv"
UTMOS_REPO="/home/pxieaf/home2/hf_cache/utmos/SpeechMOS-1.2.0"
UTMOS_CKPT="/home/pxieaf/home2/hf_cache/utmos/utmos22_strong_step7459_v1.pt"

OUT_C="${REPO}/runs/c_omni3b_unified_dualtask_5gpu"
OUT_B="${REPO}/runs/b_omni3b_tts585h_10gpu"
mkdir -p "${OUT_C}"

export CUDA_VISIBLE_DEVICES=5,6,7,8,9
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO}/src:${REPO}/.pydeps:${PYTHONPATH:-}"

WAIT_PID="${1:-3555308}"
if [ -n "${WAIT_PID}" ] && kill -0 "${WAIT_PID}" 2>/dev/null; then
  echo "[Chain-Watcher C] Waiting for GPUs 5..9 960h ASR job (PID ${WAIT_PID}) to finish cleanly ..."
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 30
  done
  echo "[Chain-Watcher C] 960h ASR job finished! Waiting 10s for its EXIT trap before releasing GPUs 5..9 hold locks ..."
  sleep 10
fi

release_gpus_5_9_holds() {
  "${PY}" - <<'PYEOF'
import os, signal, subprocess
me, parent = os.getpid(), os.getppid()
out = subprocess.check_output(["ps", "-eo", "pid=,cmd="], text=True)
for line in out.splitlines():
    parts = line.strip().split(None, 1)
    if len(parts) < 2:
        continue
    pid, cmd = int(parts[0]), parts[1]
    if pid in (me, parent):
        continue
    if "_hold_gpu.py" in cmd and any(cmd.rstrip().endswith(f" {g}") for g in (5, 6, 7, 8, 9)):
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"[Chain-Watcher C] Released GPU hold process PID {pid}: {cmd}")
        except ProcessLookupError:
            pass
PYEOF
  sleep 3
}

lock_gpus_5_9() {
  echo "[GPU-Lock C] Re-locking GPUs 5..9 via _hold_gpu.py ..."
  for g in 5 6 7 8 9; do
    CUDA_VISIBLE_DEVICES=${g} nohup "${PY}" -u "${REPO}/scripts/_hold_gpu.py" "${g}" > "${OUT_C}/hold_gpu${g}.log" 2>&1 &
  done
}

release_gpus_5_9_holds
trap lock_gpus_5_9 EXIT

cd "${REPO}"

# ------------------------------------------------------------------------------
# Stage A: Unified 24kHz (100-bin, pf=4, 400-dim) Two-Stage Mid-JEPA + Noisy ASR
# ------------------------------------------------------------------------------
STAGE_A_DIR="${OUT_C}/c1_stageA_24k_jepa_asr"
if [ ! -f "${STAGE_A_DIR}/eval_summary.json" ]; then
  echo ">>> [Stage A (GPUs 5..9)] Unified 24kHz (pf=4, 400-dim) Unlabeled Mid-JEPA Cold-Start -> 100h (16k+24k) Noisy ASR ..."
  "${TORCHRUN}" --nproc_per_node=5 --master_port=29664 scripts/train_veomni_asr.py \
    --dp-mode ddp --grad-checkpointing \
    --model-path "${MODEL}" \
    --data-root "${DATA_ROOT}" \
    --vocos-dir "${VOCOS_DIR}" \
    --mvn-path "${SHARED_MVN}" \
    --audio-preset vocos24k_43ms \
    --musan-split-mode disjoint \
    --lora-rank 64 --lora-alpha 128 \
    --unlabeled-splits "train-clean-360" \
    --unlabeled-manifest "${DATA_ROOT}/libritts_r/manifest_train-clean-360.jsonl" \
    --aux-mode jepa --jepa-predictor-mode mid_linear --jepa-loss-type mse \
    --jepa-horizons 0,1,2,3,4 --jepa-ema-decay 0.998 --jepa-ema-align-prefix \
    --unlab-pretrain-epochs 1.0 --unlab-pretrain-only-jepa \
    --unlab-pretrain-lr-proj 1e-3 --unlab-pretrain-lr-lora 3e-4 \
    --unlab-p-noise 0.5 --unlab-mask-ratio 0.20 --unlab-mask-max-span 3 --unlab-var-reg 0.05 \
    --train-splits "train-clean-100" \
    --train-manifest "${DATA_ROOT}/libritts_r/manifest_train-clean-100.jsonl" \
    --extra-test-manifests "libritts_r_24k_test_clean=${DATA_ROOT}/libritts_r/manifest_test-clean.jsonl" \
    --audio-mask-ratio 0.0 \
    --epochs 6 --noise-start-epoch 2 --p-noise 0.5 \
    --batch-size 12 --grad-accum 2 --max-tokens-per-gpu 3600 --eval-batch-size 24 \
    --lr-proj 8e-4 --lr-lora 2e-4 --num-workers 4 \
    --dev-max-samples 1200 --dev-other-max-samples 1200 \
    --out-dir "${STAGE_A_DIR}"
fi

# ------------------------------------------------------------------------------
# Stage B: Mode-2 (`--merge-asr-lora-init`) Unified Dual-Task (T3 TTS + Verbatim L_ASR)
# ------------------------------------------------------------------------------
STAGE_B_DIR="${OUT_C}/c1_stageB_mode2_unified_dualtask"
if [ ! -f "${STAGE_B_DIR}/eval_summary.json" ]; then
  echo ">>> [Stage B (GPUs 5..9)] Mode-2 Merge Stage-A LoRA -> Base + Fresh LoRA_2 Joint T3 TTS + Verbatim Word L_ASR ..."
  "${TORCHRUN}" --nproc_per_node=5 --master_port=29665 scripts/run_p0_2_qwen_tts.py \
    --model-path "${MODEL}" \
    --data-root "${DATA_ROOT}/libritts_r" \
    --train-splits "train-clean-100" \
    --vocos-dir "${VOCOS_DIR}" \
    --whisper-dir "${WHISPER_DIR}" \
    --head-type melle \
    --patch-frames 4 \
    --sys-proj-type mlp2 \
    --lora-rank 64 --lora-alpha 128 \
    --grad-checkpointing \
    --prompt-order melle_icl \
    --stop-tail-ticks 2 \
    --use-g2p \
    --init-asr-lora-ckpt "${STAGE_A_DIR}/best_inference.pt" \
    --merge-asr-lora-init \
    --lambda-asr 0.35 \
    --asr-loss-verbatim \
    --asr-mix-librispeech-root "${DATA_ROOT}" \
    --asr-mix-librispeech-splits "train-clean-100" \
    --asr-mix-p-noise 0.4 \
    --ar-input-mode haar_coarse \
    --sched-samp-prob 0.25 \
    --enable-ctc --ctc-upsample 2 --lambda-ctc 0.25 \
    --enable-jepa --jepa-predictor-mode mid_linear \
    --jepa-horizons 0,1,2,4,8 --jepa-ema-decay 0.998 \
    --lambda-jepa 0.20 --jepa-warmup-steps 200 \
    --jepa-decay-start-frac 0.55 --jepa-exit-frac 0.80 \
    --epochs 8 --batch-size 10 --grad-accum 2 \
    --lr-head 4e-4 --lr-lora 1.5e-4 \
    --num-workers 4 --eval-every-epochs 2 --eval-samples 80 --final-eval-samples 250 \
    --out-dir "${STAGE_B_DIR}"
fi

# ------------------------------------------------------------------------------
# Stage C: Evaluate THE SINGLE MERGED CHECKPOINT (0 PEFT LoRA left!) on ASR + TTS
# ------------------------------------------------------------------------------
if [ ! -f "${STAGE_B_DIR}/unified_dual_task_summary.json" ]; then
  echo ">>> [Stage C-1] Evaluating Single Merged Checkpoint (W_0 + LoRA_ASR + LoRA_2) on ASR + 250-utt TTS ..."
  "${TORCHRUN}" --nproc_per_node=5 --master_port=29666 scripts/eval_unified_dual_task.py \
    --run-dir "${STAGE_B_DIR}" \
    --ckpt-name "best_tts.pt" \
    --data-root "${DATA_ROOT}" \
    --vocos-dir "${VOCOS_DIR}" \
    --whisper-dir "${WHISPER_DIR}" \
    --tts-eval-samples 250
fi

if [ ! -f "${STAGE_B_DIR}/eval_full1792_utmos_sim.json" ]; then
  echo ">>> [Stage C-2] Full N=1,792 test-clean (4-10s) WER + UTMOS + SIM-o/SIM-r on Unified Dual-Task Checkpoint ..."
  "${TORCHRUN}" --nproc_per_node=5 --master_port=29667 scripts/eval_full_test_clean_1792.py \
    --dp-mode ddp \
    --model-path "${MODEL}" \
    --data-root "${DATA_ROOT}/libritts_r" \
    --vocos-dir "${VOCOS_DIR}" \
    --whisper-dir "${WHISPER_DIR}" \
    --wavlm-sv-dir "${WAVLM_DIR}" \
    --utmos-repo-dir "${UTMOS_REPO}" \
    --utmos-ckpt "${UTMOS_CKPT}" \
    --lora-rank 64 --lora-alpha 128 \
    --ckpts "Unified_Mode2_100h=${STAGE_B_DIR}/best_tts.pt" \
    --out-json "${STAGE_B_DIR}/eval_full1792_utmos_sim.json"
fi

# ------------------------------------------------------------------------------
# Bonus Phase: Full N=1,792 UTMOS + SIM-o/SIM-r on HKUST 3B 585h T1 / T2 / T3-D0 / T3★
# ------------------------------------------------------------------------------
if [ ! -f "${OUT_B}/omni3b_585h_4way_full1792_utmos.json" ]; then
  echo ">>> [Bonus] Scoring Full N=1,792 UTMOS + WER + SIM on HKUST 3B 585h (T1, T2, T3-D0, T3★) ..."
  "${TORCHRUN}" --nproc_per_node=5 --master_port=29668 scripts/eval_full_test_clean_1792.py \
    --dp-mode ddp \
    --model-path "${MODEL}" \
    --data-root "${DATA_ROOT}/libritts_r" \
    --vocos-dir "${VOCOS_DIR}" \
    --whisper-dir "${WHISPER_DIR}" \
    --wavlm-sv-dir "${WAVLM_DIR}" \
    --utmos-repo-dir "${UTMOS_REPO}" \
    --utmos-ckpt "${UTMOS_CKPT}" \
    --lora-rank 64 --lora-alpha 128 \
    --ckpts "T1=${OUT_B}/t1_585h_melle_bpe/best_tts.pt,T2=${OUT_B}/t2_585h_antidrift_nojepa/best_tts.pt,T3_D0=${OUT_B}/t3a_585h_antidrift_jepa_d0/best_tts.pt,T3_MidJEPA=${OUT_B}/t3_585h_antidrift_midjepa/best_tts.pt" \
    --out-json "${OUT_B}/omni3b_585h_4way_full1792_utmos.json"
fi

echo "[ALL MODE-2 UNIFIED DUAL-TASK & UTMOS EVALUATIONS ON GPUS 5..9 COMPLETED SUCCESSFULLY!]"
