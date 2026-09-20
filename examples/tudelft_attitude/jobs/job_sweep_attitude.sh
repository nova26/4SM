#!/bin/bash
#SBATCH --job-name=tudelft_att
#SBATCH --output=/home/haabrah/tudelft_att_est/logs/attsweep_%A_%a.out
#SBATCH --error=/home/haabrah/tudelft_att_est/logs/attsweep_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --array=0-14
# ==============================================================================
# Context-length sweep: does S4M's enabling signature (advantage over LSTM
# widening with past-context length H) show up on REAL Crazyflie IMU data
# (TU Delft "Neuromorphic Attitude Estimation and Control", Stroobants et al.
# RA-L 2025), the way it failed to on the ESIM-simulated event-camera data
# this lab has been struggling with? Same task convention throughout this
# project: gyro+acc window -> pitch/roll at the window's end, s4m/lstm/mlp,
# matched d_model=64 front end.
#
# 3 models x 5 histories = 15 tasks. Single seed -- exploratory first look,
# not the rigorous multi-seed CI standard used elsewhere in this lab; scale
# up to multi-seed only if this shows something worth confirming.
#
# --train-stride 24 (vs. the smoke test's default 4): the smoke test showed
# S4M's four_sm recurrence costs ~347s/epoch at H=50 with 236684 train
# windows -- LSTM/MLP took 5-14s/epoch on the same data (a fused cuDNN LSTM
# kernel vs. four_sm's per-step recurrence loop). At H=400 with that many
# windows, 15 epochs would be ~2h/epoch = way too slow for an exploratory
# sweep. Stride 24 cuts to ~39k windows/epoch (still far more than this
# 6-dim-input, <60k-param model needs to converge -- LSTM/MLP were already
# converging within 1-2 epochs on 236k windows), which scales S4M's
# worst case (H=400) down to an estimated ~470s/epoch * 15 = ~2h total.
# ==============================================================================

MODELS=(s4m lstm mlp)
HISTORIES=(25 50 100 200 400)

MODEL_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
HIST_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))
MODEL=${MODELS[$MODEL_IDX]}
HISTORY=${HISTORIES[$HIST_IDX]}
RUN_NAME="attsweep_${MODEL}_h${HISTORY}"

echo "=========================================="
echo "TU Delft attitude sweep: model=$MODEL history=$HISTORY"
echo "Start: $(date)    Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "=========================================="

ENV_PY="/home/haabrah/work/conda/envs/selective_spikingjelly/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
"$ENV_PY" -V || true

cd /home/haabrah/tudelft_att_est

CKPT_DIR="checkpoints/attsweep/${RUN_NAME}"
mkdir -p "$CKPT_DIR" logs

"$ENV_PY" train.py \
  --model "$MODEL" \
  --history "$HISTORY" \
  --epochs 15 \
  --batch-size 256 \
  --train-stride 24 \
  --eval-stride 4 \
  --lr 1e-3 \
  --min-lr 1e-6 \
  --clip 1.0 \
  --seed 42 \
  --run-name "$RUN_NAME" \
  --checkpoint-dir "$CKPT_DIR" \
  --log-dir logs

EXIT_CODE=$?
echo "TU Delft attitude sweep run completed (exit code: $EXIT_CODE)"
echo "End: $(date)"
exit $EXIT_CODE
