#!/bin/bash
#SBATCH --job-name=tudelft_nanosweep
#SBATCH --output=/home/haabrah/tudelft_att_est/logs/nanosweep_%A_%a.out
#SBATCH --error=/home/haabrah/tudelft_att_est/logs/nanosweep_%A_%a.out
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
# ==============================================================================
# Context-length sweep for the "nano" S4M config: how small can S4M get while
# still showing the context-length enabling signature (advantage widening
# with H)? 823 params -- 70.6x smaller than the standard config used in
# attsweep_*/attsweeptuned_* (58,148 params).
#
# Config found via a 2-round squeeze (H=100 spot checks, see conversation +
# RESULTS.md): architecture stays at the plain nano size (n_layers=1,
# d_model=8, state_dim=16, gate_hidden=4, feat_dim=4, c_hidden=4, c_rank=4)
# -- every architecture variant tried (depth x2, state_dim x2, feat_dim x2,
# z_gate off) that grew the param budget 30-90% still lost to the plain
# nano at the right learning rate. The real lever was optimization: lr=8e-3
# (vs. the standard config's tuned 2e-3), dropout=0 (vs. 0.1) took nano from
# 4.649 deg (naive defaults) to 2.987 deg at H=100 -- within 13% of the
# full-size S4M's 2.640 deg despite 70.6x fewer parameters.
#
# Same batch=512/TF32 speed settings as attsweeptuned_*. Single seed,
# exploratory -- same caveat as the rest of this side investigation.
# ==============================================================================

HISTORIES=(25 50 100 200 400)
HISTORY=${HISTORIES[$SLURM_ARRAY_TASK_ID]}
RUN_NAME="nanosweep_s4m_h${HISTORY}"

echo "=========================================="
echo "TU Delft nano S4M sweep: history=$HISTORY"
echo "Start: $(date)    Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "=========================================="

ENV_PY="/home/haabrah/work/conda/envs/selective_spikingjelly/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
"$ENV_PY" -V || true

cd /home/haabrah/tudelft_att_est

CKPT_DIR="checkpoints/nanosweep/${RUN_NAME}"
mkdir -p "$CKPT_DIR" logs

"$ENV_PY" train.py \
  --model s4m \
  --history "$HISTORY" \
  --n-layers 1 --d-model 8 --state-dim 16 --gate-hidden 4 --feat-dim 4 --c-hidden 4 --c-rank 4 \
  --epochs 15 \
  --batch-size 512 \
  --train-stride 24 \
  --eval-stride 4 \
  --lr 8e-3 \
  --dropout 0.0 \
  --min-lr 1e-6 \
  --clip 1.0 \
  --seed 42 \
  --run-name "$RUN_NAME" \
  --checkpoint-dir "$CKPT_DIR" \
  --log-dir logs

EXIT_CODE=$?
echo "TU Delft nano sweep run completed (exit code: $EXIT_CODE)"
echo "End: $(date)"
exit $EXIT_CODE
