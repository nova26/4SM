#!/bin/bash
#SBATCH --job-name=tudelft_att_fast
#SBATCH --output=/home/haabrah/tudelft_att_est/logs/attsweepfast_%A_%a.out
#SBATCH --error=/home/haabrah/tudelft_att_est/logs/attsweepfast_%A_%a.out
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --array=0-14
# ==============================================================================
# Re-run of job_sweep_attitude.sh (job 1006619, all 15 tasks already completed
# and saved -- results/RESULTS.md) with the two resource-reduction levers
# found afterward, to confirm the story holds at lower cost:
#   - TF32 matmul precision (train.py, applies automatically) -- measured
#     ~5% faster alone (486.0s vs 513.6s/epoch, S4M H=400).
#   - --batch-size 512 (was 256) -- the real win. Measured 242.2s/epoch at
#     S4M H=400 with TF32, a combined ~2.12x speedup over the original
#     sweep's batch=256/no-TF32 config. torch.compile was ALSO tried
#     (four_sm's README documents a ~1.9x speedup from compiling
#     _step_from_precomputed) but abandoned after 3 failed attempts -- see
#     models.py's comment: use_z_gate=True + d_model!=state_dim causes a
#     dynamo parameter-shape guard conflict between the `dt` and `z_gate`
#     sub-modules that never stabilizes. Not used here.
#
# Time budget: 3h (vs the original's 6h) -- generous margin above the
# measured ~2.1x speedup, worst case (s4m, H=400) now ~242s/epoch * 15
# epochs ~= 1h, well inside 3h even accounting for preemption/retry.
#
# Run names use an "attsweepfast_" prefix so these don't overwrite the
# original attsweep_* summary JSONs -- both sets are kept for comparison.
# Same task otherwise: gyro+acc window -> pitch/roll, s4m/lstm/mlp,
# matched d_model=64, single seed 42, same train/valid/test split
# (log00-06/log07/log08), same train-stride=24/eval-stride=4/epochs=15.
# ==============================================================================

MODELS=(s4m lstm mlp)
HISTORIES=(25 50 100 200 400)

MODEL_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
HIST_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))
MODEL=${MODELS[$MODEL_IDX]}
HISTORY=${HISTORIES[$HIST_IDX]}
RUN_NAME="attsweepfast_${MODEL}_h${HISTORY}"

echo "=========================================="
echo "TU Delft attitude sweep (fast: TF32 + batch=512): model=$MODEL history=$HISTORY"
echo "Start: $(date)    Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "=========================================="

ENV_PY="/home/haabrah/work/conda/envs/selective_spikingjelly/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
"$ENV_PY" -V || true

cd /home/haabrah/tudelft_att_est

CKPT_DIR="checkpoints/attsweepfast/${RUN_NAME}"
mkdir -p "$CKPT_DIR" logs

"$ENV_PY" train.py \
  --model "$MODEL" \
  --history "$HISTORY" \
  --epochs 15 \
  --batch-size 512 \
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
echo "TU Delft attitude sweep (fast) run completed (exit code: $EXIT_CODE)"
echo "End: $(date)"
exit $EXIT_CODE
