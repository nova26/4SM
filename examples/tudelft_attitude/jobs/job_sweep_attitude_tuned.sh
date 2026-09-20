#!/bin/bash
#SBATCH --job-name=tudelft_att_tuned
#SBATCH --output=/home/haabrah/tudelft_att_est/logs/attsweeptuned_%A_%a.out
#SBATCH --error=/home/haabrah/tudelft_att_est/logs/attsweeptuned_%A_%a.out
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --array=0-14
# ==============================================================================
# Third version of the TU Delft attitude sweep. History:
#   attsweep_*      (job 1006619) -- original, batch=256, lr=1e-3, epochs=15.
#                   The trustworthy reference for the S4M-vs-LSTM finding.
#   attsweepfast_*  (job 1007005) -- batch=512 + TF32, same lr/epochs. ~2x
#                   faster, but batch=512 without retuning hurt accuracy
#                   (LSTM especially: H=100 2.843->4.633 deg), distorting the
#                   LSTM/S4M ratio shape, not just its magnitude. Documented
#                   as untrustworthy for the accuracy comparison in RESULTS.md.
#   attsweeptuned_* (this file)   -- batch=512 + TF32 + per-model retuning,
#                   found via a 3-round LR/epoch search at H=100:
#     - s4m: lr=2e-3 (2x, linear scaling rule), epochs=15 -- matched the
#       original almost exactly (2.640 vs 2.597 deg at H=100).
#     - lstm: lr=1e-3 (2.5e-3 tried, still 3.283 deg -- worse); the fix was
#       NOT a higher LR but epochs=30 (2x), restoring the total gradient-step
#       count that batch=512 roughly halves per epoch. Got 2.573 deg,
#       actually *beating* the original 2.843.
#     - mlp: unchanged (lr=1e-3, epochs=15) -- confirmed barely sensitive to
#       batch size (attsweepfast_mlp_h100: 6.098 vs attsweep_mlp_h100: 6.048,
#       +0.8%, well within noise).
#   See conversation/RESULTS.md for the full per-round numbers.
#
# Net effect: this run should be as fast as attsweepfast_ for s4m/mlp, and
# ~2x slower than attsweepfast_ but still faster than attsweep_ for lstm
# (30 epochs at ~1s/epoch is still trivial -- lstm was never the compute
# bottleneck, s4m always was).
# ==============================================================================

MODELS=(s4m lstm mlp)
HISTORIES=(25 50 100 200 400)
LRS=(2e-3 1e-3 1e-3)      # per-model, index-aligned with MODELS
EPOCHS=(15 30 15)          # per-model, index-aligned with MODELS

MODEL_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
HIST_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))
MODEL=${MODELS[$MODEL_IDX]}
HISTORY=${HISTORIES[$HIST_IDX]}
LR=${LRS[$MODEL_IDX]}
EPOCHS_N=${EPOCHS[$MODEL_IDX]}
RUN_NAME="attsweeptuned_${MODEL}_h${HISTORY}"

echo "=========================================="
echo "TU Delft attitude sweep (tuned: TF32 + batch=512 + per-model lr/epochs): model=$MODEL history=$HISTORY lr=$LR epochs=$EPOCHS_N"
echo "Start: $(date)    Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "=========================================="

ENV_PY="/home/haabrah/work/conda/envs/selective_spikingjelly/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
"$ENV_PY" -V || true

cd /home/haabrah/tudelft_att_est

CKPT_DIR="checkpoints/attsweeptuned/${RUN_NAME}"
mkdir -p "$CKPT_DIR" logs

"$ENV_PY" train.py \
  --model "$MODEL" \
  --history "$HISTORY" \
  --epochs "$EPOCHS_N" \
  --batch-size 512 \
  --train-stride 24 \
  --eval-stride 4 \
  --lr "$LR" \
  --min-lr 1e-6 \
  --clip 1.0 \
  --seed 42 \
  --run-name "$RUN_NAME" \
  --checkpoint-dir "$CKPT_DIR" \
  --log-dir logs

EXIT_CODE=$?
echo "TU Delft attitude sweep (tuned) run completed (exit code: $EXIT_CODE)"
echo "End: $(date)"
exit $EXIT_CODE
