#!/bin/bash
# The commands of experiments/undo_test/card.md, in order, on torrnode7, so that the run does not depend on a
# connection staying open. Start it from /storage3/lauren/code/jepa_pump with
#     mkdir -p results/undo_test
#     nohup bash experiments/undo_test/run_all.sh <index of an idle GPU> > results/undo_test/run_all.log 2>&1 &
# A step that fails stops the chain. Each step has its own log in results/undo_test/.
# It reads results/pump_lifetime/ (the saved exact states and the saved rollout of 26 Dec) and the model and config of
# /storage3/lauren/code/jepa. Nothing is written outside /storage3/lauren/code/jepa_pump/results/undo_test (and /tmp
# sockets of the force-field driver).
set -euo pipefail
GPU=${1:?give the index of an idle GPU (nvidia-smi)}
WORKERS=${2:-18}
PUMP=/storage3/lauren/code/jepa_pump
MAIN=/storage3/lauren/code/jepa
OLD=$PUMP/results/pump_lifetime
OUT=$PUMP/results/undo_test
MODEL=$MAIN/results/runs/flashmd_water16_scratch/model.pt
CONFIG=$MAIN/configs/flashmd_water16_scratch.yaml
TESTED="true states of the 28 water test runs (same liquid as training, runs never seen), 40, 100 and 160 ps into exact dynamics; flashmd_water16_scratch, one seed; energy correction, no thermostat"
mkdir -p "$OUT"
set +u; source $MAIN/env_train.sh; set -u      # the environment script may read variables that are not set
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $PUMP
echo "start $(date)  commit $(git rev-parse --short HEAD)  GPU $GPU  workers $WORKERS  tracked files changed: $(git status --porcelain --untracked-files=no | wc -l)"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT   # if this script stops, the side-by-side jobs stop with it
# the model code this test imports must be the code the saved rollout was made with
for f in eval/rollout_water.py eval/eval_onestep.py eval/qtip4pf_ase.py eval/breakdown_water.py; do
    cmp -s $PUMP/$f $MAIN/$f || { echo "STOPPED: $f is not the same file in the two clones"; exit 1; }
done
MODEL_RUN="env -u OPENBLAS_NUM_THREADS -u MKL_NUM_THREADS OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$GPU python eval/undo_test_water.py model \
    --starts $OUT/starts.npz --model $MODEL --config $CONFIG --check_rollout $OLD/rollout_energy_every_step.npz"

python eval/undo_test_water.py --selftest > $OUT/selftest.log 2>&1
echo "self-test passed $(date)"
python eval/undo_test_water.py make --states $OLD/exact_features --exact_feat $OLD/exact_features.npz \
    --rollout $OLD/rollout_energy_every_step.npz --out $OUT/starts.npz > $OUT/make.log 2>&1
echo "1 starting states made $(date)"

# 2 trials: every part once, two starts and a few steps. The model trial also repeats the first steps of the saved rollout.
nice python eval/undo_test_water.py exact --starts $OUT/starts.npz --exact_feat $OLD/exact_features.npz --trial --workers 6 \
    --out $OUT/trial_exact.npz > $OUT/trial_exact.log 2>&1
$MODEL_RUN --trial --out $OUT/trial_model.npz > $OUT/trial_model.log 2>&1
python eval/undo_test_water.py analyse --starts $OUT/starts.npz --exact $OUT/trial_exact.npz --model_file $OUT/trial_model.npz \
    --allow_trial --n_boot 20 --out $OUT/trial_result.json > $OUT/trial_analyse.log 2>&1
echo "2 trials passed $(date)"

# 3 (processes) and 4 (one GPU) side by side
nice python eval/undo_test_water.py exact --starts $OUT/starts.npz --exact_feat $OLD/exact_features.npz --workers $WORKERS \
    --out $OUT/exact.npz > $OUT/exact.log 2>&1 &
A=$!
$MODEL_RUN --out $OUT/model.npz > $OUT/model.log 2>&1 &
B=$!
S1=0; wait -n $A $B || S1=$?; echo "the first of the two side-by-side jobs ended with status $S1 $(date)"
if [ $S1 -ne 0 ]; then echo "STOPPED: a side-by-side job failed (see exact.log and model.log); the other is stopped"; exit 1; fi
SA=0; wait $A || SA=$?; echo "3 exact dynamics ended with status $SA $(date)"
SB=0; wait $B || SB=$?; echo "4 model runs ended with status $SB $(date)"
if [ $SA -ne 0 ] || [ $SB -ne 0 ]; then echo "STOPPED before step 5: a step above did not end cleanly (see its log)"; exit 1; fi

python eval/undo_test_water.py analyse --starts $OUT/starts.npz --exact $OUT/exact.npz --model_file $OUT/model.npz \
    --out $OUT/result.json --tested_on "$TESTED" > $OUT/analyse.log 2>&1
echo "5 analysis done $(date)"
echo "ALL DONE"
