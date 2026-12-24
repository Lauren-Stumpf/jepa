#!/bin/bash
# The five commands of experiments/pump_lifetime/card.md, in order, on torrnode7, so that the run does
# not depend on a connection staying open. Start it from /storage3/lauren/code/jepa_pump with
#     mkdir -p results/pump_lifetime
#     nohup bash experiments/pump_lifetime/run_all.sh <index of an idle GPU> > results/pump_lifetime/run_all.log 2>&1 &
# A step that fails stops the chain. Each step has its own log in results/pump_lifetime/.
# Nothing is written outside /storage3/lauren/code/jepa_pump/results/pump_lifetime (and /tmp sockets of the force-field driver).
set -euo pipefail
GPU=${1:?give the index of an idle GPU (nvidia-smi)}
PUMP=/storage3/lauren/code/jepa_pump
MAIN=/storage3/lauren/code/jepa
OUT=$PUMP/results/pump_lifetime
E28=$MAIN/results/eval/e28
TESTED="28 water test runs (same liquid as training, runs never seen); flashmd_water16_scratch, one seed; energy correction, no thermostat"
mkdir -p "$OUT"
set +u; source $MAIN/env_train.sh; set -u      # the environment script may read variables that are not set
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $PUMP
echo "start $(date)  commit $(git rev-parse --short HEAD)  GPU $GPU"
python eval/pump_lifetime_water.py --selftest > $OUT/selftest.log 2>&1
echo "self-test passed $(date)"

# 1 (28 processes) and 2 (one GPU) side by side
nice python eval/pump_lifetime_water.py exact --like $E28/rollout_energy.npz --compare $E28/exact_reference.npz --n_steps 12500 \
    --save_states --workers 28 --out $OUT/exact_features.npz > $OUT/exact.log 2>&1 &
A=$!
( cd $MAIN && env -u OPENBLAS_NUM_THREADS -u MKL_NUM_THREADS OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$GPU python eval/rollout_water.py results/runs/flashmd_water16_scratch/model.pt \
    configs/flashmd_water16_scratch.yaml --conserve_energy --save_every 1 --out $OUT/rollout_energy_every_step.npz > $OUT/rollout.log 2>&1 ) &
B=$!
# 3 while they run: the zero control (P1)
C=0
nice python eval/pump_lifetime_water.py pump --rollout $E28/exact_reference.npz --zero_control --kick_steps 31 --kick_from 0 --kick_every 1000 \
    --workers 6 --out $OUT/pump_control_exact.npz > $OUT/pump_control.log 2>&1 || C=$?
echo "3 zero control ended with status $C $(date)"
SA=0; wait $A || SA=$?; echo "1 exact dynamics ended with status $SA $(date)"
SB=0; wait $B || SB=$?; echo "2 rollout ended with status $SB $(date)"
if [ $C -ne 0 ] || [ $SA -ne 0 ] || [ $SB -ne 0 ]; then echo "STOPPED before step 4: a step above did not end cleanly (see its log)"; exit 1; fi

# 4 and 5
nice python eval/pump_lifetime_water.py pump --rollout $OUT/rollout_energy_every_step.npz --kick_steps 31 --kick_from 650 --kick_every 50 \
    --workers 36 --out $OUT/pump.npz > $OUT/pump.log 2>&1
echo "4 pump done $(date)"
python eval/pump_lifetime_water.py analyse --exact $OUT/exact_features.npz --rollout $OUT/rollout_energy_every_step.npz --pump $OUT/pump.npz \
    --out $OUT/result.json --tested_on "$TESTED" > $OUT/analyse.log 2>&1
echo "5 analysis done $(date)"
echo "ALL DONE"
