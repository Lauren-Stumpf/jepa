#!/bin/bash
# R06 and the water part of R08's total energy (approved by Lauren, 1 Dec 2026: "yes run those"). Processors only.
# Run on a node from the repository root:
#   tmux new-session -d -s r06 "bash scripts/run_r06_energy_water.sh > results/eval/run_r06.log 2>&1"
source env_train.sh >/dev/null 2>&1   # before set -u: activation scripts may read unset variables
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""        # nothing here uses a graphics card
TRAJ=results/eval/r02/trajectories.npz
[ -f "$TRAJ" ] || { echo "missing $TRAJ"; exit 1; }
mkdir -p results/eval/r06 results/eval/r08
python eval/energy_saved_water.py --traj $TRAJ --workers "${WORKERS:-48}" --out results/eval/r08/energy_water.json > results/eval/r08/energy_water.log 2>&1
rc=$?; echo "$(date '+%F %T') total energy, water: exit code $rc"
python eval/first_mistake_sizes_water.py --traj $TRAJ --workers "${WORKERS:-48}" --out_dir results/eval/r06 > results/eval/r06/run.log 2>&1
rc=$?; echo "$(date '+%F %T') R06: exit code $rc"
