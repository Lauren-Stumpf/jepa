#!/bin/bash
# The organic part of R08's total energy (approved by Lauren, 1 Dec 2026: "yes run those"). Run on a node from the
# repository root:
#   tmux new-session -d -s r08e "WORKER_GPUS=0,1,2,3,4,5,6,7 bash scripts/run_r08_energy_organic.sh > results/eval/run_r08_energy_organic.log 2>&1"
# The script runs in the training environment; PET-MAD 1.0.0 runs in worker processes of the FlashMD environment.
source env_train.sh >/dev/null 2>&1   # before set -u: activation scripts may read unset variables
set -uo pipefail
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"   # as env.sh: where the PET-MAD checkpoint is kept
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
WORKER_PY=/storage3/lauren/code/flashmd/.venv/bin/python
for f in results/eval/r04/trajectories.npz data/organic8/train.xyz data/organic8/test.xyz $WORKER_PY; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
mkdir -p results/eval/r08/organic_workers
CUDA_VISIBLE_DEVICES="" python eval/energy_saved_organic.py --traj results/eval/r04/trajectories.npz --out_dir results/eval/r08/organic_workers \
    --worker_python $WORKER_PY --worker_gpus "${WORKER_GPUS:-0,1,2,3,4,5,6,7}" --workers_per_gpu 3 > results/eval/r08/energy_organic.log 2>&1
rc=$?; echo "$(date '+%F %T') total energy, organic: exit code $rc"
cp results/eval/r08/organic_workers/energy_organic.json results/eval/r08/energy_organic.json 2>/dev/null
