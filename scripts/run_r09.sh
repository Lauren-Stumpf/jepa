#!/bin/bash
# R09 (approved by Lauren, 1 Dec 2026: "yes" to the organic longer rollout). Run on torrnode15 from the repository root:
#   tmux new-session -d -s r09 "bash scripts/run_r09.sh > results/eval/run_r09.log 2>&1"
# The model runs in the training environment on graphics card MAIN_GPU; exact dynamics and energies (PET-MAD 1.0.0)
# run in worker processes of the FlashMD environment on the cards listed in WORKER_GPUS, three workers per card.
source env_train.sh >/dev/null 2>&1   # before set -u: activation scripts may read unset variables
set -uo pipefail
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"   # as env.sh: where the PET-MAD checkpoint is kept
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=results/eval/r09
WORKER_PY=/storage3/lauren/code/flashmd/.venv/bin/python
for f in results/runs/flashmd_organic8_scratch/model.pt configs/flashmd_organic8_scratch.yaml results/eval/r04/trajectories.npz data/organic8/train.xyz data/organic8/test.xyz $WORKER_PY; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
mkdir -p $OUT
CUDA_VISIBLE_DEVICES=${MAIN_GPU:-0} python eval/long_rollout_organic.py results/runs/flashmd_organic8_scratch/model.pt configs/flashmd_organic8_scratch.yaml \
    --traj results/eval/r04/trajectories.npz --n_steps "${N_STEPS:-625}" --out_dir $OUT --worker_python $WORKER_PY \
    --worker_gpus "${WORKER_GPUS:-1,2,3,4,5,6,7}" --workers_per_gpu 3 > $OUT/run.log 2>&1
rc=$?; echo "$(date '+%F %T') exit code $rc"
