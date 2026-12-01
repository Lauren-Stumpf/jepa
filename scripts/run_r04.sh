#!/bin/bash
# R04 (approved by Lauren, 30 Nov 2026: "do all three"). Run on torrnode15 from the repository root:
#   tmux new-session -d -s r04 "bash scripts/run_r04.sh"
# The model runs in the training environment on graphics card MAIN_GPU; exact dynamics (PET-MAD 1.0.0) runs in
# worker processes of the FlashMD environment on the cards listed in WORKER_GPUS, three workers per card.
source env_train.sh >/dev/null 2>&1   # before set -u: activation scripts may read unset variables
set -uo pipefail
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"   # as env.sh: where the PET-MAD checkpoint is kept
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=results/eval/r04
WORKER_PY=/storage3/lauren/code/flashmd/.venv/bin/python
for f in results/runs/flashmd_organic8_scratch/model.pt configs/flashmd_organic8_scratch.yaml data/organic8/train.xyz data/organic8/test.xyz data/organic8/frames.csv $WORKER_PY; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
mkdir -p $OUT
CUDA_VISIBLE_DEVICES=${MAIN_GPU:-0} python eval/rollout_error_organic.py results/runs/flashmd_organic8_scratch/model.pt configs/flashmd_organic8_scratch.yaml \
    --out_dir $OUT --worker_python $WORKER_PY --worker_gpus "${WORKER_GPUS:-1,2,3,4,5,6,7}" --workers_per_gpu 3 > $OUT/run.log 2>&1
rc=$?; echo "$(date '+%F %T') exit code $rc" >> $OUT/run.log
