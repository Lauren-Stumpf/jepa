#!/bin/bash
# R10: the published FlashMD model on our organic test (approved by Lauren, 1 Dec 2026: "can you do this: run their
# published model through our test"). Two stages, each run from the repository root:
#
#   on torrnode7 (the published model file is in the cache on that node's disk):
#     tmux new-session -d -s r10 "MAIN_GPU=0 bash scripts/run_r10.sh rollout > results/eval/run_r10_rollout.log 2>&1"
#   then on torrnode15 (PET-MAD 1.0.0, for the total energy, is in the cache on that node's disk):
#     tmux new-session -d -s r10e "WORKER_GPUS=0,1,2,3,4,5,6,7 bash scripts/run_r10.sh energy > results/eval/run_r10_energy.log 2>&1"
#
# Stage "rollout": the published model rolled out from R04's 126 starts (FlashMD environment, one graphics card, a few
# minutes), then the measures of eval/breakdown_organic.py on the new file (no graphics card).
# Stage "energy": the total energy of the published rollout and of our model's, with PET-MAD in worker processes.
# Every line "exit code N" printed here is the exit code of the command named on that line.
STAGE="${1:-}"
OUT=results/eval/r10
FLASH_PY=/storage3/lauren/code/flashmd/.venv/bin/python
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for f in results/eval/r04/trajectories.npz data/organic8/train.xyz data/organic8/test.xyz "$FLASH_PY"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done

if [ "$STAGE" = "rollout" ]; then
  # nothing is overwritten or deleted: an earlier rollout has to be moved away by hand first
  if [ -e "$OUT/trajectories.npz" ] || [ -e "$OUT/summary.json" ]; then
    echo "$OUT already holds a rollout; move that folder away before running this stage again"; exit 1
  fi
  mkdir -p "$OUT"
  # the cache may hold the file under several snapshot folders that all point at one stored file: those count as one
  mapfile -t MODELS < <(ls "$HF_HOME"/hub/models--lab-cosmo--flashmd/snapshots/*/flashmd_8fs.pt 2>/dev/null | xargs -r -n 1 readlink -f | sort -u)
  if [ "${#MODELS[@]}" -ne 1 ]; then
    echo "expected exactly one flashmd_8fs.pt in the cache on this node, found ${#MODELS[@]} different files: ${MODELS[*]:-none}"; exit 1
  fi
  MODEL="${MODELS[0]}"
  echo "model file: $MODEL"
  sha256sum "$MODEL"
  # no download: the file is read from the cache
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${MAIN_GPU:-0}" "$FLASH_PY" eval/published_rollout_organic.py \
      --traj results/eval/r04/trajectories.npz --model "$MODEL" --out_dir "$OUT" > "$OUT/run.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') rollout: exit code $rc"
  [ $rc -eq 0 ] || { echo "the rollout did not pass its checks (see $OUT/run.log); the measures are not computed"; exit $rc; }
  CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/breakdown_organic.py --traj "$OUT/trajectories.npz" --out "$OUT/breakdown.json" \
      --chains published,model,flip,random,one > "$OUT/breakdown.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') measures: exit code $rc"
  exit $rc
elif [ "$STAGE" = "energy" ]; then
  [ -e "$OUT/trajectories.npz" ] && [ -e "$OUT/summary.json" ] || { echo "run the rollout stage first"; exit 1; }
  # only for a rollout in which every start was followed to the end and every check passed
  "$FLASH_PY" -c "
import json, sys
s = json.load(open('$OUT/summary.json'))
bad = [k for k, v in s['checks'].items() if v is False]
if s['stopped_at_step'] or bad:
    print('the rollout has stopped starts', s['stopped_at_step'], 'or failed checks', bad, ': the energy is not computed')
    sys.exit(1)
" || exit 1
  if [ -e "$OUT/energy.json" ] || [ -e "$OUT/energy_workers" ]; then
    echo "$OUT already holds an energy result; move it away before running this stage again"; exit 1
  fi
  source env_train.sh >/dev/null 2>&1
  export OMP_NUM_THREADS=2
  mkdir -p "$OUT/energy_workers"
  CUDA_VISIBLE_DEVICES="" python eval/energy_saved_organic.py --traj "$OUT/trajectories.npz" --chains published,model \
      --out_dir "$OUT/energy_workers" --worker_python "$FLASH_PY" --worker_gpus "${WORKER_GPUS:-0,1,2,3,4,5,6,7}" --workers_per_gpu 3 > "$OUT/energy.log" 2>&1
  rc=$?
  # exit code 1 here can mean only that the exact trajectory's own energy check was above its limit (as in R08): read energy.log
  echo "$(date '+%F %T') total energy: exit code $rc"
  [ -e "$OUT/energy_workers/energy_organic.json" ] && cp "$OUT/energy_workers/energy_organic.json" "$OUT/energy.json"
  exit $rc
else
  echo "usage: bash scripts/run_r10.sh rollout|energy"; exit 1
fi
