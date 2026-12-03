#!/bin/bash
# R12, the data for our own models at other step lengths (see experiments/R12/card.md and
# data/make_organic_strides.py). Run from the repository root. Each log is added to, never replaced (>>).
#
#   on torrnode15 (PET-MAD 1.0.0 is in the cache on that node's disk), first the rate on a small batch:
#     tmux new-session -d -s r12t "WORKER_GPUS=0,1,2,3,4,5,6,7 bash scripts/run_r12_data.sh timing >> results/r12_data_timing.log 2>&1"
#   then, on torrnode15, the organic data (hours; it can be stopped and started again, finished blocks are kept):
#     tmux new-session -d -s r12d "WORKER_GPUS=0,1,2,3,4,5,6,7 bash scripts/run_r12_data.sh organic >> results/r12_data_organic.log 2>&1"
#   on either node, no graphics card (minutes):
#     tmux new-session -d -s r12w "bash scripts/run_r12_data.sh water >> results/r12_data_water.log 2>&1"
#
# Stage "timing":  240 pairs of the organic test split through 64 fs of exact dynamics. Prints how many steps a
#                  second the node manages, how long the full data would take, and how well the computed state at
#                  8 fs agrees with the authors' 8 fs target. Writes nothing but the workers' logs.
# Stage "organic": the exact states at 4, 8, 16, 32 and 64 fs for all 52,500 starting states of data/organic8, in
#                  blocks of 500 that are saved in data/organic_strides_work; then the data sets data/organic4,
#                  data/organic16, data/organic32 and data/organic64. Nothing is written if the computed 8 fs states
#                  do not agree with the authors' targets. Exit code 0: written; 1: not written (the log says why).
# Stage "water":   pairs for steps of 8, 32 and 64 fs cut from the 280 stored simulation runs by the script that
#                  made the 1, 4 and 16 fs pairs (data/water/parse_runs.py), then a check that the new sets hold
#                  the same runs in training, validation and test as the 16 fs set.
#
# Nothing is overwritten or deleted: a data folder that exists stops the stage that would write it.
# Every line "exit code N" printed here is the exit code of the command named on that line.

STAGE="${1:-}"
FLASH_PY=/storage3/lauren/code/flashmd/.venv/bin/python
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') run_r12_data.sh ${STAGE:-(no stage)}, code version $CODE"

if [ "$STAGE" = "timing" ] || [ "$STAGE" = "organic" ]; then
  [ -e data/organic8/train.xyz ] && [ -e data/organic8/val.xyz ] && [ -e data/organic8/test.xyz ] || { echo "data/organic8 is not complete"; exit 1; }
  if [ "$STAGE" = "organic" ]; then
    for S in 4 16 32 64; do
      [ -e "data/organic$S" ] && { echo "data/organic$S exists; nothing is overwritten"; exit 1; }
    done
  fi
  source env_train.sh >/dev/null 2>&1
  export OMP_NUM_THREADS=2
  CUDA_VISIBLE_DEVICES="" python data/make_organic_strides.py --selftest > results/r12_data_selftest.log 2>&1
  rc=$?
  echo "$(date '+%F %T') built-in tests of data/make_organic_strides.py: exit code $rc"
  [ $rc -eq 0 ] || { echo "the built-in tests failed (see results/r12_data_selftest.log); nothing further is run"; exit 1; }
  if [ "$STAGE" = "timing" ]; then
    CUDA_VISIBLE_DEVICES="" python data/make_organic_strides.py --timing 240 --worker_python "$FLASH_PY" \
        --worker_gpus "${WORKER_GPUS:-0,1,2,3,4,5,6,7}" --workers_per_gpu 3
    rc=$?
    echo "$(date '+%F %T') timing: exit code $rc"
    exit $rc
  fi
  CUDA_VISIBLE_DEVICES="" python data/make_organic_strides.py --worker_python "$FLASH_PY" \
      --worker_gpus "${WORKER_GPUS:-0,1,2,3,4,5,6,7}" --workers_per_gpu 3
  rc=$?
  echo "$(date '+%F %T') organic data: exit code $rc"
  exit $rc

elif [ "$STAGE" = "water" ]; then
  for S in 8 32 64; do
    [ -e "data/water/pairs/${S}fs" ] && { echo "data/water/pairs/${S}fs exists; nothing is overwritten"; exit 1; }
  done
  [ -e data/water/pairs/16fs/manifest.json ] || { echo "data/water/pairs/16fs/manifest.json is missing: nothing to compare the new sets with"; exit 1; }
  source env_train.sh >/dev/null 2>&1
  python data/water/parse_runs.py /storage3/lauren/data/water configs/flashmd_water16_scratch.yaml --strides 8 32 64 --out_root data/water/pairs
  rc=$?
  echo "$(date '+%F %T') water pairs: exit code $rc"
  [ $rc -eq 0 ] || exit $rc
  # the new sets have to hold the same runs in each split, the same number of pairs, and the same starting states as the 16 fs set
  python - <<'EOF'
import json
import sys
ref = json.load(open("data/water/pairs/16fs/manifest.json"))
ok = True
for s in (8, 32, 64):
    m = json.load(open(f"data/water/pairs/{s}fs/manifest.json"))
    same = (m["split"]["runs"] == ref["split"]["runs"] and m["pairs"] == ref["pairs"] and m["spacing_fs"] == ref["spacing_fs"]
            and m["masses"] == ref["masses"] and m["momenta_as_difference"] is False and m["stride_fs"] == s)
    ok = ok and same
    print(f"{s} fs: {m['pairs']} pairs; same runs in each split, same number of pairs and same masses as the 16 fs set: {'PASS' if same else 'FAIL'}; "
          f"largest movement of an atom in one step {m['max_raw_displacement_A']:.3f} A")
sys.exit(0 if ok else 1)
EOF
  rc=$?
  echo "$(date '+%F %T') water pairs against the 16 fs set: exit code $rc"
  exit $rc

else
  echo "usage: bash scripts/run_r12_data.sh timing|organic|water"
  exit 1
fi
