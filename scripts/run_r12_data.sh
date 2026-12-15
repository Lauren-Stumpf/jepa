#!/bin/bash
# R12, the data for our own models at other step lengths (see experiments/R12/card.md and
# data/make_organic_strides.py). Run from the repository root. Each log is added to, never replaced (>>).
#
# The graphics cards are named every time (WORKER_GPUS): other people use the nodes, and our three water models
# train on cards 5, 6 and 7 of torrnode15 while the organic data is made on cards 0 to 4 (experiments/R12/card.md).
# A card that is not free (500 MiB or more in use) stops the stage before anything is started. A second start on the
# same cards is refused in the same way once the first has loaded its workers; before that it is the tmux session
# name of the commands below that keeps a stage from being started twice.
#
#   on torrnode15 (PET-MAD 1.0.0 is in the cache on that node's disk), first a sample:
#     tmux new-session -d -s r12t "WORKER_GPUS=0,1,2,3,4 bash scripts/run_r12_data.sh timing >> results/r12_data_timing.log 2>&1"
#   then, on torrnode15, the organic data (hours; it can be stopped and started again, finished blocks are kept):
#     tmux new-session -d -s r12d "WORKER_GPUS=0,1,2,3,4 bash scripts/run_r12_data.sh organic >> results/r12_data_organic.log 2>&1"
#   on either node, no graphics card (minutes):
#     tmux new-session -d -s r12w "bash scripts/run_r12_data.sh water >> results/r12_data_water.log 2>&1"
#
# Stage "timing":  reads the three organic files once (every pair has to be a pair, the hashes have to be those of
#                  the manifest), then takes a sample through 64 fs of exact dynamics: 240 pairs spread over all 210
#                  molecules and the 60 hottest starts of the whole input. Prints how many steps a second the cards
#                  manage, how long the full data would take, how well the computed state at 8 fs agrees with the
#                  authors' 8 fs target, how far atoms move and how well the total energy is kept. Writes nothing but
#                  the workers' logs.
#                  Exit code 0: as expected. 3: the 8 fs states do not agree or a pair is flagged; to be understood
#                  before the long run. 1: an error or a refusal.
# Stage "organic": the same pass over the input, then the exact state at every fs from 1 to 64 for all 52,500
#                  starting states of data/organic8, in blocks of 500 that are saved in data/organic_strides_work
#                  (about 4 GB); then the data sets of the step lengths asked for: by default data/organic4,
#                  data/organic16, data/organic32 and data/organic64. With --compute_only it stops after the blocks.
#                  Exit code 0: written. 3: stopped by a check, nothing wrong written (the log says which check; a
#                  start with the same command goes on from the finished blocks). 1: an error or a refusal.
# Stage "write":   only the writing of data sets from blocks that are all there (after a stop by a check, for example
#                  with --leave_out_at_most N, or to write further step lengths from the same trajectories with
#                  --strides and another --out_root). No graphics card, no worker; either node. If a block is
#                  missing it says so and ends with exit code 1. Exit codes otherwise as for "organic".
# Stage "water":   pairs for steps of 8, 32 and 64 fs cut from the 280 stored simulation runs by the script that
#                  made the 1, 4 and 16 fs pairs (data/water/parse_runs.py); then two checks of every new set: its
#                  manifest against the 16 fs set (same runs in training, validation and test, same numbers of
#                  pairs), and its pairs against the stored runs (checks/check_water_pairs.py, as was done for the
#                  1, 4 and 16 fs sets). The output of the second check is kept as pairs_check.txt in the set's
#                  folder; scripts/launch_r12.sh starts a water model only if its last line is ALL PASS.
#                  Exit code 0: written and both checks passed. 1: anything else.
#
# Options after the stage are handed on to data/make_organic_strides.py (timing, organic and write), for example
#     ... bash scripts/run_r12_data.sh organic --limit_typical_A 1e-6 >> ...
#     ... bash scripts/run_r12_data.sh write --leave_out_at_most 2 >> ...
#     ... bash scripts/run_r12_data.sh organic --compute_only >> ...
#     ... bash scripts/run_r12_data.sh write --strides 1,4,8,9,11,12,15,16,32,64 --out_root data/organic_steps >> ...
# Options that would change the cards, the workers or the mode (--worker..., --timing..., --selftest) are refused.
# Nothing is overwritten or deleted: a data folder that exists stops the stage that would write it. Folders named
# data/organic<S>.partial_<time> and files named rejected_* in data/organic_strides_work are left by a writing or a
# block that was stopped; no script reads them.
# Every line "exit code N" printed here is the exit code of the command named on that line.

STAGE="${1:-}"
shift || true
EXTRA=("$@")
FLASH_PY=/storage3/lauren/code/flashmd/.venv/bin/python
WATER_RUNS=/storage3/lauren/data/water
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') run_r12_data.sh ${STAGE:-(no stage)} ${EXTRA[*]} on $(hostname -s), cards ${WORKER_GPUS:-(none named)}, code version $CODE"
[ -f scripts/cards.sh ] && [ -f data/make_organic_strides.py ] && [ -f env_train.sh ] || { echo "run this from the repository root"; exit 1; }
[ -d results ] || { echo "there is no folder results/ here for the logs; nothing is started"; exit 1; }

if [ "$STAGE" = "timing" ] || [ "$STAGE" = "organic" ] || [ "$STAGE" = "write" ]; then
  [ -e data/organic8/train.xyz ] && [ -e data/organic8/val.xyz ] && [ -e data/organic8/test.xyz ] && [ -e data/organic8/manifest.json ] || { echo "data/organic8 is not complete"; exit 1; }
  # the built-in tests use the real first pair of the authors' file; it has to be the first pair of the file on this node
  head -38 data/organic8/train.xyz | cmp -s - checks/organic8_first_pair.xyz || { echo "the first two frames of data/organic8/train.xyz are not checks/organic8_first_pair.xyz; nothing is started"; exit 1; }
  for a in "${EXTRA[@]}"; do                              # the cards, the workers and the mode are this script's to set
    case "$a" in --worker*|--timing*|--selftest) echo "the option $a cannot be handed on; nothing is started"; exit 1 ;; esac
  done
  if [ "$STAGE" != "timing" ]; then
    for S in 4 16 32 64; do
      [ -e "data/organic$S" ] && { echo "data/organic$S exists; nothing is overwritten"; exit 1; }
    done
  fi
  if [ "$STAGE" != "write" ]; then
    [ -e "$FLASH_PY" ] || { echo "missing $FLASH_PY"; exit 1; }
    if [ "$(hostname -s)" != "torrnode15" ] && [ "${ANY_NODE:-0}" != "1" ]; then
      echo "the potential is in the cache of torrnode15; this is $(hostname -s). Nothing is started (ANY_NODE=1 to run here all the same)"; exit 1
    fi
    source scripts/cards.sh
    cards_free "${WORKER_GPUS:-}" || { echo "nothing is started. Name free cards: WORKER_GPUS=0,1,2,3,4 bash scripts/run_r12_data.sh $STAGE"; exit 1; }
  fi
  source env_train.sh >/dev/null 2>&1
  python -c "import numpy, ase, yaml" >/dev/null 2>&1 || { echo "the environment of env_train.sh does not provide numpy, ase and yaml; nothing is started"; exit 1; }
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
  export CUDA_DEVICE_ORDER=PCI_BUS_ID                     # the workers number the cards as nvidia-smi does, so the cards that were checked are the cards that are used
  CUDA_VISIBLE_DEVICES="" python data/make_organic_strides.py --selftest >> results/r12_data_selftest.log 2>&1
  rc=$?
  echo "$(date '+%F %T') built-in tests of data/make_organic_strides.py: exit code $rc"
  [ $rc -eq 0 ] || { echo "the built-in tests failed (see the end of results/r12_data_selftest.log); nothing further is run"; exit 1; }
  if [ "$STAGE" = "timing" ]; then
    CUDA_VISIBLE_DEVICES="" python data/make_organic_strides.py --timing 240 --timing_hottest 60 --worker_python "$FLASH_PY" \
        --worker_gpus "$WORKER_GPUS" --workers_per_gpu 3 "${EXTRA[@]}"
    rc=$?
    echo "$(date '+%F %T') timing: exit code $rc"
    exit $rc
  fi
  if [ "$STAGE" = "write" ]; then                         # no cards are named, so the program stops if a block is still to be computed
    CUDA_VISIBLE_DEVICES="" python data/make_organic_strides.py "${EXTRA[@]}"
    rc=$?
    echo "$(date '+%F %T') writing the organic data: exit code $rc"
    exit $rc
  fi
  CUDA_VISIBLE_DEVICES="" python data/make_organic_strides.py --worker_python "$FLASH_PY" \
      --worker_gpus "$WORKER_GPUS" --workers_per_gpu 3 "${EXTRA[@]}"
  rc=$?
  echo "$(date '+%F %T') organic data: exit code $rc"
  exit $rc

elif [ "$STAGE" = "water" ]; then
  [ "${#EXTRA[@]}" -eq 0 ] || { echo "the water stage takes no options"; exit 1; }
  for S in 8 32 64; do
    [ -e "data/water/pairs/${S}fs" ] && { echo "data/water/pairs/${S}fs exists; nothing is overwritten"; exit 1; }
  done
  [ -e data/water/pairs/16fs/manifest.json ] || { echo "data/water/pairs/16fs/manifest.json is missing: nothing to compare the new sets with"; exit 1; }
  [ -d "$WATER_RUNS" ] || { echo "the stored runs ($WATER_RUNS) are not on this node"; exit 1; }
  source env_train.sh >/dev/null 2>&1
  python -c "import numpy, ase, yaml" >/dev/null 2>&1 || { echo "the environment of env_train.sh does not provide numpy, ase and yaml; nothing is started"; exit 1; }
  python data/water/parse_runs.py "$WATER_RUNS" configs/flashmd_water16_scratch.yaml --strides 8 32 64 --out_root data/water/pairs
  rc=$?
  echo "$(date '+%F %T') water pairs: exit code $rc"
  [ $rc -eq 0 ] || exit 1
  # the new sets have to hold the same runs in each split and the same number of pairs as the 16 fs set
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
  [ $rc -eq 0 ] || exit 1
  # every new set against the stored runs, as scripts/water_finish.sh did for 1, 4 and 16 fs. The check prints
  # "ALL PASS" as its last line when it passes; its exit code does not say (it is 0 either way).
  bad=0
  for S in 8 32 64; do
    python checks/check_water_pairs.py "data/water/pairs/${S}fs" "$WATER_RUNS" > "data/water/pairs/${S}fs/pairs_check.txt" 2>&1
    cat "data/water/pairs/${S}fs/pairs_check.txt"
    if tail -1 "data/water/pairs/${S}fs/pairs_check.txt" | grep -qx "ALL PASS"; then
      echo "$(date '+%F %T') ${S} fs pairs against the stored runs: PASS"
    else
      echo "$(date '+%F %T') ${S} fs pairs against the stored runs: FAIL (see above; no model is to be trained on this set)"; bad=1
    fi
  done
  exit $bad

else
  echo "usage: [WORKER_GPUS=0,1,2,3,4] bash scripts/run_r12_data.sh timing|organic|write|water [options for data/make_organic_strides.py]"
  exit 1
fi
