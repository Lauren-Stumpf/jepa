#!/usr/bin/env bash
# R16: the energy of the eleven step models' rollouts, and three things about their bonds (experiments/R16/card.md).
# Run from the repository root (/storage3/lauren/code/jepa) in bash, by hand, one stage at a time. Nothing here
# trains, runs or changes a model: it reads what R15 stored (results/eval/r15/steps_<model>.npz) and the true paths
# of R14, and writes into results/eval/r16/.
#
#   bash scripts/run_steps_energy.sh selftest
#       the tests of the code, on made-up data (no model, no PET-MAD, no card).
#   bash scripts/run_steps_energy.sh bonds
#       processors only: the error against how far a bond is stretched, the error by type of bond (with how common
#       each type is in the training frames, data/organic_steps/organic8/train.xyz) and the first bond to break.
#       Writes results/eval/r16/steps_bonds.json and its lines into results/eval/r16/steps_bonds.log.
#       TRAIN_XYZ= bash scripts/run_steps_energy.sh bonds    goes without the training frames.
#   bash scripts/run_steps_energy.sh energy <cards>
#       graphics cards: the potential energy of every state read comes from PET-MAD 1.0.0, in worker processes of the
#       FlashMD environment, three per card. <cards> are indices separated by commas (for example 0,1,2,3). The
#       cluster is shared: read the cards first (nvidia-smi) and name only free ones; the stage looks again and
#       starts nothing if a named card has 500 MiB or more in use. Writes results/eval/r16/steps_energy.json and
#       results/eval/r16/steps_energy.log. It runs for a while: start it in a tmux session, for example
#         tmux new-session -d -s energy_steps "bash scripts/run_steps_energy.sh energy 0,1,2,3 > results/eval/r16_energy_stage.out 2>&1"
#       A folder results/eval/r16/steps_energy.lock marks a run that is going (also from the other node).
#
# Both stages refuse unless all eleven runs of R15 are there and none of them is still being measured, and refuse to
# write over a result that exists. The exit code printed at the end of each log is the program's (energy: 1 if the
# check on the true path's own energy fails; the result file is written all the same and says so).
set -uo pipefail
STAGE="${1:-}"
shift || true
ALL=(1 4 8 9 11 12 15 16 32 64 1c)
IN=results/eval/r15
OUT=results/eval/r16
TRUTH=results/eval/r14/organic_truth.npz
TRAIN_XYZ="${TRAIN_XYZ-data/organic_steps/organic8/train.xyz}"      # set but empty: the bond types of the training frames are not counted
FLASH_PY=/storage3/lauren/code/flashmd/.venv/bin/python
tag_of() { if [ "$1" = "1c" ]; then echo "1fs_change"; else echo "${1}fs"; fi; }

[ -f scripts/cards.sh ] && [ -f eval/steps_energy_organic.py ] && [ -f checks/test_steps_energy.py ] && [ -f env_train.sh ] || { echo "run this from the repository root"; exit 1; }
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') run_steps_energy.sh ${STAGE:-(no stage)} $* on $(hostname -s), code version $CODE"
source env_train.sh >/dev/null 2>&1
python -c "import numpy, ase" >/dev/null 2>&1 || { echo "the environment of env_train.sh does not provide numpy and ase; nothing is started"; exit 1; }
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID            # the cards are numbered as nvidia-smi numbers them
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"     # as env.sh: where the PET-MAD checkpoint is kept

runs() {                                       # fills RUNS with the eleven runs of R15; prints why not
  RUNS=()
  local m f
  for m in "${ALL[@]}"; do
    f="$IN/steps_$(tag_of "$m").npz"
    [ -f "$f" ] || { echo "$f is missing: R16 reads all eleven runs of R15"; return 1; }
    if tmux has-session -t "=measure_$(tag_of "$m")" 2>/dev/null || [ -e "$IN/steps_$(tag_of "$m").lock" ]; then echo "the run $f is still being measured"; return 1; fi
    RUNS+=("$f")
  done
  [ -f "$TRUTH" ] || { echo "$TRUTH (the true paths of R14) is missing"; return 1; }
}

if [ "$STAGE" = "selftest" ]; then
  rc=0
  for t in "checks/test_steps_energy.py" "checks/test_steps_measure.py"; do
    CUDA_VISIBLE_DEVICES="" python $t > "/tmp/steps_energy_selftest_$$.log" 2>&1; r=$?
    echo "$t: exit code $r; last line: $(tail -n 1 "/tmp/steps_energy_selftest_$$.log")"
    [ $r -eq 0 ] || { rc=1; grep -v "^PASS" "/tmp/steps_energy_selftest_$$.log" | tail -n 30; }
  done
  rm -f "/tmp/steps_energy_selftest_$$.log"
  echo "$(date '+%F %T') selftest: exit code $rc"; exit $rc

elif [ "$STAGE" = "bonds" ]; then
  runs || { echo "nothing is analysed"; exit 1; }
  [ -z "$TRAIN_XYZ" ] || [ -f "$TRAIN_XYZ" ] || { echo "$TRAIN_XYZ (the training frames) is missing; nothing is analysed (TRAIN_XYZ= goes without them)"; exit 1; }
  mkdir -p "$OUT"
  [ ! -e "$OUT/steps_bonds.json" ] || { echo "$OUT/steps_bonds.json exists; nothing is overwritten"; exit 1; }
  { echo "== $(date '+%F %T') bonds on $(hostname -s), code version $CODE, training frames: ${TRAIN_XYZ:-not counted}"
    CUDA_VISIBLE_DEVICES="" python eval/steps_energy_organic.py --what bonds --truth "$TRUTH" --runs "${RUNS[@]}" --out "$OUT/steps_bonds.json" --workers 16 ${TRAIN_XYZ:+--train_xyz "$TRAIN_XYZ"}; } 2>&1 | tee -a "$OUT/steps_bonds.log"
  rc=${PIPESTATUS[0]}
  echo "$(date '+%F %T') bonds: exit code $rc" | tee -a "$OUT/steps_bonds.log"; exit $rc

elif [ "$STAGE" = "energy" ]; then
  CARDS="${1:-}"
  runs || { echo "nothing is started"; exit 1; }
  [ -x "$FLASH_PY" ] || { echo "$FLASH_PY (the python of the PET-MAD workers) is missing; nothing is started"; exit 1; }
  ls "$HOME"/.cache/pet-mad/*1.0.0* >/dev/null 2>&1 || { echo "PET-MAD 1.0.0 is not in $HOME/.cache/pet-mad on this node; it would be downloaded. Nothing is started"; exit 1; }
  source scripts/cards.sh
  cards_free "$CARDS" || { echo "nothing is started"; exit 1; }
  mkdir -p "$OUT"
  [ ! -e "$OUT/steps_energy.json" ] || { echo "$OUT/steps_energy.json exists; nothing is overwritten and nothing is started"; exit 1; }
  mkdir "$OUT/steps_energy.lock" 2>/dev/null || { echo "$OUT/steps_energy.lock exists: an energy run is going (on $(cat "$OUT/steps_energy.lock/host" 2>/dev/null || echo "an unknown node")), or one was killed without tidying up. Look at that node (tmux ls; nvidia-smi); if no run is going, remove the folder $OUT/steps_energy.lock by hand. Nothing is started"; exit 1; }
  hostname -s > "$OUT/steps_energy.lock/host"
  echo "== $(date '+%F %T') energy on $(hostname -s), cards $CARDS, code version $CODE" >> "$OUT/steps_energy.log"
  CUDA_VISIBLE_DEVICES="" python eval/steps_energy_organic.py --what energy --truth "$TRUTH" --runs "${RUNS[@]}" --out "$OUT/steps_energy.json" --workers 16 \
      --worker_python "$FLASH_PY" --worker_gpus "$CARDS" --workers_per_gpu 3 >> "$OUT/steps_energy.log" 2>&1 &
  pid=$!
  # if this script is stopped, the program is stopped with it (its workers end when their pipes close), and only then is the lock taken away
  trap 'kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rm -rf "$OUT/steps_energy.lock"' EXIT
  trap 'exit 143' TERM INT HUP
  wait "$pid"
  rc=$?
  echo "$(date '+%F %T') energy: exit code $rc" | tee -a "$OUT/steps_energy.log"; exit $rc

else
  echo "usage: bash scripts/run_steps_energy.sh selftest | bonds | energy <cards>"; exit 1
fi
