#!/usr/bin/env bash
# R16: the energy of the eleven step models' rollouts, and three things about their bonds (experiments/R16/card.md).
# Run from the repository root (/storage3/lauren/code/jepa) in bash, by hand, one stage at a time. Nothing here
# trains, runs or changes a model: it reads what R15 stored (results/eval/r15/steps_<model>.npz) and the true paths
# of R14, and writes into results/eval/r16/ only.
#
#   bash scripts/run_steps_energy.sh selftest
#       the tests of the code, on made-up data (no model, no PET-MAD, no card; about three minutes).
#   bash scripts/run_steps_energy.sh bonds
#       processors only: the error against how far a bond is stretched, the error by type of bond (with how common
#       each type is in the training frames, data/organic_steps/organic8/train.xyz) and the first bond to break.
#       Writes results/eval/r16/steps_bonds.json and its lines into results/eval/r16/steps_bonds.log.
#       TRAIN_XYZ= bash scripts/run_steps_energy.sh bonds    goes without the training frames.
#   bash scripts/run_steps_energy.sh energy <cards>
#       graphics cards: the potential energy of every state read comes from PET-MAD 1.0.0, in worker processes of the
#       FlashMD environment, three per card. <cards> is ONE word: indices separated by commas (for example 0,1,2,3).
#       The cluster is shared: read the cards first (nvidia-smi) and name only free ones; the stage looks again and
#       starts nothing if a named card has 500 MiB or more in use. Writes results/eval/r16/steps_energy.json and
#       results/eval/r16/steps_energy.log. It runs for a while: start it in a tmux session, for example
#         tmux new-session -d -s energy_steps "bash scripts/run_steps_energy.sh energy 0,1,2,3 > results/eval/r16/steps_energy_stage.out 2>&1"
#       (results/eval/r16 is there once the bonds stage has run; otherwise make it first).
#       PET-MAD is read from the Hugging Face cache of the node and nothing is downloaded (HF_HUB_OFFLINE=1). Every
#       time pet_mad builds its calculator it rewrites a model file in a cache folder; by default that folder is
#       shared by all PET-MAD jobs of the user (~/.cache/pet-mad, on the network home). This stage gives its workers
#       a cache folder of their own, results/eval/r16/pet_mad_cache/<node>, so that no other job's file is touched
#       (the convention of scripts/run_paper_water.sh since 19 Dec; the workers of one pool start one after another).
#
# Both stages refuse unless all eleven runs of R15 are there and none of them is still being measured, refuse to
# write over a result that exists, and mark a run that is going with a folder results/eval/r16/steps_<stage>.lock
# (also seen from the other node). Exit codes, printed at the end of each log: 0 done; 1 refused, or stopped with an
# error; 3 (energy) the check on the true path's own energy failed: the result file holds the check only and no
# state of any model was sent to PET-MAD (move that file away before another run: a result that exists is not
# overwritten); 143 the stage was stopped from outside (its log then ends with "stopped before it finished").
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

[ -f scripts/cards.sh ] && [ -f eval/steps_energy_organic.py ] && [ -f checks/test_steps_energy.py ] && [ -f checks/test_steps_energy_world.py ] && [ -f env_train.sh ] || { echo "run this from the repository root"; exit 1; }
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
HOST="$(hostname -s)"
echo "== $(date '+%F %T') run_steps_energy.sh ${STAGE:-(no stage)} $* on $HOST, code version $CODE"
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

take_lock() {                                  # $1: bonds or energy. Makes the lock folder or prints why not
  mkdir -p "$OUT"
  mkdir "$OUT/steps_$1.lock" 2>/dev/null || { echo "$OUT/steps_$1.lock exists: a $1 run is going (on $(cat "$OUT/steps_$1.lock/host" 2>/dev/null || echo "an unknown node")), or one was killed without tidying up. Look at that node (tmux ls; nvidia-smi); if no run is going, remove the folder $OUT/steps_$1.lock by hand. Nothing is started"; return 1; }
  echo "$HOST" > "$OUT/steps_$1.lock/host"
}

if [ "$STAGE" = "selftest" ]; then
  rc=0
  for t in "checks/test_steps_energy.py" "checks/test_steps_energy_world.py" "checks/test_steps_measure.py"; do
    CUDA_VISIBLE_DEVICES="" python -W ignore $t > "/tmp/steps_energy_selftest_$$.log" 2>&1; r=$?
    echo "$t: exit code $r; $(grep -c '^PASS' "/tmp/steps_energy_selftest_$$.log") checks passed; last line: $(tail -n 1 "/tmp/steps_energy_selftest_$$.log")"
    [ $r -eq 0 ] || { rc=1; grep -v "^PASS" "/tmp/steps_energy_selftest_$$.log" | tail -n 30; }
  done
  rm -f "/tmp/steps_energy_selftest_$$.log"
  echo "$(date '+%F %T') selftest: exit code $rc"; exit $rc

elif [ "$STAGE" = "bonds" ]; then
  [ $# -eq 0 ] || { echo "bonds takes no argument (got: $*); nothing is analysed"; exit 1; }
  runs || { echo "nothing is analysed"; exit 1; }
  [ -z "$TRAIN_XYZ" ] || [ -f "$TRAIN_XYZ" ] || { echo "$TRAIN_XYZ (the training frames) is missing; nothing is analysed (TRAIN_XYZ= goes without them)"; exit 1; }
  [ ! -e "$OUT/steps_bonds.json" ] || { echo "$OUT/steps_bonds.json exists; nothing is overwritten"; exit 1; }
  take_lock bonds || exit 1
  echo "== $(date '+%F %T') bonds on $HOST, code version $CODE, training frames: ${TRAIN_XYZ:-not counted}" >> "$OUT/steps_bonds.log"
  CUDA_VISIBLE_DEVICES="" python eval/steps_energy_organic.py --what bonds --truth "$TRUTH" --runs "${RUNS[@]}" --out "$OUT/steps_bonds.json" --workers 16 ${TRAIN_XYZ:+--train_xyz "$TRAIN_XYZ"} >> "$OUT/steps_bonds.log" 2>&1 &
  pid=$!
  # if this script is stopped, the program is stopped with it, a line says so in the log, and only then is the lock taken away
  trap 'kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; [ -n "${rc:-}" ] || echo "$(date "+%F %T") bonds: stopped before it finished" >> "$OUT/steps_bonds.log"; rm -rf "$OUT/steps_bonds.lock"' EXIT
  trap 'exit 143' TERM INT HUP
  wait "$pid"
  rc=$?
  echo "$(date '+%F %T') bonds: exit code $rc" | tee -a "$OUT/steps_bonds.log"; exit $rc

elif [ "$STAGE" = "energy" ]; then
  CARDS="${1:-}"
  [ $# -eq 1 ] || { echo "energy takes the cards as ONE word, indices separated by commas, for example 0,1,2,3 (got $# words: $*); nothing is started"; exit 1; }
  runs || { echo "nothing is started"; exit 1; }
  [ -x "$FLASH_PY" ] || { echo "$FLASH_PY (the python of the PET-MAD workers) is missing; nothing is started"; exit 1; }
  export HF_HUB_OFFLINE=1                      # nothing is downloaded: what is not in the cache of the node stops the workers
  [ -d "$HF_HOME/hub/models--lab-cosmo--pet-mad" ] || { echo "PET-MAD is not in the Hugging Face cache of $HOST ($HF_HOME/hub/models--lab-cosmo--pet-mad); nothing is downloaded and nothing is started"; exit 1; }
  source scripts/cards.sh
  cards_free "$CARDS" || { echo "nothing is started"; exit 1; }
  [ ! -e "$OUT/steps_energy.json" ] || { echo "$OUT/steps_energy.json exists; nothing is overwritten and nothing is started"; exit 1; }
  take_lock energy || exit 1
  CACHE="$(pwd -P)/$OUT/pet_mad_cache/$HOST"   # absolute: a relative XDG_CACHE_HOME is ignored without a word
  mkdir -p "$CACHE" || { echo "cannot create $CACHE; nothing is started"; rm -rf "$OUT/steps_energy.lock"; exit 1; }
  echo "== $(date '+%F %T') energy on $HOST, cards $CARDS, code version $CODE, pet_mad's cache $CACHE" >> "$OUT/steps_energy.log"
  XDG_CACHE_HOME="$CACHE" CUDA_VISIBLE_DEVICES="" python eval/steps_energy_organic.py --what energy --truth "$TRUTH" --runs "${RUNS[@]}" --out "$OUT/steps_energy.json" --workers 16 \
      --worker_python "$FLASH_PY" --worker_gpus "$CARDS" --workers_per_gpu 3 >> "$OUT/steps_energy.log" 2>&1 &
  pid=$!
  # if this script is stopped, the program is stopped with it (its workers end when their pipes close), a line says so in the log, and only then is the lock taken away
  trap 'kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; [ -n "${rc:-}" ] || echo "$(date "+%F %T") energy: stopped before it finished" >> "$OUT/steps_energy.log"; rm -rf "$OUT/steps_energy.lock"' EXIT
  trap 'exit 143' TERM INT HUP
  wait "$pid"
  rc=$?
  echo "$(date '+%F %T') energy: exit code $rc" | tee -a "$OUT/steps_energy.log"; exit $rc

else
  echo "usage: bash scripts/run_steps_energy.sh selftest | bonds | energy <cards, one word, for example 0,1,2,3>"; exit 1
fi
