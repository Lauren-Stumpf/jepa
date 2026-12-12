#!/bin/bash
# Experiment "lean and runaways": ONE step of our own models from true states, with the exact state and the energies.
# See experiments/lean_and_runaways/card.md, eval/one_step_own_organic.py and eval/one_step_own_water.py.
# Run from the repository root; logs are added to, never replaced (>>).
#
# The graphics cards are named every time, and a card that is not free (500 MiB or more in use) stops the stage
# before anything is started: other people use the nodes.
#
#   organic (torrnode7: our models are on the shared disk, and PET-MAD was seen in that node's cache on 12 Dec 2026
#   (models--lab-cosmo--pet-mad under $HF_HOME/hub); on a node without it the workers would try to download it.
#   A few minutes, most of it programs starting):
#     tmux new-session -d -s lean_o "MAIN_GPU=2 WORKER_GPUS=3,4,5 bash scripts/run_lean_one_step.sh organic >> results/eval/run_lean_one_step.log 2>&1"
#   water (one free card for the models; the exact water dynamics runs on processor cores, WORKERS of them, default 24):
#     tmux new-session -d -s lean_w "MAIN_GPU=2 bash scripts/run_lean_one_step.sh water >> results/eval/run_lean_one_step.log 2>&1"
#
# Stage "organic": one step of the full 8 fs model and of the three trainings on a tenth of the data from R04's 126
#                  starts; the potential energy of every state (126 x 6 evaluations with PET-MAD)
#                  -> results/eval/lean_and_runaways/one_step_own.npz, then the measures -> own_one_step.json
# Stage "water":   one step of the 16 fs and 4 fs models and of the three 16 fs trainings on a tenth of the data from
#                  stored states of the test runs; the exact state after 4 and 16 fs; the potential energies
#                  -> results/eval/lean_and_runaways/one_step_own_water.npz, then the measures -> own_one_step_water.json
# Exit code of a stage: that of its program (0: written, every check passed, every model state a number; 3: written,
# a check failed or was not made; 2: written, a model state is not a number), or 1 for a refusal, an error, failed
# built-in tests or a failed last step (the measures). Nothing is overwritten: an output that exists stops the stage.
STAGE="${1:-}"
OUT=results/eval/lean_and_runaways
FLASH_PY="${FLASH_PY:-/storage3/lauren/code/flashmd/.venv/bin/python}"
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID                       # the programs number the cards as nvidia-smi does, so the card that was checked is the card that is used
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') run_lean_one_step.sh ${STAGE:-(no stage)} on $(hostname -s), code version $CODE"
[ -f scripts/cards.sh ] || { echo "run this from the repository root"; exit 1; }
source scripts/cards.sh

# "label=model=config" for a run folder and a config name; stops if a file is missing
model_arg() {
  local m="results/runs/$2/model.pt" c="configs/$2.yaml"
  [ -f "$m" ] || { echo "missing $m" >&2; return 1; }
  [ -f "$c" ] || { echo "missing $c" >&2; return 1; }
  echo "$1=$m=$c"
}

selftests() {                                             # in the environment that is active, without a graphics card
  local f rc
  echo "== $(date '+%F %T') $STAGE on $(hostname -s), code version $CODE" >> results/eval/run_lean_one_step_selftest.log
  for f in "$@"; do
    CUDA_VISIBLE_DEVICES="" python "eval/$f.py" --selftest >> results/eval/run_lean_one_step_selftest.log 2>&1
    rc=$?
    echo "$(date '+%F %T') built-in tests of $f: exit code $rc"
    [ $rc -eq 0 ] || { echo "the built-in tests failed (see results/eval/run_lean_one_step_selftest.log); nothing further is run"; return 1; }
  done
}

# after "source env_train.sh": stop unless the training environment is really active (the built-in tests alone
# would also pass with another python that has numpy)
training_env() {
  python -c "import metatrain, torch" >/dev/null 2>&1 || { echo "the training environment is not active after 'source env_train.sh' (python cannot import metatrain and torch); nothing is started"; return 1; }
  [ -f scripts/cards.sh ] || { echo "env_train.sh changed the working directory; nothing is started"; return 1; }
}

# one start of a stage at a time: a second start while the first runs stops here (the lock is released when this script ends)
one_at_a_time() {
  mkdir -p "$OUT" || { echo "cannot create $OUT; nothing is started"; return 1; }
  if command -v flock >/dev/null; then
    exec 9>"$OUT/.lock_$STAGE" || { echo "cannot write in $OUT; nothing is started"; return 1; }
    flock -n 9 || { echo "another start of the $STAGE stage is running (lock $OUT/.lock_$STAGE); nothing is started"; return 1; }
  else
    echo "note: flock is not installed, so two starts at the same moment are not prevented"
  fi
}

measures() {                                              # $1 the file of states, $2 the result; $3 the exit code of the stage so far
  python eval/lean_and_runaways_organic.py --one_step_own "$1" --out "$2"
  local rc=$?
  echo "$(date '+%F %T') measures: exit code $rc"
  [ $rc -eq 0 ] || exit 1
  exit "$3"
}

if [ "$STAGE" = "organic" ]; then
  for f in one_step_own.npz one_step_own.npz.json own_one_step.json; do
    [ -e "$OUT/$f" ] && { echo "$OUT/$f exists; nothing is overwritten"; exit 1; }
  done
  for f in results/eval/r04/trajectories.npz data/organic8/train.xyz data/organic8/test.xyz "$FLASH_PY"; do
    [ -e "$f" ] || { echo "missing $f"; exit 1; }
  done
  [[ "${MAIN_GPU:-}" =~ ^[0-9]+$ ]] || { echo "name one free card for the models and free cards for the workers: MAIN_GPU=2 WORKER_GPUS=3,4,5 bash scripts/run_lean_one_step.sh organic"; exit 1; }
  MAIN_GPU=$((10#$MAIN_GPU))
  [ -n "${WORKER_GPUS:-}" ] || { echo "name free cards for the workers: MAIN_GPU=2 WORKER_GPUS=3,4,5 bash scripts/run_lean_one_step.sh organic"; exit 1; }
  cards_free "$MAIN_GPU,$WORKER_GPUS" || { echo "nothing is started (the card for the models must be free and must not be one of the workers' cards)"; exit 1; }
  MODELS=()
  for pair in "full flashmd_organic8_scratch" "tenth_s0 flashmd_organic8_scratch_10pct_s0" "tenth_s1 flashmd_organic8_scratch_10pct_s1" "tenth_s2 flashmd_organic8_scratch_10pct_s2"; do
    set -- $pair
    A="$(model_arg "$1" "$2")" || exit 1
    MODELS+=("$A")
  done
  one_at_a_time || exit 1
  source env_train.sh >/dev/null 2>&1
  training_env || exit 1
  selftests lean_and_runaways_organic one_step_own_organic || exit 1
  CUDA_VISIBLE_DEVICES="$MAIN_GPU" python eval/one_step_own_organic.py --out "$OUT/one_step_own.npz" --reference full --models "${MODELS[@]}" \
      --worker_python "$FLASH_PY" --worker_gpus "$WORKER_GPUS" --workers_per_gpu 3
  rc=$?
  echo "$(date '+%F %T') one step of our organic models: exit code $rc"
  [ -e "$OUT/one_step_own.npz" ] || exit 1
  measures "$OUT/one_step_own.npz" "$OUT/own_one_step.json" "$rc"

elif [ "$STAGE" = "water" ]; then
  for f in one_step_own_water.npz one_step_own_water.npz.json own_one_step_water.json; do
    [ -e "$OUT/$f" ] && { echo "$OUT/$f exists; nothing is overwritten"; exit 1; }
  done
  for f in data/water/pairs/16fs/manifest.json "${RUNS_ROOT:-/storage3/lauren/data/water}"; do
    [ -e "$f" ] || { echo "missing $f"; exit 1; }
  done
  [[ "${MAIN_GPU:-}" =~ ^[0-9]+$ ]] || { echo "name one free card for the models: MAIN_GPU=2 bash scripts/run_lean_one_step.sh water"; exit 1; }
  MAIN_GPU=$((10#$MAIN_GPU))
  cards_free "$MAIN_GPU" || { echo "nothing is started"; exit 1; }
  MODELS=()
  for pair in "full16 flashmd_water16_scratch" "full4 flashmd_water4_scratch" "tenth16_s0 flashmd_water16_scratch_10pct_s0" "tenth16_s1 flashmd_water16_scratch_10pct_s1" "tenth16_s2 flashmd_water16_scratch_10pct_s2"; do
    set -- $pair
    A="$(model_arg "$1" "$2")" || exit 1
    MODELS+=("$A")
  done
  one_at_a_time || exit 1
  source env_train.sh >/dev/null 2>&1
  training_env || exit 1
  command -v i-pi-driver >/dev/null || { echo "i-pi-driver is not on PATH after env_train.sh; nothing is started"; exit 1; }
  selftests lean_and_runaways_organic one_step_own_organic one_step_own_water || exit 1
  CUDA_VISIBLE_DEVICES="$MAIN_GPU" python eval/one_step_own_water.py --out "$OUT/one_step_own_water.npz" --reference full16 --models "${MODELS[@]}" \
      --runs_root "${RUNS_ROOT:-/storage3/lauren/data/water}" --workers "${WORKERS:-24}"
  rc=$?
  echo "$(date '+%F %T') one step of our water models: exit code $rc"
  [ -e "$OUT/one_step_own_water.npz" ] || exit 1
  measures "$OUT/one_step_own_water.npz" "$OUT/own_one_step_water.json" "$rc"

else
  echo "usage: MAIN_GPU=<card> WORKER_GPUS=<cards> bash scripts/run_lean_one_step.sh organic   or   MAIN_GPU=<card> bash scripts/run_lean_one_step.sh water"
  exit 1
fi
