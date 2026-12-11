#!/bin/bash
# A check of R11: the mistake of ONE step of each published FlashMD model (1, 4, 8, 16, 32, 64 fs) against exact
# dynamics over the same time. See eval/one_step_published_organic.py. Run from the repository root; logs are added
# to, never replaced (>>).
#
# The graphics cards are named every time, and a card that is not free (500 MiB or more in use) stops the stage
# before anything is started: other people use the nodes (cards 0 and 1 of torrnode7 are used by someone else).
#
#   on torrnode7 (the published models are in the cache on that node; one free graphics card, about 2 minutes):
#     tmux new-session -d -s r11s "MAIN_GPU=2 bash scripts/run_r11_one_step.sh model >> results/eval/run_r11_one_step.log 2>&1"
#   then on torrnode15 (PET-MAD is in the cache on that node; the free cards, a few minutes, most of it the programs starting):
#     tmux new-session -d -s r11x "WORKER_GPUS=0,1,2,3,4 bash scripts/run_r11_one_step.sh exact >> results/eval/run_r11_one_step.log 2>&1"
#
# Stage "model": one step of each model from R04's 126 starts -> results/eval/r11/one_step/model_states.npz
# Stage "exact": the exact state after 1, 4, 8, 16, 32 and 64 fs (63,000 steps of exact dynamics), the 1 fs and 4 fs
#                states advanced to 8 fs for a check (5,544 more steps), the potential energy of every model state
#                (756 evaluations), three checks and the comparison -> results/eval/r11/one_step/exact_states.npz and
#                one_step.json. Exit code 0: written, every check passed, every start used. 3: written, and a check
#                failed or could not be made. 2: written, checks passed, a start was left out for some step length.
#                1 or anything else: no result (a refusal, an error, or the built-in tests failed; the log says why).
# Nothing is overwritten: an output that exists stops the stage. Each attempt's worker logs get a folder of their own.
STAGE="${1:-}"
OUT=results/eval/r11/one_step
declare -A SHA=(                                          # as in scripts/run_r11.sh: the files R11 used
  [1]=b08c59c491e0cdc0fe2102a41f697487b8ba8ff90f497dc93dbb132cb2a5c5a7
  [4]=6cc9a7ee78b58b9a6b9485f9120025d6b07e1b0678f9e413323fb59d2ba061fd
  [8]=1eacc9e0573ce12bd9b49f3e10d0085161452535294fd901cfa886d3d241ec26
  [16]=e59885704b99c645ade104f735bf3ab70ec7ce666b6b9d521ab547b4f3e90b2f
  [32]=417dacec5480044d9bf150c492b1aac1f58095c1437791b14ef4656f4d81eb1e
  [64]=5ea1027bd38757644508130e2953a99bc6678b6322303763197bcaf79c72886a
)
FLASH_PY=/storage3/lauren/code/flashmd/.venv/bin/python
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID                       # the programs number the cards as nvidia-smi does, so the card that was checked is the card that is used
for f in results/eval/r04/trajectories.npz data/organic8/train.xyz data/organic8/test.xyz "$FLASH_PY"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') run_r11_one_step.sh ${STAGE:-(no stage)} on $(hostname -s), code version $CODE"
[ -f scripts/cards.sh ] || { echo "run this from the repository root"; exit 1; }
source scripts/cards.sh

# the one model file for a step length, with the expected sha256 (copied from scripts/run_r11.sh)
model_file() {
  mapfile -t FOUND < <(ls "$HF_HOME"/hub/models--lab-cosmo--flashmd/snapshots/*/flashmd_"$1"fs.pt 2>/dev/null | xargs -r -n 1 readlink -e | sort -u)
  if [ "${#FOUND[@]}" -ne 1 ]; then
    echo "expected exactly one flashmd_$1fs.pt in the cache on this node, found ${#FOUND[@]} different files: ${FOUND[*]:-none}" >&2
    return 1
  fi
  local got
  got=$(sha256sum "${FOUND[0]}" | cut -d' ' -f1)
  if [ "$got" != "${SHA[$1]}" ]; then
    echo "flashmd_$1fs.pt in the cache is not the expected file: sha256 $got, expected ${SHA[$1]}" >&2
    return 1
  fi
  echo "${FOUND[0]}"
}

if [ "$STAGE" = "model" ]; then
  [ -e "$OUT/model_states.npz" ] && { echo "$OUT/model_states.npz exists; nothing is overwritten"; exit 1; }
  [[ "${MAIN_GPU:-}" =~ ^[0-9]+$ ]] || { echo "name one free graphics card: MAIN_GPU=2 bash scripts/run_r11_one_step.sh model"; exit 1; }
  MAIN_GPU=$((10#$MAIN_GPU))                                # 05 is card 5, for the check and for the program alike
  cards_free "$MAIN_GPU" || { echo "nothing is started"; exit 1; }
  CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/one_step_published_organic.py --selftest >> results/eval/run_r11_one_step_selftest.log 2>&1
  rc=$?
  echo "$(date '+%F %T') built-in tests: exit code $rc"
  [ $rc -eq 0 ] || { echo "the built-in tests failed (see results/eval/run_r11_one_step_selftest.log); nothing further is run"; exit 1; }
  MODELS=()
  for S in 1 4 8 16 32 64; do
    F="$(model_file "$S")" || exit 1
    MODELS+=("$S=$F")
  done
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$MAIN_GPU" "$FLASH_PY" eval/one_step_published_organic.py --stage model \
      --models "${MODELS[@]}" --out_dir "$OUT"
  rc=$?
  echo "$(date '+%F %T') one model step: exit code $rc"
  exit $rc

elif [ "$STAGE" = "exact" ]; then
  [ -e "$OUT/model_states.npz" ] || { echo "run the model stage first ($OUT/model_states.npz is missing)"; exit 1; }
  for f in one_step.json exact_states.npz; do
    [ -e "$OUT/$f" ] && { echo "$OUT/$f exists; nothing is overwritten"; exit 1; }
  done
  cards_free "${WORKER_GPUS:-}" || { echo "nothing is started. Name free cards: WORKER_GPUS=0,1,2,3,4 bash scripts/run_r11_one_step.sh exact"; exit 1; }
  source env_train.sh >/dev/null 2>&1
  CUDA_VISIBLE_DEVICES="" python eval/one_step_published_organic.py --selftest >> results/eval/run_r11_one_step_selftest.log 2>&1
  rc=$?
  echo "$(date '+%F %T') built-in tests in this environment: exit code $rc"
  [ $rc -eq 0 ] || { echo "the built-in tests failed (see results/eval/run_r11_one_step_selftest.log); nothing further is run"; exit 1; }
  CUDA_VISIBLE_DEVICES="" python eval/one_step_published_organic.py --stage exact --out_dir "$OUT" --r11 results/eval/r11 \
      --worker_python "$FLASH_PY" --worker_gpus "$WORKER_GPUS" --workers_per_gpu 3
  rc=$?
  echo "$(date '+%F %T') exact states and comparison: exit code $rc"
  exit $rc

else
  echo "usage: bash scripts/run_r11_one_step.sh model|exact"
  exit 1
fi
