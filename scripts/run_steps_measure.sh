#!/usr/bin/env bash
# R15: the measurement of the trained step models (experiments/R15/card.md). Run from the repository root
# (/storage3/lauren/code/jepa) in bash, by hand, one stage at a time. Nothing here trains or changes a model.
#
#   bash scripts/run_steps_measure.sh selftest
#       the tests of the measurement code, on made-up data (no model, no card).
#   bash scripts/run_steps_measure.sh timing <model>:<card>
#       the first 4 starts only, to see how long a model's run takes; writes results/eval/r15/timing_<model>.npz
#       (overwritten each time, never read by the analysis).
#   bash scripts/run_steps_measure.sh run <model>:<card> [<model>:<card> ...]
#       single steps and rollouts of each named model on its card, each in its own tmux session
#       (measure_<model>), log results/eval/r15/steps_<model>.log, output results/eval/r15/steps_<model>.npz.
#       Models: 1 4 8 9 11 12 15 16 32 64 and 1c (the 1 fs model that predicts the change of momentum).
#       A model is started only if its training is finished (results/runs/<name>/model.pt exists, the last line of
#       its supervisor.log says "finished", whichever node trained it, and no session train_<name> runs on this
#       node), its output does not exist yet, no other run of it is going (a folder steps_<model>.lock marks one,
#       also from the other node) and its card is free. The cluster is shared: read the cards first (nvidia-smi)
#       and name only free ones. If any named model cannot be started, nothing is started.
#   bash scripts/run_steps_measure.sh analyse
#       the numbers of the four predictions from all eleven runs: results/eval/r15/steps.json and the lines
#       printed into results/eval/r15/steps_analyse.log. Refuses unless all eleven runs are there and passed
#       their own checks. No card. A model whose run cannot be used (its own checks failed, and the reason is
#       understood) is left out by name: LEAVE_OUT="64" bash scripts/run_steps_measure.sh analyse. A prediction
#       that needs a model that is left out then says "no reading".
#       A later analysis of the same runs (code that gives more numbers) gets its own name and never replaces
#       steps.json: ANALYSIS_NAME=steps_look bash scripts/run_steps_measure.sh analyse writes
#       results/eval/r15/steps_look.json and steps_look_analyse.log.
#   ANALYSIS_NAME=steps_look bash scripts/run_steps_measure.sh same
#       checks that everything steps.json holds is in the later analysis unchanged (checks/compare_steps_json.py);
#       reads the two files and writes nothing but its lines into the later analysis's log.
#
# Every model gets the same true states (results/eval/r14/organic_truth.npz, R14), the same start times and the
# same total time; see eval/steps_run_organic.py. The exit code printed at the end of each log is the program's.
set -uo pipefail
STAGE="${1:-}"
shift || true
ALL=(1 4 8 9 11 12 15 16 32 64 1c)
OUT=results/eval/r15
TRUTH=results/eval/r14/organic_truth.npz
name_of() { if [ "$1" = "1c" ]; then echo "flashmd_organic1_steps_change"; else echo "flashmd_organic${1}_steps"; fi; }
tag_of() { if [ "$1" = "1c" ]; then echo "1fs_change"; else echo "${1}fs"; fi; }

[ -f scripts/cards.sh ] && [ -f eval/steps_run_organic.py ] && [ -f eval/steps_analyse_organic.py ] && [ -f checks/compare_steps_json.py ] && [ -f env_train.sh ] || { echo "run this from the repository root"; exit 1; }
REPO="$(pwd)"
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') run_steps_measure.sh ${STAGE:-(no stage)} $* on $(hostname -s), code version $CODE"
source env_train.sh >/dev/null 2>&1
python -c "import numpy, ase, yaml" >/dev/null 2>&1 || { echo "the environment of env_train.sh does not provide numpy, ase and yaml; nothing is started"; exit 1; }
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID            # the cards are numbered as nvidia-smi numbers them

parse() {                                      # fills MODELS and GPUS from <model>:<card> arguments
  MODELS=(); GPUS=()
  local a m g
  for a in "$@"; do
    [[ "$a" =~ ^(1c|[0-9]+):([0-9]+)$ ]] || { echo "'$a' is not <model>:<card> (models: ${ALL[*]})"; return 1; }
    m="${BASH_REMATCH[1]}"; g="$((10#${BASH_REMATCH[2]}))"
    [[ " ${ALL[*]} " == *" $m "* ]] || { echo "there is no model '$m' in this set (models: ${ALL[*]})"; return 1; }
    MODELS+=("$m"); GPUS+=("$g")
  done
  [ "${#MODELS[@]}" -gt 0 ] || { echo "name at least one <model>:<card>"; return 1; }
  [ "$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l)" -eq "${#GPUS[@]}" ] || { echo "a card is named twice: ${GPUS[*]}"; return 1; }
  [ "$(printf '%s\n' "${MODELS[@]}" | sort -u | wc -l)" -eq "${#MODELS[@]}" ] || { echo "a model is named twice: ${MODELS[*]}"; return 1; }
}

ready() {                                      # can this model be measured? prints why not
  local m="$1" name; name="$(name_of "$m")"
  [ -f "results/runs/$name/model.pt" ] || { echo "$name: results/runs/$name/model.pt is not there (the training has not finished)"; return 1; }
  tail -n 1 "results/runs/$name/supervisor.log" 2>/dev/null | grep -q " finished: " || { echo "$name: the last line of results/runs/$name/supervisor.log does not say that the training finished"; return 1; }
  [ -f "configs/$name.yaml" ] || { echo "configs/$name.yaml is missing"; return 1; }
  if tmux has-session -t "=train_$name" 2>/dev/null; then echo "$name: its training session is still running on this node"; return 1; fi
  [ -f "$TRUTH" ] || { echo "$TRUTH (the true paths of R14) is missing"; return 1; }
}

if [ "$STAGE" = "selftest" ]; then
  rc=0
  for t in "eval/steps_run_organic.py --selftest" "checks/test_steps_measure.py" "checks/test_vibrations.py" "checks/test_vib_cycle_times.py" "checks/compare_steps_json.py --selftest"; do
    CUDA_VISIBLE_DEVICES="" python $t > "/tmp/steps_measure_selftest_$$.log" 2>&1; r=$?
    echo "$t: exit code $r; last line: $(tail -n 1 "/tmp/steps_measure_selftest_$$.log")"
    [ $r -eq 0 ] || { rc=1; tail -n 30 "/tmp/steps_measure_selftest_$$.log"; }
  done
  rm -f "/tmp/steps_measure_selftest_$$.log"
  echo "$(date '+%F %T') selftest: exit code $rc"; exit $rc

elif [ "$STAGE" = "timing" ]; then
  parse "$@" || exit 1
  [ "${#MODELS[@]}" -eq 1 ] || { echo "timing takes one <model>:<card>"; exit 1; }
  m="${MODELS[0]}"; G="${GPUS[0]}"; name="$(name_of "$m")"
  ready "$m" || exit 1
  source scripts/cards.sh
  cards_free "$G" || { echo "nothing is started"; exit 1; }
  mkdir -p "$OUT"
  T="$OUT/timing_$(tag_of "$m").npz"; rm -f "$T"
  CUDA_VISIBLE_DEVICES="$G" python eval/steps_run_organic.py --truth "$TRUTH" --model "results/runs/$name/model.pt" --config "configs/$name.yaml" --max_starts 4 --out "$T"
  rc=$?
  echo "$(date '+%F %T') timing of $name on 4 of the 126 starts: exit code $rc (the full run takes about 32 times as long)"; exit $rc

elif [ "$STAGE" = "run" ]; then
  parse "$@" || exit 1
  source scripts/cards.sh
  mkdir -p "$OUT"
  for k in "${!MODELS[@]}"; do
    m="${MODELS[$k]}"; tag="$(tag_of "$m")"
    ready "$m" || { echo "nothing is started"; exit 1; }
    [ ! -e "$OUT/steps_$tag.npz" ] || { echo "$OUT/steps_$tag.npz exists; nothing is overwritten and nothing is started"; exit 1; }
    if tmux has-session -t "=measure_$tag" 2>/dev/null; then echo "the session measure_$tag is already running; nothing is started"; exit 1; fi
    [ ! -e "$OUT/steps_$tag.lock" ] || { echo "$OUT/steps_$tag.lock exists: a run of this model is going (on $(cat "$OUT/steps_$tag.lock/host" 2>/dev/null || echo "an unknown node")), or one was killed without tidying up. Look at that node (tmux ls; nvidia-smi); if no run of it is going, remove the folder $OUT/steps_$tag.lock by hand. Nothing is started"; exit 1; }
    cards_free "${GPUS[$k]}" || { echo "nothing is started"; exit 1; }
  done
  FAILED=0
  for k in "${!MODELS[@]}"; do
    m="${MODELS[$k]}"; G="${GPUS[$k]}"; name="$(name_of "$m")"; tag="$(tag_of "$m")"
    if tmux new-session -d -s "measure_$tag" "cd '$REPO' && bash scripts/run_steps_measure.sh _one $m $G >> $OUT/steps_$tag.log 2>&1"; then
      echo "$name: started on card $G (tmux session measure_$tag; log $OUT/steps_$tag.log)"
    else
      echo "$name: tmux could NOT start the session; this model is not being measured"; FAILED=1
    fi
  done
  exit $FAILED

elif [ "$STAGE" = "_one" ]; then               # one model on one card, in the foreground; started by the stage "run"
  m="${1:-}"; G="${2:-}"
  [[ " ${ALL[*]} " == *" $m "* ]] && [[ "$G" =~ ^[0-9]+$ ]] || { echo "_one takes <model> <card>"; exit 1; }
  name="$(name_of "$m")"; tag="$(tag_of "$m")"
  ready "$m" || exit 1
  source scripts/cards.sh
  cards_free "$G" || { echo "$name: nothing is run"; exit 1; }     # looked at again: someone may have taken the card since the stage "run" looked
  mkdir -p "$OUT"
  mkdir "$OUT/steps_$tag.lock" 2>/dev/null || { echo "$name: $OUT/steps_$tag.lock exists (another run of this model, perhaps on the other node); nothing is run"; exit 1; }
  hostname -s > "$OUT/steps_$tag.lock/host"
  CUDA_VISIBLE_DEVICES="$G" python eval/steps_run_organic.py --truth "$TRUTH" --model "results/runs/$name/model.pt" --config "configs/$name.yaml" --out "$OUT/steps_$tag.npz" &
  pid=$!
  # if this script is stopped, the program is stopped with it, and only then is the lock taken away
  trap 'kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rm -rf "$OUT/steps_$tag.lock"' EXIT
  trap 'exit 143' TERM INT HUP
  wait "$pid"
  rc=$?
  echo "$(date '+%F %T') $name: exit code $rc"; exit $rc

elif [ "$STAGE" = "analyse" ]; then
  LEAVE_OUT="$(echo "${LEAVE_OUT:-}" | tr -s '[:space:],' ' ' | sed 's/^ //; s/ $//')"        # names separated by spaces, tabs or commas
  RUNS=()
  for m in "${ALL[@]}"; do
    if [[ " ${LEAVE_OUT:-} " == *" $m "* ]]; then echo "left out by name: $(name_of "$m")"; continue; fi
    f="$OUT/steps_$(tag_of "$m").npz"
    [ -f "$f" ] || { echo "$f is missing: the analysis waits for all eleven runs (or name the model in LEAVE_OUT)"; exit 1; }
    if tmux has-session -t "=measure_$(tag_of "$m")" 2>/dev/null || [ -e "$OUT/steps_$(tag_of "$m").lock" ]; then echo "the run of $(name_of "$m") is still going"; exit 1; fi
    RUNS+=("$f")
  done
  for m in ${LEAVE_OUT:-}; do [[ " ${ALL[*]} " == *" $m "* ]] || { echo "LEAVE_OUT names '$m', which is no model of this set (models: ${ALL[*]})"; exit 1; }; done
  [ "${#RUNS[@]}" -gt 0 ] || { echo "no run is left to analyse"; exit 1; }
  ANALYSIS_NAME="${ANALYSIS_NAME:-steps}"                      # the analysis writes $OUT/<name>.json and <name>_analyse.log; "steps" is the analysis of 23 Dec
  [[ "$ANALYSIS_NAME" =~ ^steps(_[a-z0-9]+)*$ ]] || { echo "ANALYSIS_NAME has to be 'steps' or 'steps_' followed by small letters and digits, with single underscores between words (it is '$ANALYSIS_NAME')"; exit 1; }
  for m in "${ALL[@]}"; do [ "$ANALYSIS_NAME" != "steps_$(tag_of "$m")" ] || { echo "ANALYSIS_NAME '$ANALYSIS_NAME' is the name of a run's files"; exit 1; }; done
  [ ! -e "$OUT/$ANALYSIS_NAME.json" ] || { echo "$OUT/$ANALYSIS_NAME.json exists; nothing is overwritten"; exit 1; }
  { echo "== $(date '+%F %T') analysis '$ANALYSIS_NAME' on $(hostname -s), code version $CODE, left out: ${LEAVE_OUT:-none}"
    CUDA_VISIBLE_DEVICES="" python eval/steps_analyse_organic.py --truth "$TRUTH" --runs "${RUNS[@]}" --out "$OUT/$ANALYSIS_NAME.json" --workers 16; } 2>&1 | tee -a "$OUT/${ANALYSIS_NAME}_analyse.log"
  rc=${PIPESTATUS[0]}
  echo "$(date '+%F %T') analysis: exit code $rc" | tee -a "$OUT/${ANALYSIS_NAME}_analyse.log"; exit $rc

elif [ "$STAGE" = "same" ]; then
  # everything the analysis of 23 Dec (steps.json) holds has to be in a later analysis unchanged; reads the two files and appends its lines to the later analysis's log
  ANALYSIS_NAME="${ANALYSIS_NAME:-}"
  [[ "$ANALYSIS_NAME" =~ ^steps(_[a-z0-9]+)+$ ]] || { echo "name the later analysis: ANALYSIS_NAME=steps_<name> bash scripts/run_steps_measure.sh same"; exit 1; }
  for f in "$OUT/steps.json" "$OUT/$ANALYSIS_NAME.json"; do [ -f "$f" ] || { echo "$f does not exist; nothing is compared and nothing is written"; exit 1; }; done
  python checks/compare_steps_json.py "$OUT/steps.json" "$OUT/$ANALYSIS_NAME.json" 2>&1 | tee -a "$OUT/${ANALYSIS_NAME}_analyse.log"
  rc=${PIPESTATUS[0]}
  echo "$(date '+%F %T') comparison with steps.json: exit code $rc" | tee -a "$OUT/${ANALYSIS_NAME}_analyse.log"; exit $rc

else
  echo "usage: bash scripts/run_steps_measure.sh selftest | timing <model>:<card> | run <model>:<card> ... | analyse | same   (models: ${ALL[*]})"; exit 1
fi
