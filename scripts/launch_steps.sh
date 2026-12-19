#!/usr/bin/env bash
# Start the training of the one set of organic models at ten step lengths (experiments/R12/card.md, section "One set
# of organic models with the vibration chat"): 1, 4, 8, 9, 11, 12, 15, 16, 32 and 64 fs, which predict the momentum
# itself, and the second 1 fs model, which predicts the change of each momentum (written 1c below). Each model runs in
# its own tmux session under the usual supervisor (scripts/train_supervisor.sh), one model per graphics card.
# This script is scripts/launch_r12.sh (reviewed three times) with the list of models and the data checks changed.
#
# Run from the repository root. Every model is given with its card, as <model>:<card>. The eleven do not fit one
# node, so each node gets its own command; the output is worth keeping:
#
#   on torrnode7 (an organic model fits a 24 GB card):
#     bash scripts/launch_steps.sh 12:3 11:4 9:5 15:6 8:7 2>&1 | tee -a results/launch_steps.log; echo "exit code ${PIPESTATUS[0]}"
#   on torrnode15:
#     bash scripts/launch_steps.sh 4:0 16:1 32:2 64:3 1:4 1c:5 2>&1 | tee -a results/launch_steps.log; echo "exit code ${PIPESTATUS[0]}"
# The card numbers are examples. Read the cards first (nvidia-smi) and name only free ones: the cluster is shared, and
# if one named card is in use the whole command is refused and nothing starts.
# (the exit code printed is this script's, not that of tee: 0 everything asked for is running or finished, 1 not)
#
# Before anything is started:
#   - all eleven configs have to exist and equal what scripts/make_steps_configs.py builds, and differ from each
#     other only in the step, the names and the data (and the change model in its target setting);
#   - ALL eleven data sets have to be complete and alike, also those whose model is not started by this command, so
#     that no model is trained on a set that differs from the others in anything but the step: the three files and
#     the manifest of each; the same numbers of frames in every set; the same pairs left out (if any); the same 8 fs
#     check; the masses of the training configs; each of the ten written together with the other nine; the change
#     set made from the 1 fs set that is there now (by the hashes of its files).
#     Pairs left out: none is expected. If the data was written without some pairs (experiments/R12/card.md says
#     when that may be done, and that Lauren decides), this script refuses unless it is told the number, as
#     LEFT_OUT_PAIRS=<number> in front of the command, and the number is the one in every manifest.
#   - every card named has to exist, be free (less than 500 MiB in use, not assigned to a running model of ours) and
#     have at least 20 GB.
# If any of this fails, nothing is started. A model that is finished (results/runs/<name>/model.pt) or running here
# (a tmux session train_<name>) is skipped and said so. A run folder without a model that names another node as its
# host stops everything: look at that node first.
# Safe to run again: it only starts what is neither finished nor running. After a reboot of the node the models do
# not start by themselves: run the same command again (an interrupted model starts again from the beginning, as the
# supervisor does for every model; its earlier files are moved aside, not deleted).
# Do not change scripts/train_supervisor.sh on the cluster while models are training.
set -uo pipefail
ALL=(1 4 8 9 11 12 15 16 32 64 1c)
MIN_TOTAL_MB=20000
name_of() { if [ "$1" = "1c" ]; then echo "flashmd_organic1_steps_change"; else echo "flashmd_organic${1}_steps"; fi; }
data_of() { if [ "$1" = "1c" ]; then echo "data/organic_steps/organic1_change"; else echo "data/organic_steps/organic${1}"; fi; }

MODELS=(); GPUS=()
for a in "$@"; do
  [[ "$a" =~ ^(1c|[0-9]+):([0-9]+)$ ]] || { echo "'$a' is not <model>:<card> (models: ${ALL[*]}; 1c is the 1 fs model that predicts the change)"; exit 1; }
  m="${BASH_REMATCH[1]}"; g="$((10#${BASH_REMATCH[2]}))"
  [[ " ${ALL[*]} " == *" $m "* ]] || { echo "there is no model '$m' in this set (models: ${ALL[*]})"; exit 1; }
  MODELS+=("$m"); GPUS+=("$g")
done
[ "${#MODELS[@]}" -gt 0 ] || { echo "usage: bash scripts/launch_steps.sh <model>:<card> [<model>:<card> ...]   models: ${ALL[*]}"; exit 1; }
[ "$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l)" -eq "${#GPUS[@]}" ] || { echo "a card is named twice: ${GPUS[*]}"; exit 1; }
[ "$(printf '%s\n' "${MODELS[@]}" | sort -u | wc -l)" -eq "${#MODELS[@]}" ] || { echo "a model is named twice: ${MODELS[*]}"; exit 1; }
[[ "${LEFT_OUT_PAIRS:-0}" =~ ^[0-9]+$ ]] || { echo "LEFT_OUT_PAIRS has to be a number, got '${LEFT_OUT_PAIRS}'"; exit 1; }
[ -f scripts/train_supervisor.sh ] && [ -f scripts/make_steps_configs.py ] && [ -f scripts/check_steps_data.py ] && [ -f scripts/cards.sh ] || { echo "run this from the repository root"; exit 1; }
REPO="$(pwd)"
[ "$REPO" = "/storage3/lauren/code/jepa" ] || { echo "the supervisor works in /storage3/lauren/code/jepa; this is $REPO"; exit 1; }
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') launch_steps.sh ${*} on $(hostname -s), code version $CODE"

( source env_train.sh >/dev/null 2>&1 && python scripts/make_steps_configs.py --check ) || { echo "the configs are missing or are not what scripts/make_steps_configs.py builds; nothing is started"; exit 1; }

# the data: all eleven sets complete and alike
for m in "${ALL[@]}"; do
  D="$(data_of "$m")"
  for f in train.xyz val.xyz test.xyz manifest.json; do
    [ -s "$D/$f" ] || { echo "$D/$f is missing: the data set is not complete; nothing is started"; exit 1; }
  done
done
( source env_train.sh >/dev/null 2>&1 && python scripts/check_steps_data.py --left_out_pairs "${LEFT_OUT_PAIRS:-0}" ) || { echo "a data set is not what is expected (see the lines above); nothing is started"; exit 1; }

TODO=()
for k in "${!MODELS[@]}"; do
  m="${MODELS[$k]}"; G="${GPUS[$k]}"
  name="$(name_of "$m")"
  [ -f "configs/$name.yaml" ] || { echo "configs/$name.yaml is missing; nothing is started"; exit 1; }
  if [ -f "results/runs/$name/model.pt" ]; then echo "$name: finished, skipped"; continue; fi
  if tmux has-session -t "=train_$name" 2>/dev/null; then echo "$name: already running here, skipped"; continue; fi
  if [ -f "results/runs/$name/host" ] && [ "$(cat "results/runs/$name/host")" != "$(hostname -s)" ]; then
    echo "$name: results/runs/$name belongs to a run on $(cat "results/runs/$name/host"); check that node. Nothing is started"; exit 1
  fi
  line="$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -i "$G" 2>/dev/null)"
  used="$(echo "$line" | awk -F', *' -v g="$G" 'NF == 3 && $1 == g {print $2}')"; total="$(echo "$line" | awk -F', *' -v g="$G" 'NF == 3 && $1 == g {print $3}')"
  [[ "$used" =~ ^[0-9]+$ ]] && [[ "$total" =~ ^[0-9]+$ ]] || { echo "$name: there is no card $G on this node, or nvidia-smi does not answer; nothing is started"; exit 1; }
  [ "$used" -lt 500 ] || { echo "$name: card $G is in use ($used MiB); nothing is started"; exit 1; }
  [ "$total" -ge "$MIN_TOTAL_MB" ] || { echo "$name: card $G has $total MiB, too small for an organic model; nothing is started"; exit 1; }
  for f in results/runs/*/gpu; do      # a run of ours that was started a moment ago uses no memory yet
    [ -f "$f" ] || continue
    other="$(basename "$(dirname "$f")")"
    if [ "$other" != "$name" ] && tmux has-session -t "=train_$other" 2>/dev/null && [ "$(cat "$f")" = "$G" ] \
       && [ "$(cat "$(dirname "$f")/host" 2>/dev/null)" = "$(hostname -s)" ]; then
      echo "$name: card $G is assigned to our run $other; nothing is started"; exit 1
    fi
  done
  TODO+=("$name $G")
done

if [ "${#TODO[@]}" -eq 0 ]; then
  echo "nothing to start"
  exit 0
fi
FAILED=0
for item in "${TODO[@]}"; do
  name="${item% *}"; G="${item#* }"
  # the card is written down before the session starts, so that a second launcher sees it at once (the supervisor writes the same two files)
  mkdir -p "results/runs/$name" && echo "$G" > "results/runs/$name/gpu" && hostname -s > "results/runs/$name/host" \
    || { echo "$name: could not write to results/runs/$name; this model is NOT started"; FAILED=1; continue; }
  if tmux new-session -d -s "train_$name" "REQUIRE_FREE_CARD=1 bash $REPO/scripts/train_supervisor.sh $name configs/$name.yaml $G"; then
    echo "$name: started on card $G (tmux session train_$name; log results/runs/$name/train.log)"
  else
    echo "$name: tmux could NOT start the session; this model is not running (results/runs/$name/gpu and host were written and name a run that did not start)"; FAILED=1
  fi
done
exit $FAILED
