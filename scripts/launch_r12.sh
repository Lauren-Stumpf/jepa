#!/usr/bin/env bash
# R12: start the training of our own models at other step lengths (see experiments/R12/card.md). Each model runs
# in its own tmux session under the usual supervisor (scripts/train_supervisor.sh), one model per graphics card.
# Run from the repository root, with one card index per model, in the order of the models:
#
#   on torrnode15 (a water model needs about 28 GB, so only a 46 GB card will do):
#     bash scripts/launch_r12.sh water 5 6 7          water 8, 32, 64 fs on cards 5, 6, 7
#   on torrnode7 (an organic model fits a 24 GB card):
#     bash scripts/launch_r12.sh organic 0 1 2 3      organic 4, 16, 32, 64 fs on cards 0, 1, 2, 3
#
# Before anything is started, for EVERY model of the group: its config has to exist and equal what
# scripts/make_r12_configs.py builds, its three data files have to exist, and its card has to be free (less than
# 500 MiB in use, no process of ours assigned to it) and, for water, large enough. If any of this fails, nothing is
# started. A model that is finished (results/runs/<name>/model.pt) or running (a tmux session here, or a run folder
# that names another node as its host and has no model yet) is skipped and said so.
# Safe to run again: it only starts what is neither finished nor running.
set -uo pipefail
GROUP="${1:-}"
shift || true
GPUS=("$@")
case "$GROUP" in
  water)   STEPS=(8 32 64);    MIN_TOTAL_MB=40000 ;;
  organic) STEPS=(4 16 32 64); MIN_TOTAL_MB=20000 ;;
  *) echo "usage: bash scripts/launch_r12.sh water <3 card indices> | organic <4 card indices>"; exit 1 ;;
esac
[ "${#GPUS[@]}" -eq "${#STEPS[@]}" ] || { echo "$GROUP needs ${#STEPS[@]} card indices (one per model: ${STEPS[*]} fs), got ${#GPUS[@]}"; exit 1; }
[ "$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l)" -eq "${#GPUS[@]}" ] || { echo "a card is named twice: ${GPUS[*]}"; exit 1; }
[ -f scripts/train_supervisor.sh ] && [ -f scripts/make_r12_configs.py ] || { echo "run this from the repository root"; exit 1; }
REPO="$(pwd)"
[ "$REPO" = "/storage3/lauren/code/jepa" ] || { echo "the supervisor works in /storage3/lauren/code/jepa; this is $REPO"; exit 1; }
echo "== $(date '+%F %T') launch_r12.sh $GROUP on $(hostname -s), cards ${GPUS[*]}, code version $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

( source env_train.sh >/dev/null 2>&1 && python scripts/make_r12_configs.py --check ) || { echo "the configs are missing or are not what scripts/make_r12_configs.py builds; nothing is started"; exit 1; }

TODO=()
for k in "${!STEPS[@]}"; do
  S="${STEPS[$k]}"; G="${GPUS[$k]}"
  name="flashmd_${GROUP}${S}_scratch"
  if [ "$GROUP" = "water" ]; then D="data/water/pairs/${S}fs"; else D="data/organic${S}"; fi
  for f in train val test; do
    [ -s "$D/$f.xyz" ] || { echo "$name: $D/$f.xyz is missing; nothing is started"; exit 1; }
  done
  if [ -f "results/runs/$name/model.pt" ]; then echo "$name: finished, skipped"; continue; fi
  if tmux has-session -t "=train_$name" 2>/dev/null; then echo "$name: already running here, skipped"; continue; fi
  if [ -f "results/runs/$name/host" ] && [ "$(cat "results/runs/$name/host")" != "$(hostname -s)" ]; then
    echo "$name: results/runs/$name belongs to a run on $(cat "results/runs/$name/host"); check that node. Nothing is started"; exit 1
  fi
  line="$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -i "$G" 2>/dev/null)"
  [ -n "$line" ] || { echo "$name: there is no card $G on this node; nothing is started"; exit 1; }
  used="$(echo "$line" | awk -F', ' '{print $2}')"; total="$(echo "$line" | awk -F', ' '{print $3}')"
  [ "$used" -lt 500 ] || { echo "$name: card $G is in use ($used MiB); nothing is started"; exit 1; }
  [ "$total" -ge "$MIN_TOTAL_MB" ] || { echo "$name: card $G has $total MiB, too small for a $GROUP model; nothing is started"; exit 1; }
  for f in results/runs/*/gpu; do      # a run of ours that was started a moment ago uses no memory yet
    [ -f "$f" ] || continue
    other="$(basename "$(dirname "$f")")"
    if tmux has-session -t "=train_$other" 2>/dev/null && [ "$(cat "$f")" = "$G" ]; then
      echo "$name: card $G is assigned to our run $other; nothing is started"; exit 1
    fi
  done
  TODO+=("$name $G")
done

for item in "${TODO[@]:-}"; do
  [ -n "$item" ] || continue
  name="${item% *}"; G="${item#* }"
  tmux new-session -d -s "train_$name" "bash $REPO/scripts/train_supervisor.sh $name configs/$name.yaml $G"
  echo "$name: started on card $G (tmux session train_$name; log results/runs/$name/train.log)"
done
[ "${#TODO[@]}" -gt 0 ] || echo "nothing to start"
