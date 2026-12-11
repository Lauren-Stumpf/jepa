#!/usr/bin/env bash
# R12: start the training of our own models at other step lengths (see experiments/R12/card.md). Each model runs
# in its own tmux session under the usual supervisor (scripts/train_supervisor.sh), one model per graphics card.
# Run from the repository root, with one card index per model, in the order of the models. The output is worth
# keeping, so add it to a log:
#
#   on torrnode15 (a water model needs about 28 GB, so only a 46 GB card will do):
#     bash scripts/launch_r12.sh water 5 6 7 2>&1 | tee -a results/launch_r12.log; echo "exit code ${PIPESTATUS[0]}"
#                                                                         water 8, 32, 64 fs on cards 5, 6, 7
#   on torrnode7 (an organic model fits a 24 GB card; cards 0 and 1 of that node are used by someone else):
#     bash scripts/launch_r12.sh organic 2 3 4 5 2>&1 | tee -a results/launch_r12.log; echo "exit code ${PIPESTATUS[0]}"
#                                                                         organic 4, 16, 32, 64 fs on cards 2 to 5
# (the exit code printed is the launcher's, not that of tee: 0 everything asked for is running or finished, 1 not)
#
# Before anything is started, for EVERY model of the group:
#   - its config has to exist and equal what scripts/make_r12_configs.py builds;
#   - its data has to be complete: the three files and the manifest, which the data scripts write last, with the
#     expected numbers (water: the same runs and numbers of pairs as the 16 fs set, and a pairs_check.txt whose
#     last line says ALL PASS, the check of the pairs against the stored runs; organic: 84,000, 10,500 and 10,500
#     frames, so a set from which pairs were left out is refused until this script is told);
#   - its card has to exist, be free (less than 500 MiB in use, not assigned to a running model of ours) and, for
#     water, be large enough.
# If any of this fails, nothing is started. A model that is finished (results/runs/<name>/model.pt) or running here
# (a tmux session train_<name>) is skipped and said so. A run folder without a model that names another node as its
# host stops everything: look at that node first.
# Safe to run again: it only starts what is neither finished nor running. After a reboot of the node the models do
# not start by themselves: run the same command again (an interrupted model starts again from the beginning, as the
# supervisor does for every model; its earlier files are moved aside, not deleted).
# Do not change scripts/train_supervisor.sh on the cluster while models are training.
set -uo pipefail
GROUP="${1:-}"
shift || true
GPUS=()
for a in "$@"; do
  [[ "$a" =~ ^[0-9]+$ ]] || { echo "'$a' is not a card index"; exit 1; }
  GPUS+=("$((10#$a))")
done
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
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') launch_r12.sh $GROUP on $(hostname -s), cards ${GPUS[*]}, code version $CODE"

( source env_train.sh >/dev/null 2>&1 && python scripts/make_r12_configs.py --check ) || { echo "the configs are missing or are not what scripts/make_r12_configs.py builds; nothing is started"; exit 1; }

# the data: complete and as expected
for S in "${STEPS[@]}"; do
  if [ "$GROUP" = "water" ]; then D="data/water/pairs/${S}fs"; else D="data/organic${S}"; fi
  for f in train.xyz val.xyz test.xyz manifest.json; do
    [ -s "$D/$f" ] || { echo "$D/$f is missing: the data set is not complete; nothing is started"; exit 1; }
  done
  if [ "$GROUP" = "water" ]; then      # the check of the pairs against the stored runs, written by scripts/run_r12_data.sh water
    tail -1 "$D/pairs_check.txt" 2>/dev/null | grep -qx "ALL PASS" || { echo "$D/pairs_check.txt is missing or its last line is not ALL PASS: the pairs have not passed their check against the stored runs; nothing is started"; exit 1; }
  fi
done
( source env_train.sh >/dev/null 2>&1 && python - "$GROUP" "${STEPS[@]}" <<'EOF'
import json
import sys
group, steps = sys.argv[1], [int(s) for s in sys.argv[2:]]
ok = True
for s in steps:
    if group == "water":
        d = f"data/water/pairs/{s}fs"
        ref = json.load(open("data/water/pairs/16fs/manifest.json"))
        m = json.load(open(f"{d}/manifest.json"))
        good = (m["stride_fs"] == s and m["pairs"] == ref["pairs"] and m["split"]["runs"] == ref["split"]["runs"]
                and m["masses"] == ref["masses"] and m["momenta_as_difference"] is False)
        what = f"pairs {m['pairs']}"
    else:
        d = f"data/organic{s}"
        m = json.load(open(f"{d}/manifest.json"))
        good = m["step_fs"] == s and m["frames"] == {"train": 84000, "val": 10500, "test": 10500}
        what = f"frames {m['frames']}"
    print(f"{d}: {what}: {'as expected' if good else 'NOT AS EXPECTED'}")
    ok = ok and good
sys.exit(0 if ok else 1)
EOF
) || { echo "a data set is not what is expected (see the lines above); nothing is started"; exit 1; }

TODO=()
for k in "${!STEPS[@]}"; do
  S="${STEPS[$k]}"; G="${GPUS[$k]}"
  name="flashmd_${GROUP}${S}_scratch"
  if [ -f "results/runs/$name/model.pt" ]; then echo "$name: finished, skipped"; continue; fi
  if tmux has-session -t "=train_$name" 2>/dev/null; then echo "$name: already running here, skipped"; continue; fi
  if [ -f "results/runs/$name/host" ] && [ "$(cat "results/runs/$name/host")" != "$(hostname -s)" ]; then
    echo "$name: results/runs/$name belongs to a run on $(cat "results/runs/$name/host"); check that node. Nothing is started"; exit 1
  fi
  line="$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -i "$G" 2>/dev/null)"
  used="$(echo "$line" | awk -F', *' -v g="$G" 'NF == 3 && $1 == g {print $2}')"; total="$(echo "$line" | awk -F', *' -v g="$G" 'NF == 3 && $1 == g {print $3}')"
  [[ "$used" =~ ^[0-9]+$ ]] && [[ "$total" =~ ^[0-9]+$ ]] || { echo "$name: there is no card $G on this node, or nvidia-smi does not answer; nothing is started"; exit 1; }
  [ "$used" -lt 500 ] || { echo "$name: card $G is in use ($used MiB); nothing is started"; exit 1; }
  [ "$total" -ge "$MIN_TOTAL_MB" ] || { echo "$name: card $G has $total MiB, too small for a $GROUP model; nothing is started"; exit 1; }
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
