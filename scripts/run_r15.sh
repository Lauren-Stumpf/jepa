#!/bin/bash
# R15: six organic models that differ in the step length only (1, 8, 9, 11, 12, 15 fs); experiments/R15/card.md.
# Approved by Lauren, 11 Dec 2026 ("do all these and also 1 fs ... make sure its fair between them"; "yes to both go ahead").
#
# The CODE is the checkout this script sits in. The DATA and RESULTS are those of the main copy of the repository on
# the cluster, which is where the script has to be started from; nothing in the main copy's tracked files is changed:
#     cd /storage3/lauren/code/jepa; R15=/storage3/lauren/code/jepa_r14/scripts/run_r15.sh
# 1. The tests of the pair-making code (no graphics card, a minute):
#      bash $R15 selftest
# 2. The rate on a small batch (240 starting states; writes nothing but worker logs):
#      WORKER_GPUS=2,3,4,5,6 bash $R15 timing
# 3. The pairs (hours; it can be stopped and started again, finished blocks are kept):
#      tmux new-session -d -s r15d "WORKER_GPUS=2,3,4,5,6 bash $R15 data >> results/r15_data.log 2>&1"
# 4. Before training, to be looked at by a person: the 8 fs check in full (typical AND largest difference from the
#    authors' target) and the six sets side by side (kinetic energy and C-H lengths of forward and reversed inputs).
#    Starts nothing:
#      bash $R15 check 2>&1 | tee -a results/r15_check.log
# 5. The six models, one graphics card each, in the order 1, 8, 9, 11, 12, 15 fs:
#      bash $R15 train 2 3 4 5 6 7 2>&1 | tee -a results/r15_launch.log
# Nothing is overwritten: an existing data folder stops stage 3; a model that is finished or running is skipped in stage 4.
set -uo pipefail
STAGE="${1:-}"; shift || true
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO=/storage3/lauren/code/jepa
[ "$(pwd)" = "$REPO" ] || { echo "start this script from $REPO (now in $(pwd))"; exit 1; }
FLASH_PY=/storage3/lauren/code/flashmd/.venv/bin/python
STEPS=(1 8 9 11 12 15)
CODE="$(git -C "$CODE_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git -C "$CODE_DIR" status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') run_r15.sh ${STAGE:-(no stage)} on $(hostname -s), code $CODE_DIR at version $CODE"

check_data() {
  # the data: complete, as expected, the same 8 fs check and masses in every set; prints the 8 fs check in full
  ( source "$CODE_DIR/env_train.sh" >/dev/null 2>&1 && python - "$CODE_DIR" "${STEPS[@]}" <<'PY'
import json, sys
ok, ref = True, None
for s in sys.argv[2:]:
    d = f"data/r15/organic{s}"
    try:
        m = json.load(open(f"{d}/manifest.json"))
    except OSError:
        print(f"{d}/manifest.json is missing: the data set is not complete"); ok = False; continue
    good = m["step_fs"] == int(s) and m["frames"] == {"train": 84000, "val": 10500, "test": 10500}
    import yaml
    cfg = yaml.safe_load(open(f"{sys.argv[1]}/configs/flashmd_organic{s}_r15.yaml"))
    good = good and {str(k): float(v) for k, v in cfg["architecture"]["training"]["masses"].items()} == m["masses"]
    if ref is None:
        for split, c in m["check_8_fs_against_the_authors_target"].items():
            print(f"8 fs check, {split}: typical {c['position_difference_typical_A']:.1e} A, largest {c['position_difference_largest_A']:.1e} A, "
                  f"{c['pairs_above_10_times_the_limit']} of {c['pairs']} pairs above 0.01 A; momenta typical {c['momentum_difference_typical_relative']:.1e}, largest {c['momentum_difference_largest_relative']:.1e} of their size")
    same = (m["check_8_fs_against_the_authors_target"], m["masses"], m["made_from"])
    ref = ref or same
    good = good and same == ref
    print(f"{d}: step {m['step_fs']} fs, frames {m['frames']}: {'as expected' if good else 'NOT AS EXPECTED'}")
    ok = ok and good
sys.exit(0 if ok else 1)
PY
  ) || { echo "a data set is not what is expected"; return 1; }
}

if [ "$STAGE" = "selftest" ] || [ "$STAGE" = "timing" ] || [ "$STAGE" = "data" ]; then
  for f in train val test; do [ -e "data/organic8/$f.xyz" ] || { echo "data/organic8/$f.xyz is missing"; exit 1; }; done
  source "$CODE_DIR/env_train.sh" >/dev/null 2>&1
  export OMP_NUM_THREADS=2
  CUDA_VISIBLE_DEVICES="" python "$CODE_DIR/data/make_r15_pairs.py" --selftest; rc=$?
  echo "$(date '+%F %T') tests of the pair-making code for the R15 times: exit code $rc"
  [ $rc -eq 0 ] || { echo "the tests failed; nothing further is run"; exit 1; }
  # the built-in tests of the script underneath (refusal to overwrite, the 8 fs stop, missing blocks, restart): they do not depend on the times
  CUDA_VISIBLE_DEVICES="" python "$CODE_DIR/data/make_organic_strides.py" --selftest >> results/r15_selftest.log 2>&1; rc=$?
  tail -1 results/r15_selftest.log
  echo "$(date '+%F %T') built-in tests of data/make_organic_strides.py: exit code $rc"
  [ $rc -eq 0 ] || { echo "the built-in tests failed (see results/r15_selftest.log); nothing further is run"; exit 1; }
  # the 8 fs config of the main copy (which made data/organic8) and the one in this checkout (from which the six configs are built): same entries
  python -c "import sys, yaml; a, b = (yaml.safe_load(open(f)) for f in sys.argv[1:]); sys.exit(0 if a == b else 1)" configs/flashmd_organic8_scratch.yaml "$CODE_DIR/configs/flashmd_organic8_scratch.yaml" \
      || { echo "the entries of the 8 fs config of the main copy differ from those in $CODE_DIR; stopped"; exit 1; }
  [ "$STAGE" = "selftest" ] && exit 0
  ls "$HOME"/.cache/pet-mad/*1.0.0* >/dev/null 2>&1 || { echo "PET-MAD 1.0.0 is not in $HOME/.cache/pet-mad; it would be downloaded. Stopped."; exit 1; }
  if [ "$STAGE" = "timing" ]; then
    CUDA_VISIBLE_DEVICES="" python "$CODE_DIR/data/make_r15_pairs.py" --timing 240 --work data/r15/work_timing --config "$CODE_DIR/configs/flashmd_organic8_scratch.yaml" --worker_python "$FLASH_PY" \
        --worker_gpus "${WORKER_GPUS:?give WORKER_GPUS}" --workers_per_gpu 3
    rc=$?; echo "$(date '+%F %T') timing: exit code $rc"; exit $rc
  fi
  for S in "${STEPS[@]}"; do [ -e "data/r15/organic$S" ] && { echo "data/r15/organic$S exists; nothing is overwritten (if it has no manifest.json, an earlier run was stopped while writing: move the data/r15/organic* folders away and start again; the computed blocks in data/r15/work are kept)"; exit 1; }; done
  mkdir -p data/r15
  if command -v flock >/dev/null 2>&1; then
    exec 9> data/r15/.lock
    flock -n 9 || { echo "could not take the lock data/r15/.lock: another data stage is running (or this file system does not support locks); stopped"; exit 1; }
  else
    echo "no flock on this node: make sure no other data stage is running"
  fi
  CUDA_VISIBLE_DEVICES="" python "$CODE_DIR/data/make_r15_pairs.py" --config "$CODE_DIR/configs/flashmd_organic8_scratch.yaml" --worker_python "$FLASH_PY" --worker_gpus "${WORKER_GPUS:?give WORKER_GPUS}" --workers_per_gpu 3
  rc=$?; echo "$(date '+%F %T') organic pairs for R15: exit code $rc"; exit $rc

elif [ "$STAGE" = "check" ]; then
  # after the data stage, before training: the manifests, the 8 fs check in full, and the six sets side by side. Starts nothing.
  ( source "$CODE_DIR/env_train.sh" >/dev/null 2>&1 && python "$CODE_DIR/scripts/make_r15_configs.py" --check ) || { echo "the configs are not what scripts/make_r15_configs.py builds"; exit 1; }
  check_data || exit 1
  ( source "$CODE_DIR/env_train.sh" >/dev/null 2>&1 && python "$CODE_DIR/checks/r15_sets_compare.py" data/r15 --split "${SPLIT:-val}" ); rc=$?
  echo "$(date '+%F %T') the six sets side by side: exit code $rc"; exit $rc

elif [ "$STAGE" = "train" ]; then
  GPUS=("$@")
  [ "${#GPUS[@]}" -eq "${#STEPS[@]}" ] || { echo "give ${#STEPS[@]} card indices, one per model (${STEPS[*]} fs); got ${#GPUS[@]}"; exit 1; }
  for a in "${GPUS[@]}"; do [[ "$a" =~ ^[0-9]+$ ]] || { echo "'$a' is not a card index"; exit 1; }; done
  [ "$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l)" -eq "${#GPUS[@]}" ] || { echo "a card is named twice: ${GPUS[*]}"; exit 1; }
  ( source "$CODE_DIR/env_train.sh" >/dev/null 2>&1 && python "$CODE_DIR/scripts/make_r15_configs.py" --check ) || { echo "the configs are not what scripts/make_r15_configs.py builds; nothing is started"; exit 1; }
  check_data || { echo "nothing is started"; exit 1; }
  REL="$(python3 -c "import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))" "$CODE_DIR" "$REPO")"
  TODO=()
  for k in "${!STEPS[@]}"; do
    S="${STEPS[$k]}"; G="${GPUS[$k]}"; name="flashmd_organic${S}_r15"
    for f in train val test; do [ -s "data/r15/organic$S/$f.xyz" ] || { echo "data/r15/organic$S/$f.xyz is missing; nothing is started"; exit 1; }; done
    [ -f "$REPO/$REL/configs/$name.yaml" ] || { echo "$REPO/$REL/configs/$name.yaml is missing; nothing is started"; exit 1; }
    if [ -f "results/runs/$name/model.pt" ]; then echo "$name: finished, skipped"; continue; fi
    if tmux has-session -t "=train_$name" 2>/dev/null; then echo "$name: already running here, skipped"; continue; fi
    if [ -f "results/runs/$name/host" ] && [ "$(cat "results/runs/$name/host")" != "$(hostname -s)" ]; then
      echo "$name: results/runs/$name belongs to a run on $(cat "results/runs/$name/host"); nothing is started"; exit 1
    fi
    line="$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -i "$G" 2>/dev/null)"
    [ -n "$line" ] || { echo "$name: there is no card $G on this node; nothing is started"; exit 1; }
    used="$(echo "$line" | awk -F', ' '{print $2}')"; total="$(echo "$line" | awk -F', ' '{print $3}')"
    [ "$used" -lt 500 ] || { echo "$name: card $G is in use ($used MiB); nothing is started"; exit 1; }
    [ "$total" -ge 20000 ] || { echo "$name: card $G has $total MiB, too small; nothing is started"; exit 1; }
    TODO+=("$name $G")
  done
  [ "${#TODO[@]}" -gt 0 ] || { echo "nothing to start"; exit 0; }
  FAILED=0
  for item in "${TODO[@]}"; do
    name="${item% *}"; G="${item#* }"
    mkdir -p "results/runs/$name" && echo "$G" > "results/runs/$name/gpu" && hostname -s > "results/runs/$name/host"
    # the supervisor of the main copy, unchanged; it copies the config from $REPO/<path>, so the path leads into this checkout
    if tmux new-session -d -s "train_$name" "bash $REPO/scripts/train_supervisor.sh $name $REL/configs/$name.yaml $G"; then
      echo "$name: started on card $G (tmux session train_$name; log results/runs/$name/train.log)"
    else
      echo "$name: tmux could NOT start the session; this model is not running"; FAILED=1
    fi
  done
  exit $FAILED

else
  echo "usage: bash run_r15.sh selftest | timing | data | check | train <6 card indices>"; exit 1
fi
