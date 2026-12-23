#!/usr/bin/env bash
# Short test runs of the paper's water box with the random rotation of the model step changed in kind
# (experiments/paper_water/card.md, "Rotation tests"; the program is eval/paper_water_rotation.py, which runs
# eval/paper_water.py unchanged).
#
#   CARD=1 bash scripts/run_paper_water_rotation.sh
#
# from the repository root of the clone, in tmux, with the log appended, for example
#   tmux new-session -d -s pw_rot "CARD=1 bash scripts/run_paper_water_rotation.sh >> results/paper/water/run_paper_water_rotation_$(hostname -s).log 2>&1"
#
# What it runs, one run after another on ONE card: for each step length in STEPS (default 16, 4 and 1 fs) and each kind
# of rotation in KINDS (default proper, mirror, fixed) one run of LENGTH_PS (default 5) with the thermostat on, the
# energy fix off and the removal of whole-box motion on: the setting of the paper's thermostat-only table. With the
# defaults that is 9 runs, about 40 minutes on a Quadro RTX 6000. They go into a new folder
#   results/paper/water/rotation_<time>_<node>/<kind>/<run name>/
# The comparison (a new random rotation at every step, a mirror image half the time) is the set's own run of the same
# name in results/paper/water/100ps/.
#
# Before anything is started: the card has to be free (scripts/cards.sh) and not held by another start of the
# paper-water scripts (the same lock files as scripts/run_paper_water.sh); PET-MAD 1.0.0 has to be in the cache of the
# node; the built-in tests of both programs have to pass; and each model file has to be the very file the set used
# (its sha256 is compared with the one in the set's summary of the same model). Before every run the card is looked
# at again. A run that ends without its summary stops the script: nothing further is run.
# Nothing is overwritten and nothing is deleted. pet_mad's own cache is the card's private one, as in the set.
# Stopping: "tmux kill-session -t <its session>" (the run in flight is left without a record).
# Exit code: 0 every run has its summary; 1 otherwise.
set -u
OUT=results/paper/water
SET="$OUT/100ps"
LENGTH_PS="${LENGTH_PS:-5}"
STEPS="${STEPS:-16 4 1}"
KINDS="${KINDS:-proper mirror fixed}"
CARD="${CARD:-}"
FLASH_PY="${FLASH_PY:-/storage3/lauren/code/flashmd/.venv/bin/python}"
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"
export HF_HUB_OFFLINE=1                                   # nothing is downloaded: what is not in the cache stops the run
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID                       # the programs number the cards as nvidia-smi does
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
HOST="$(hostname -s)"
echo "== $(date '+%F %T') run_paper_water_rotation.sh on $HOST, code version $CODE"
[ -f scripts/cards.sh ] && [ -f eval/paper_water_rotation.py ] && [ -f eval/paper_water.py ] || { echo "run this from the repository root"; exit 1; }
source scripts/cards.sh

# ---- the settings
[[ "$CARD" =~ ^[0-9]+$ ]] || { echo "name the one card to use: CARD=<index> (got '$CARD'); nothing is started"; exit 1; }
CARD=$((10#$CARD))
[[ "$LENGTH_PS" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "LENGTH_PS has to be a number of picoseconds, got '$LENGTH_PS'; nothing is started"; exit 1; }
N=0
for S in $STEPS; do
  [[ " 1 4 8 16 32 64 " == *" $S "* ]] || { echo "there is no published model for a step of '$S' fs; nothing is started"; exit 1; }
  for K in $KINDS; do
    [[ " proper mirror fixed " == *" $K "* ]] || { echo "the kinds of rotation are proper, mirror and fixed, got '$K'; nothing is started"; exit 1; }
    N=$((N + 1))
  done
done
[ "$N" -gt 0 ] || { echo "no run asked for; nothing is started"; exit 1; }
[ "$(echo $STEPS | tr ' ' '\n' | sort | uniq -d | wc -l)" -eq 0 ] && [ "$(echo $KINDS | tr ' ' '\n' | sort | uniq -d | wc -l)" -eq 0 ] || { echo "a step length or a kind is named twice; nothing is started"; exit 1; }

# ---- the card: free, and held by this start alone
cards_free "$CARD" || { echo "nothing is started"; exit 1; }
mkdir -p "$OUT/card_locks" || { echo "cannot create $OUT/card_locks; nothing is started"; exit 1; }
command -v flock >/dev/null || { echo "flock is not installed, so the card cannot be kept to one start; nothing is started"; exit 1; }
exec {LOCK}>"$OUT/card_locks/${HOST}_card$CARD" || { echo "cannot write in $OUT/card_locks; nothing is started"; exit 1; }
flock -n "$LOCK" || { echo "card $CARD of $HOST is held by another start of the paper-water scripts; nothing is started"; exit 1; }

# ---- PET-MAD in the cache of this node (every run builds the potential from it)
PM="$HF_HOME/hub/models--lab-cosmo--pet-mad"
[ -e "$PM/refs/v1.0.0" ] && ls "$PM"/snapshots/*/models/pet-mad-v1.0.0.ckpt >/dev/null 2>&1 || { echo "PET-MAD 1.0.0 is not in the cache of $HOST ($PM); nothing is started"; exit 1; }

# ---- the model files: the very files the set used
declare -A MODEL
for S in $STEPS; do
  summary="$SET/m${S}_Ton_Foff/summary.json"
  [ -f "$summary" ] || { echo "the set's run m${S}_Ton_Foff has no summary ($summary): there is nothing to compare with; nothing is started"; exit 1; }
  want="$("$FLASH_PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["model_sha256"])' "$summary" 2>/dev/null)"
  [[ "$want" =~ ^[0-9a-f]{64}$ ]] || { echo "no model fingerprint in $summary; nothing is started"; exit 1; }
  mapfile -t FOUND < <(ls "$HF_HOME"/hub/models--lab-cosmo--flashmd/snapshots/*/flashmd_"$S"fs.pt 2>/dev/null | xargs -r -n 1 readlink -e | sort -u)
  [ "${#FOUND[@]}" -eq 1 ] || { echo "expected exactly one flashmd_${S}fs.pt in the cache on this node, found ${#FOUND[@]}; nothing is started"; exit 1; }
  got="$(sha256sum "${FOUND[0]}" | cut -d' ' -f1)"
  [ "$got" = "$want" ] || { echo "flashmd_${S}fs.pt in the cache is not the file the set used (sha256 $got, the set's $want); nothing is started"; exit 1; }
  MODEL[$S]="${FOUND[0]}"
done

# ---- the built-in tests of both programs, in the FlashMD environment, without a graphics card
mkdir -p "$OUT" || { echo "cannot create $OUT"; exit 1; }
TESTLOG="$OUT/run_paper_water_rotation_selftest.log"
echo "== $(date '+%F %T') on $HOST, code version $CODE" >> "$TESTLOG"
CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/paper_water.py --selftest >> "$TESTLOG" 2>&1; rc1=$?
CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/paper_water_rotation.py --selftest >> "$TESTLOG" 2>&1; rc2=$?
echo "$(date '+%F %T') built-in tests: exit codes $rc1 and $rc2"
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] || { echo "the built-in tests failed (see $TESTLOG); nothing further is run"; exit 1; }

# ---- the runs
WHERE="$OUT/rotation_$(date +%Y%m%d_%H%M%S)_$HOST"
[ ! -e "$WHERE" ] || { echo "$WHERE exists; nothing is started"; exit 1; }
CACHE="$(pwd -P)/$OUT/pet_mad_cache/${HOST}_card$CARD"   # pet_mad's cache: this card's own, absolute (as in the set)
mkdir -p "$WHERE/logs" "$CACHE" || { echo "cannot create $WHERE/logs or $CACHE"; exit 1; }
echo "$(date '+%F %T') $N runs of $LENGTH_PS ps planned in $WHERE on card $CARD of $HOST"
DONE=0
for S in $STEPS; do
  for K in $KINDS; do
    name="m${S}_Ton_Foff"
    tries=0
    until cards_free "$CARD" > /dev/null; do              # the card is looked at before every run
      tries=$((tries + 1))
      [ $tries -ge 6 ] && { echo "$(date '+%F %T') card $CARD is no longer free ($(cards_free "$CARD")); $DONE of $N runs done, nothing further is run"; exit 1; }
      sleep 10
    done
    mkdir -p "$WHERE/$K" || { echo "cannot create $WHERE/$K"; exit 1; }
    echo "$(date '+%F %T') card $CARD: $K/$name starts ($LENGTH_PS ps)"
    XDG_CACHE_HOME="$CACHE" CUDA_VISIBLE_DEVICES="$CARD" "$FLASH_PY" eval/paper_water_rotation.py --rotation_kind "$K" -- \
      --kind flashmd --model "${MODEL[$S]}" --step_fs "$S" --thermostat on --fix off --rotation on --drift_removal on \
      --length_ps "$LENGTH_PS" --out_dir "$WHERE/$K/$name" --code_version "$CODE" >> "$WHERE/logs/${K}_$name.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') card $CARD: $K/$name ended with exit code $rc (0 planned length reached; 2 ended by the stop rule; 3 error or interruption; 4 no rotation was asked for; 1 not run)"
    [ -f "$WHERE/$K/$name/summary.json" ] && [ -f "$WHERE/$K/$name/rotation_kind.json" ] && [ $rc -ne 4 ] || { echo "$K/$name has no summary or no record of its rotation; $DONE of $N runs done, nothing further is run (see $WHERE/logs/${K}_$name.log)"; exit 1; }
    DONE=$((DONE + 1))
  done
done
echo "$(date '+%F %T') all $N runs have a summary: $WHERE"
exit 0
