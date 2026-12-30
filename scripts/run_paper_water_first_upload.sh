#!/usr/bin/env bash
# Runs of the paper's water box with the model files FIRST uploaded to the authors' Hugging Face page (25 May 2025),
# which were replaced on 1 June 2025 (experiments/paper_water/card.md, "First-upload files"). The program is
# eval/paper_water_older_format.py, which runs eval/paper_water.py unchanged.
#
#   CARD=3 bash scripts/run_paper_water_first_upload.sh
#
# from the repository root of the clone, in tmux, with the log appended, for example
#   tmux new-session -d -s pw_first "CARD=3 bash scripts/run_paper_water_first_upload.sh >> results/paper/water/run_paper_water_first_upload_$(hostname -s).log 2>&1"
#
# What it runs, one run after another on ONE card: for each step length in STEPS (default 16, 4 and 1 fs) and each
# setting of the random rotation in ROTATIONS (default on and off) one run of LENGTH_PS (default 20) with the
# thermostat on, the energy fix off and the removal of whole-box motion on: the setting of the paper's thermostat-only
# table. With the defaults that is 6 runs, about 1 hour 40 minutes on a Quadro RTX 6000. They go into a new folder
#   results/paper/water/first_upload_<time>_<node>/first_upload/<run name>/
# The comparison is the set's own run of the same name in results/paper/water/100ps/ (the replaced files).
#
# The model files: results/paper/water/model_files/first_upload_709c1ba/flashmd_<S>fs.pt. A file that is not there is
# fetched from the authors' page at the commit of the first upload; every file has to have the sha256 written below
# (the files examined on 23 and 30 Dec 2026). Nothing else is downloaded.
#
# Before anything is started: the card has to be free (scripts/cards.sh) and not held by another start of the
# paper-water scripts (the same lock files); PET-MAD 1.0.0 has to be in the cache of the node; the built-in tests of
# the three programs have to pass; and for every model file one step through flashmd's stepper has to agree with the
# same step through the older interface directly (eval/paper_water_older_format.py --check, on the processor).
# Before every run the card is looked at again. A run that ends without its summary stops the script.
# Nothing is overwritten and nothing is deleted. pet_mad's own cache is the card's private one, as in the set.
# Stopping: "tmux kill-session -t <its session>" (the run in flight is left without a record).
# Exit code: 0 every run has its summary; 1 otherwise.
set -u
OUT=results/paper/water
LENGTH_PS="${LENGTH_PS:-20}"
STEPS="${STEPS:-16 4 1}"
ROTATIONS="${ROTATIONS:-on off}"
CARD="${CARD:-}"
LABEL=first_upload
COMMIT=709c1baee30d18a2ad8b0c105a34753e0d42c342
FILES="$OUT/model_files/first_upload_709c1ba"
declare -A WANT=(
  [1]=dbf5de6dfda2a40795219c39bae10039ee320c9a042cc64a330febc2c1afdbf0
  [4]=43ea6e4be037116820d5086907aa6c7074f048cc4bf1ff01ae77dd04a8148541
  [8]=0c8bdd5b984708c609348c416bc1c803ea8e0b89fdff8c2460800d1ee4755acb
  [16]=711f873fa4e9286e26e8dbf1f9ca2cf131e178504c3c1387d1df0ac3e1c5fe99
  [32]=f9861264056bebf772cdb36e0984bd9e3256d7c66de7d113bd94c9ca06a134d3
  [64]=752d7148e2f6653241364376e72da40d77efbecd09e65f5d9fe67763cf267a5c
)
FLASH_PY="${FLASH_PY:-/storage3/lauren/code/flashmd/.venv/bin/python}"
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"
export HF_HUB_OFFLINE=1                                   # the runs download nothing: what is not in the cache stops them
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID                       # the programs number the cards as nvidia-smi does
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
HOST="$(hostname -s)"
echo "== $(date '+%F %T') run_paper_water_first_upload.sh on $HOST, code version $CODE"
[ -f scripts/cards.sh ] && [ -f eval/paper_water_older_format.py ] && [ -f eval/paper_water_one_step.py ] && [ -f eval/paper_water.py ] || { echo "run this from the repository root"; exit 1; }
source scripts/cards.sh

# ---- the settings
[[ "$CARD" =~ ^[0-9]+$ ]] || { echo "name the one card to use: CARD=<index> (got '$CARD'); nothing is started"; exit 1; }
CARD=$((10#$CARD))
[[ "$LENGTH_PS" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "LENGTH_PS has to be a number of picoseconds, got '$LENGTH_PS'; nothing is started"; exit 1; }
N=0
for S in $STEPS; do
  [[ " 1 4 8 16 32 64 " == *" $S "* ]] || { echo "there is no published model for a step of '$S' fs; nothing is started"; exit 1; }
  for R in $ROTATIONS; do
    [[ " on off " == *" $R "* ]] || { echo "the rotation is on or off, got '$R'; nothing is started"; exit 1; }
    N=$((N + 1))
  done
done
[ "$N" -gt 0 ] || { echo "no run asked for; nothing is started"; exit 1; }
[ "$(echo $STEPS | tr ' ' '\n' | sort | uniq -d | wc -l)" -eq 0 ] && [ "$(echo $ROTATIONS | tr ' ' '\n' | sort | uniq -d | wc -l)" -eq 0 ] || { echo "a step length or a rotation setting is named twice; nothing is started"; exit 1; }

# ---- the card: free, and held by this start alone
cards_free "$CARD" || { echo "nothing is started"; exit 1; }
mkdir -p "$OUT/card_locks" || { echo "cannot create $OUT/card_locks; nothing is started"; exit 1; }
command -v flock >/dev/null || { echo "flock is not installed, so the card cannot be kept to one start; nothing is started"; exit 1; }
exec {LOCK}>"$OUT/card_locks/${HOST}_card$CARD" || { echo "cannot write in $OUT/card_locks; nothing is started"; exit 1; }
flock -n "$LOCK" || { echo "card $CARD of $HOST is held by another start of the paper-water scripts; nothing is started"; exit 1; }

# ---- PET-MAD in the cache of this node (every run builds the potential from it)
PM="$HF_HOME/hub/models--lab-cosmo--pet-mad"
[ -e "$PM/refs/v1.0.0" ] && ls "$PM"/snapshots/*/models/pet-mad-v1.0.0.ckpt >/dev/null 2>&1 || { echo "PET-MAD 1.0.0 is not in the cache of $HOST ($PM); nothing is started"; exit 1; }

# ---- the model files of the first upload: fetched if missing, then compared with the sha256 above
mkdir -p "$FILES" || { echo "cannot create $FILES; nothing is started"; exit 1; }
declare -A MODEL
for S in $STEPS; do
  f="$FILES/flashmd_${S}fs.pt"
  if [ ! -e "$f" ]; then
    command -v curl >/dev/null || { echo "curl is not installed and $f is not there; nothing is started"; exit 1; }
    echo "$(date '+%F %T') fetching flashmd_${S}fs.pt of the first upload"
    curl -L --fail --silent --show-error --max-time 600 -o "$f.part" "https://huggingface.co/lab-cosmo/flashmd/resolve/$COMMIT/flashmd_${S}fs.pt" \
      || { echo "flashmd_${S}fs.pt of the first upload could not be fetched (the part that came is left in $f.part); nothing is started"; exit 1; }
    got="$(sha256sum "$f.part" | cut -d' ' -f1)"
    [ "$got" = "${WANT[$S]}" ] || { echo "what was fetched for flashmd_${S}fs.pt is not the first-upload file (sha256 $got, expected ${WANT[$S]}; left in $f.part); nothing is started"; exit 1; }
    [ ! -e "$f" ] && mv -n "$f.part" "$f"
  fi
  got="$(sha256sum "$f" | cut -d' ' -f1)"
  [ "$got" = "${WANT[$S]}" ] || { echo "$f is not the first-upload file (sha256 $got, expected ${WANT[$S]}); nothing is started"; exit 1; }
  MODEL[$S]="$(readlink -e "$f")"
done
echo "$(date '+%F %T') model files of the first upload: present and as expected ($STEPS fs)"

# ---- the built-in tests of the three programs and, for every file, one step two ways; on the processor
TESTLOG="$OUT/run_paper_water_first_upload_selftest.log"
echo "== $(date '+%F %T') on $HOST, code version $CODE" >> "$TESTLOG"
CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/paper_water.py --selftest >> "$TESTLOG" 2>&1; rc1=$?
CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/paper_water_one_step.py --selftest >> "$TESTLOG" 2>&1; rc2=$?
CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/paper_water_older_format.py --selftest >> "$TESTLOG" 2>&1; rc3=$?
echo "$(date '+%F %T') built-in tests: exit codes $rc1, $rc2 and $rc3"
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] && [ $rc3 -eq 0 ] || { echo "the built-in tests failed (see $TESTLOG); nothing further is run"; exit 1; }
for S in $STEPS; do
  CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/paper_water_older_format.py --check "${MODEL[$S]}" >> "$TESTLOG" 2>&1; rc=$?
  echo "$(date '+%F %T') one step two ways, $S fs file: exit code $rc ($(grep -a 'through flashmd' "$TESTLOG" | tail -1 | sed 's/.*directly: //'))"
  [ $rc -eq 0 ] || { echo "the $S fs file does not give the same step through flashmd's stepper and directly (see $TESTLOG); nothing further is run"; exit 1; }
done

# ---- the runs
WHERE="$OUT/first_upload_$(date +%Y%m%d_%H%M%S)_$HOST"
[ ! -e "$WHERE" ] || { echo "$WHERE exists; nothing is started"; exit 1; }
CACHE="$(pwd -P)/$OUT/pet_mad_cache/${HOST}_card$CARD"   # pet_mad's cache: this card's own, absolute (as in the set)
mkdir -p "$WHERE/logs" "$WHERE/$LABEL" "$CACHE" || { echo "cannot create $WHERE or $CACHE"; exit 1; }
echo "$(date '+%F %T') $N runs of $LENGTH_PS ps planned in $WHERE on card $CARD of $HOST"
DONE=0
for S in $STEPS; do
  for R in $ROTATIONS; do
    name="m${S}_Ton_Foff"; [ "$R" = off ] && name="${name}_Roff"
    tries=0
    until cards_free "$CARD" > /dev/null; do              # the card is looked at before every run
      tries=$((tries + 1))
      [ $tries -ge 6 ] && { echo "$(date '+%F %T') card $CARD is no longer free ($(cards_free "$CARD")); $DONE of $N runs done, nothing further is run"; exit 1; }
      sleep 10
    done
    echo "$(date '+%F %T') card $CARD: $name starts ($LENGTH_PS ps, rotation $R)"
    XDG_CACHE_HOME="$CACHE" CUDA_VISIBLE_DEVICES="$CARD" "$FLASH_PY" eval/paper_water_older_format.py --label "$LABEL" -- \
      --kind flashmd --model "${MODEL[$S]}" --step_fs "$S" --thermostat on --fix off --rotation "$R" --drift_removal on \
      --length_ps "$LENGTH_PS" --out_dir "$WHERE/$LABEL/$name" --code_version "$CODE" >> "$WHERE/logs/$name.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') card $CARD: $name ended with exit code $rc (0 planned length reached; 2 ended by the stop rule; 3 error or interruption; 4 not exactly one model of the older interface, called once per step; 1 not run)"
    [ -f "$WHERE/$LABEL/$name/summary.json" ] && [ -f "$WHERE/$LABEL/$name/older_format.json" ] && [ $rc -ne 4 ] || { echo "$name has no summary or no record of its model file; $DONE of $N runs done, nothing further is run (see $WHERE/logs/$name.log)"; exit 1; }
    DONE=$((DONE + 1))
  done
done
echo "$(date '+%F %T') all $N runs have a summary: $WHERE"
exit 0
