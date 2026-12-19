#!/bin/bash
# Paper results, liquid water: the published FlashMD models with the paper's two corrections on and off, and the
# matching ordinary simulations. See experiments/paper_water/card.md and eval/paper_water.py.
# Run from the repository root, on torrnode7 (the published models and PET-MAD 1.0.0 are in the cache on that node).
# Logs are added to, never replaced (>>). Nothing is overwritten: a folder that exists is left alone.
#
# The graphics cards are named every time, and a card that is not free (500 MiB or more in use) stops the stage
# before anything is started: other people use the nodes.
#
#   1. once, no graphics card (about a minute): write PET-MAD 1.0.0 as a file for i-PI
#        mkdir -p results/paper/water && bash scripts/run_paper_water.sh export >> results/paper/water/run_paper_water.log 2>&1
#   2. a timing trial on one free card (six runs of 100 to 200 steps each, a few minutes):
#        tmux new-session -d -s pw_trial "MAIN_GPU=3 bash scripts/run_paper_water.sh trial >> results/paper/water/run_paper_water.log 2>&1"
#   3. the set, on the free cards that are named (one run at a time on each card):
#        tmux new-session -d -s pw_set "GPUS=3,4,5,6 bash scripts/run_paper_water.sh set >> results/paper/water/run_paper_water.log 2>&1"
#
# Stage "export": results/paper/water/potential/pet-mad-1.0.0.pt (+ extensions/, + a .json with its fingerprint).
# Stage "trial":  results/paper/water/trial_<time>/<run>/ for six short runs; prints seconds per step and, from
#                 them, the card-hours the set would take. It starts nothing else.
# Stage "set":    results/paper/water/<run>/ for 26 runs of LENGTH_PS (default 100) ps each:
#                   ref_Toff, ref_Ton                 ordinary simulation, thermostat off / on
#                   m<S>_T<on|off>_F<on|off>          the published model with steps of S fs (STEPS, default
#                                                     1 4 8 16 32 64), thermostat on / off, energy fix on / off
#                 A run folder that exists is skipped (finished if it holds summary.json, otherwise it is named as
#                 unfinished and left alone), so the stage can be started again for what is missing.
# Exit code: 0 the stage did all it planned; 1 otherwise (a refusal, an error, failed built-in tests, a run that
# wrote no summary, or a card that was no longer free). A run that the stop rule ended early counts as done.
STAGE="${1:-}"
OUT=results/paper/water
POT_VERSION=1.0.0
POT_DIR="$OUT/potential"
POT="$POT_DIR/pet-mad-$POT_VERSION.pt"
EXT="$POT_DIR/extensions"
LENGTH_PS="${LENGTH_PS:-100}"
STEPS="${STEPS:-1 4 8 16 32 64}"
declare -A SHA=(                                          # the published model files, as in scripts/run_r11_one_step.sh
  [1]=b08c59c491e0cdc0fe2102a41f697487b8ba8ff90f497dc93dbb132cb2a5c5a7
  [4]=6cc9a7ee78b58b9a6b9485f9120025d6b07e1b0678f9e413323fb59d2ba061fd
  [8]=1eacc9e0573ce12bd9b49f3e10d0085161452535294fd901cfa886d3d241ec26
  [16]=e59885704b99c645ade104f735bf3ab70ec7ce666b6b9d521ab547b4f3e90b2f
  [32]=417dacec5480044d9bf150c492b1aac1f58095c1437791b14ef4656f4d81eb1e
  [64]=5ea1027bd38757644508130e2953a99bc6678b6322303763197bcaf79c72886a
)
FLASH_PY="${FLASH_PY:-/storage3/lauren/code/flashmd/.venv/bin/python}"
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"
export HF_HUB_OFFLINE=1                                   # nothing is downloaded: what is not in the cache stops the run
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID                       # the programs number the cards as nvidia-smi does, so the card that was checked is the card that is used
CODE="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') run_paper_water.sh ${STAGE:-(no stage)} on $(hostname -s), code version $CODE"
[ -f scripts/cards.sh ] || { echo "run this from the repository root"; exit 1; }
source scripts/cards.sh
for f in "$FLASH_PY" eval/paper_water.py experiments/paper_water/water.xyz; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done

# the one model file for a step length, with the expected sha256 (copied from scripts/run_r11_one_step.sh)
model_file() {
  [ -n "${SHA[$1]:-}" ] || { echo "there is no published model for a step of '$1' fs" >&2; return 1; }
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

selftest() {                                              # in the FlashMD environment, without a graphics card
  mkdir -p "$OUT" || { echo "cannot create $OUT"; return 1; }
  echo "== $(date '+%F %T') $STAGE on $(hostname -s), code version $CODE" >> "$OUT/run_paper_water_selftest.log"
  CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/paper_water.py --selftest >> "$OUT/run_paper_water_selftest.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') built-in tests: exit code $rc"
  [ $rc -eq 0 ] || { echo "the built-in tests failed (see $OUT/run_paper_water_selftest.log); nothing further is run"; return 1; }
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

potential_ready() {
  [ -f "$POT" ] || { echo "missing $POT: run the export stage first"; return 1; }
  [ -d "$EXT" ] || { echo "missing $EXT (PET-MAD $POT_VERSION needs it): run the export stage first"; return 1; }
}

# one run. $1 card, $2 folder the run folder is made in, $3 name, $4 kind, $5 step (fs; empty for an ordinary
# simulation), $6 thermostat on|off, $7 energy fix on|off, $8 length in ps. Uses MODEL[step], filled before any run starts.
# Returns 0 if the run wrote summary.json (also when the stop rule ended it early), 1 otherwise.
one_run() {
  local card="$1" where="$2" name="$3" kind="$4" S="$5" T="$6" F="$7" len="$8" rc
  local args=(--kind "$kind" --thermostat "$T" --potential "$POT" --extensions "$EXT" --length_ps "$len"
              --out_dir "$where/$name" --code_version "$CODE")
  [ "$kind" = flashmd ] && args+=(--model "${MODEL[$S]}" --step_fs "$S" --fix "$F")
  mkdir -p "$where/logs"
  echo "$(date '+%F %T') card $card: $name starts ($len ps)"
  CUDA_VISIBLE_DEVICES="$card" "$FLASH_PY" eval/paper_water.py "${args[@]}" >> "$where/logs/$name.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') card $card: $name ended with exit code $rc (0 planned length reached, 2 ended early, 1 not run)"
  [ -f "$where/$name/summary.json" ]
}

# what the runs in a folder reached, from their summary.json files
report() {
  "$FLASH_PY" - "$@" <<'EOF'
import glob, json, os, sys
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "summary.json"))):
    s = json.load(open(f))
    rows.append(s)
    c = s.get("checks", {})
    print(f"{s['name']:16s} {s['steps_done']:7d} of {s['steps_planned']:7d} steps  {s['seconds_per_step'] or float('nan'):8.4f} s per step  "
          f"start {s['start']['temperature_K']:6.1f} K  last look {s['last_look']['temperature_K']:7.1f} K  "
          f"total energy {s['last_look']['total_energy_change_K_per_atom']:+9.2f} K per atom  ended: {s['ended']}")
    for k in sorted(c):
        print(f"    check {k}: {json.dumps(c[k])}")
if "--estimate" in sys.argv:
    def per_step(pred):
        v = [s["seconds_per_step"] for s in rows if pred(s) and s["seconds_per_step"]]
        return max(v) if v else None
    ref = per_step(lambda s: s["kind"] == "reference")
    on = per_step(lambda s: s["kind"] == "flashmd" and s["energy_fix"])
    off = per_step(lambda s: s["kind"] == "flashmd" and not s["energy_fix"])
    length_ps = float(sys.argv[sys.argv.index("--estimate") + 1])
    steps = [int(x) for x in sys.argv[sys.argv.index("--estimate") + 2].split()]
    if None in (ref, on, off):
        print("no estimate: a kind of run is missing from the trial")
    else:
        fs = length_ps * 1000.0
        h_ref = 2 * (fs / 0.25) * ref / 3600.0
        h_model = sum((fs // S) * 2 * (on + off) for S in steps) / 3600.0
        print(f"estimate for the set at {length_ps:g} ps (slowest trial run of each kind; runs that the stop rule ends early cost less): "
              f"ordinary simulations {h_ref:.1f} card-hours (two runs, each {h_ref / 2:.1f} hours, which is also the shortest the set can take), "
              f"model runs {h_model:.1f} card-hours, together {h_ref + h_model:.1f} card-hours")
EOF
}

if [ "$STAGE" = "export" ]; then
  one_at_a_time || exit 1
  selftest || exit 1
  CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/paper_water.py --export_potential "$POT_VERSION" --out_dir "$POT_DIR"
  rc=$?
  echo "$(date '+%F %T') export of PET-MAD $POT_VERSION: exit code $rc"
  exit $rc

elif [ "$STAGE" = "trial" ]; then
  [[ "${MAIN_GPU:-}" =~ ^[0-9]+$ ]] || { echo "name one free graphics card: MAIN_GPU=3 bash scripts/run_paper_water.sh trial"; exit 1; }
  MAIN_GPU=$((10#$MAIN_GPU))                                # 05 is card 5, for the check and for the program alike
  one_at_a_time || exit 1
  potential_ready || exit 1
  declare -A MODEL
  for S in 1 16 64; do MODEL[$S]="$(model_file "$S")" || exit 1; done
  cards_free "$MAIN_GPU" || { echo "nothing is started"; exit 1; }
  selftest || exit 1
  WHERE="$OUT/trial_$(date '+%Y%m%d_%H%M%S')"
  [ -e "$WHERE" ] && { echo "$WHERE exists; nothing is overwritten"; exit 1; }
  bad=0
  # name            kind      step thermostat fix  length in ps (100 to 200 steps each)
  one_run "$MAIN_GPU" "$WHERE" ref_Ton        reference ""   on  off 0.05 || bad=1
  one_run "$MAIN_GPU" "$WHERE" ref_Toff       reference ""   off off 0.05 || bad=1
  one_run "$MAIN_GPU" "$WHERE" m16_Ton_Fon    flashmd   16   on  on  1.6  || bad=1
  one_run "$MAIN_GPU" "$WHERE" m16_Toff_Foff  flashmd   16   off off 1.6  || bad=1
  one_run "$MAIN_GPU" "$WHERE" m1_Ton_Fon     flashmd   1    on  on  0.1  || bad=1
  one_run "$MAIN_GPU" "$WHERE" m64_Toff_Foff  flashmd   64   off off 6.4  || bad=1
  report "$WHERE" --estimate "$LENGTH_PS" "$STEPS"
  [ $bad -eq 0 ] || echo "a trial run wrote no summary (see $WHERE/logs)"
  exit $bad

elif [ "$STAGE" = "set" ]; then
  [[ "$LENGTH_PS" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "LENGTH_PS has to be a number of ps, got '$LENGTH_PS'"; exit 1; }
  one_at_a_time || exit 1
  potential_ready || exit 1
  declare -A MODEL
  for S in $STEPS; do MODEL[$S]="$(model_file "$S")" || exit 1; done
  cards_free "${GPUS:-}" || { echo "nothing is started. Name free cards: GPUS=3,4,5,6 bash scripts/run_paper_water.sh set"; exit 1; }
  selftest || exit 1
  IFS=',' read -r -a CARDS <<< "$GPUS"
  JOBS=("ref_Toff|reference||off|off" "ref_Ton|reference||on|off")      # the longest runs first
  for S in $STEPS; do for T in off on; do for F in off on; do
    JOBS+=("m${S}_T${T}_F${F}|flashmd|$S|$T|$F")
  done; done; done
  echo "$(date '+%F %T') ${#JOBS[@]} runs of $LENGTH_PS ps on cards ${CARDS[*]}, one at a time on each card"

  worker() {                                              # $1 index of the card in CARDS: every ${#CARDS[@]}-th run is this card's
    local i="$1" card=$((10#${CARDS[$1]})) j name kind S T F tries
    for ((j = i; j < ${#JOBS[@]}; j += ${#CARDS[@]})); do
      IFS='|' read -r name kind S T F <<< "${JOBS[$j]}"
      if [ -e "$OUT/$name" ]; then
        if [ -f "$OUT/$name/summary.json" ]; then echo "$name is finished ($OUT/$name/summary.json); skipped"
        else echo "$name: $OUT/$name exists without summary.json (unfinished, or running elsewhere); left alone"; fi
        continue
      fi
      tries=0
      until cards_free "$card" > /dev/null; do              # our own run that just ended may hold the card for a moment
        tries=$((tries + 1))
        if [ $tries -ge 6 ]; then
          echo "card $card is in use by someone else; the remaining runs of this card are not started: $(for ((; j < ${#JOBS[@]}; j += ${#CARDS[@]})); do printf '%s ' "${JOBS[$j]%%|*}"; done)"
          return 1
        fi
        sleep 10
      done
      one_run "$card" "$OUT" "$name" "$kind" "$S" "$T" "$F" "$LENGTH_PS" || echo "$name wrote no summary (see $OUT/logs/$name.log)"
    done
  }

  PIDS=()
  for i in "${!CARDS[@]}"; do worker "$i" & PIDS+=($!); done
  bad=0
  for pid in "${PIDS[@]}"; do wait "$pid" || bad=1; done
  report "$OUT"
  missing=0
  for spec in "${JOBS[@]}"; do
    name="${spec%%|*}"
    [ -f "$OUT/$name/summary.json" ] || { echo "no summary for $name"; missing=1; }
  done
  echo "$(date '+%F %T') set: ended"
  [ $bad -eq 0 ] && [ $missing -eq 0 ]
  exit $?

else
  echo "usage: bash scripts/run_paper_water.sh export|trial|set"
  exit 1
fi
