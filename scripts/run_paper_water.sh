#!/bin/bash
# Paper results, liquid water: the published FlashMD models with the paper's two corrections on and off, and the
# matching ordinary simulations. See experiments/paper_water/card.md and eval/paper_water.py.
# Run from the repository root, on a node that has the published models in its cache (torrnode7, torrnode12; PET-MAD
# 1.0.0's checkpoint, needed by the export stage only, is in the cache of torrnode7).
# Logs are added to, never replaced (>>). Nothing is overwritten and nothing is deleted: a folder that exists is left alone.
#
# The graphics cards are named every time. A card that is not free (500 MiB or more in use) stops the stage before
# anything is started, and every single run looks at its card again before it starts: other people use the nodes.
#
#   1. once, no graphics card (about a minute): write PET-MAD 1.0.0 as a file for i-PI
#        mkdir -p results/paper/water && bash scripts/run_paper_water.sh export >> results/paper/water/run_paper_water_$(hostname -s).log 2>&1
#   2. a timing trial on one free card (seven short runs, a few minutes):
#        tmux new-session -d -s pw_trial "MAIN_GPU=0 bash scripts/run_paper_water.sh trial >> results/paper/water/run_paper_water_$(hostname -s).log 2>&1"
#   3. the set, on the free cards that are named (one run at a time on each card):
#        tmux new-session -d -s pw_set "GPUS=0,1 bash scripts/run_paper_water.sh set >> results/paper/water/run_paper_water_$(hostname -s).log 2>&1"
#      The set can be started again later, on the same node or another one, with other free cards (another tmux
#      session name): every start takes only runs that no start has taken yet.
#
# Stage "export": results/paper/water/potential/pet-mad-1.0.0.pt (+ extensions/, + a .json with its fingerprint).
# Stage "trial":  results/paper/water/trial_<time>/<run>/ for seven short runs; prints seconds per step and, from
#                 them, the card-hours the set would take. It starts nothing else.
# Stage "set":    results/paper/water/<LENGTH_PS>ps/<run>/ for 98 runs of LENGTH_PS (default 100) ps each:
#                   ref_Toff, ref_Ton                 ordinary simulation, thermostat off / on
#                   m<S>_T<on|off>_F<on|off>          the published model with steps of S fs (STEPS, default
#                                                     1 4 8 16 32 64), thermostat on / off, energy fix on / off,
#                                                     everything else as in the paper (24 runs)
#                   ..._Roff, ..._Doff, ..._Roff_Doff the same 24 with the random rotation off, with the removal
#                                                     of whole-box motion off, and with both off (ROTATION and
#                                                     DRIFT, default "on off" each; "on" alone leaves a switch on)
#                 The runs are taken in that order (the ordinary simulations, then the 24 as in the paper, then the
#                 others). Each card takes the next run nobody has taken: taking a run is making the folder
#                 <LENGTH_PS>ps/claims/<run> (it holds a line saying which node, card and start took it), which only
#                 one start can do. A run that was taken is never taken again, also if it failed (its folder then
#                 holds ended_by_error.json, or no record at all); to repeat it, a person moves its folder and its
#                 claim away by hand. A card whose run ends without a summary takes no more runs (second review,
#                 19 Dec: otherwise a start that cannot run anything would take, and lose, every run of the set).
#                 The set is refused on a node that has no complete trial of its own.
#
# Stopping: one run by "kill <pid>" of its python program (i-PI catches the signal; the run ends within about a
# second, writes ended_by_error.json and no summary.json, counts as unfinished, and its card takes no more runs).
# A whole start by "tmux kill-session -t <its session>" (ends the script, its workers and its runs at once; the runs
# in flight are left without any record). Not by "kill" of the script alone: its workers would go on.
#
# Exit code: 0 the stage did all it planned and every run has its summary; 1 otherwise (a refusal, an error, failed
# built-in tests, a card that was no longer free, or a run without a summary: failed, or still running under another
# start). A run that the stop rule ended early (too hot, or not a number) has a summary and counts as done.
STAGE="${1:-}"
OUT=results/paper/water
POT_VERSION=1.0.0
POT_DIR="$OUT/potential"
POT="$POT_DIR/pet-mad-$POT_VERSION.pt"
EXT="$POT_DIR/extensions"
LENGTH_PS="${LENGTH_PS:-100}"
STEPS="${STEPS:-1 4 8 16 32 64}"
ROTATION="${ROTATION:-on off}"                            # the random rotation before every model step: the settings to run
DRIFT="${DRIFT:-on off}"                                  # the removal of whole-box motion: the settings to run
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
HOST="$(hostname -s)"
echo "== $(date '+%F %T') run_paper_water.sh ${STAGE:-(no stage)} on $HOST, code version $CODE"
[ -f scripts/cards.sh ] || { echo "run this from the repository root"; exit 1; }
source scripts/cards.sh
for f in "$FLASH_PY" eval/paper_water.py experiments/paper_water/water.xyz; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
[[ "$LENGTH_PS" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "LENGTH_PS has to be a number of ps, got '$LENGTH_PS'"; exit 1; }
LENGTH_PS="$(printf '%g' "$LENGTH_PS")"                    # one spelling per length (100.0 is 100): it names the folder of the set
for word in $ROTATION $DRIFT; do
  [ "$word" = on ] || [ "$word" = off ] || { echo "ROTATION and DRIFT are lists of on and off, got '$ROTATION' and '$DRIFT'"; exit 1; }
done
[ -n "${ROTATION// /}" ] && [ -n "${DRIFT// /}" ] || { echo "ROTATION and DRIFT each need at least one of on, off"; exit 1; }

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
  echo "== $(date '+%F %T') $STAGE on $HOST, code version $CODE" >> "$OUT/run_paper_water_selftest.log"
  CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/paper_water.py --selftest >> "$OUT/run_paper_water_selftest.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') built-in tests: exit code $rc"
  [ $rc -eq 0 ] || { echo "the built-in tests failed (see $OUT/run_paper_water_selftest.log); nothing further is run"; return 1; }
}

# one export at a time: a second start while the first runs stops here (the lock is released when this script ends)
one_at_a_time() {
  mkdir -p "$OUT" || { echo "cannot create $OUT; nothing is started"; return 1; }
  if command -v flock >/dev/null; then
    exec 9>"$OUT/.lock_$STAGE" || { echo "cannot write in $OUT; nothing is started"; return 1; }
    flock -n 9 || { echo "another start of the $STAGE stage is running (lock $OUT/.lock_$STAGE); nothing is started"; return 1; }
  else
    echo "note: flock is not installed, so two starts at the same moment are not prevented"
  fi
}

# This start keeps the named cards of this node to itself for as long as it runs: one lock file per card, the same
# files for the trial and the set, so that no two starts of this script use one card (a run that has just begun
# holds no memory on its card yet, and the look at the card alone would not see it). $1: cards, separated by commas.
hold_cards() {
  local c fd
  mkdir -p "$OUT/card_locks" || { echo "cannot create $OUT/card_locks; nothing is started"; return 1; }
  command -v flock >/dev/null || { echo "flock is not installed, so a card cannot be kept to one start; nothing is started"; return 1; }
  for c in ${1//,/ }; do
    c=$((10#$c))
    exec {fd}>"$OUT/card_locks/${HOST}_card$c" || { echo "cannot write in $OUT/card_locks; nothing is started"; return 1; }
    flock -n "$fd" || { echo "card $c of $HOST is held by another start of this script (lock $OUT/card_locks/${HOST}_card$c); nothing is started"; return 1; }
  done
}

# Before every single run: wait until the card is free (our own run that has just ended may hold it for a moment);
# if it stays in use for a minute, someone else has it, and this returns 1. $1: one card.
card_ready() {
  local tries=0
  until cards_free "$1" > /dev/null; do
    tries=$((tries + 1))
    [ $tries -ge 6 ] && return 1
    sleep 10
  done
  return 0
}

# the set is only started on a node where the trial has run to the end: a folder trial_<time>_<this node> with seven summaries
trial_done_here() {
  local d
  for d in "$OUT"/trial_*_"$HOST"; do
    [ -d "$d" ] && [ "$(ls "$d"/*/summary.json 2>/dev/null | wc -l)" -ge 7 ] && return 0
  done
  return 1
}

potential_ready() {
  [ -f "$POT" ] || { echo "missing $POT: run the export stage first"; return 1; }
  [ -d "$EXT" ] || { echo "missing $EXT (PET-MAD $POT_VERSION needs it): run the export stage first"; return 1; }
}

# the folder name of a run, the same rule as run_name in eval/paper_water.py (which refuses a folder with another name):
# $1 kind, $2 step, $3 thermostat on|off, $4 energy fix on|off, $5 rotation on|off, $6 drift removal on|off
run_name() {
  local n
  if [ "$1" = reference ]; then n="ref_T$3"; else n="m$2_T$3_F$4"; [ "$5" = off ] && n+="_Roff"; fi
  [ "$6" = off ] && n+="_Doff"
  echo "$n"
}

# one run. $1 card, $2 folder the run folder is made in, $3 kind, $4 step (fs; empty for an ordinary simulation),
# $5 thermostat on|off, $6 energy fix on|off, $7 random rotation on|off (empty for an ordinary simulation),
# $8 removal of whole-box motion on|off, $9 length in ps; further arguments are passed on to the program.
# Uses MODEL[step], filled before any run starts. Returns 0 if the run wrote summary.json (the planned length was
# reached, or the stop rule ended it), 1 otherwise (an error, an interruption, or it never started).
one_run() {
  local card="$1" where="$2" kind="$3" S="$4" T="$5" F="$6" R="$7" D="$8" len="$9" rc name
  shift 9
  name="$(run_name "$kind" "$S" "$T" "$F" "$R" "$D")"
  local args=(--kind "$kind" --thermostat "$T" --drift_removal "$D" --potential "$POT" --extensions "$EXT" --length_ps "$len"
              --out_dir "$where/$name" --code_version "$CODE" "$@")
  [ "$kind" = flashmd ] && args+=(--model "${MODEL[$S]}" --step_fs "$S" --fix "$F" --rotation "$R")
  mkdir -p "$where/logs"
  echo "$(date '+%F %T') card $card: $name starts ($len ps)"
  CUDA_VISIBLE_DEVICES="$card" "$FLASH_PY" eval/paper_water.py "${args[@]}" >> "$where/logs/$name.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') card $card: $name ended with exit code $rc (0 planned length reached; 2 ended by the stop rule; 3 error or interruption, unfinished; 1 not run)"
  [ -f "$where/$name/summary.json" ]
}

# what the runs in a folder reached, from their summary.json files (and, marked, from ended_by_error.json files)
report() {
  "$FLASH_PY" - "$@" <<'EOF'
import glob, json, os, sys
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "summary.json")) + glob.glob(os.path.join(sys.argv[1], "*", "ended_by_error.json"))):
    try:
        s = json.load(open(f))
    except ValueError:                                         # another start may be writing it at this moment
        print(f"{os.path.basename(os.path.dirname(f)):24s} (its record could not be read just now)")
        continue
    unfinished = os.path.basename(f) != "summary.json"
    if not unfinished:
        rows.append(s)
    if "last_look" not in s:                                   # ended before the first step
        print(f"{s['name']:24s} UNFINISHED: {s['ended']}")
        continue
    c = s.get("checks", {})
    per_step = s.get("seconds_per_step_after_first_chunk") or s.get("seconds_per_step") or float("nan")
    print(f"{s['name']:24s} {s['steps_done']:7d} of {s['steps_planned']:7d} steps  {per_step:8.4f} s per step  "
          f"start {s['start']['temperature_K']:6.1f} K  last look {s['last_look']['temperature_K']:7.1f} K  "
          f"total energy {s['last_look']['total_energy_change_K_per_atom']:+9.2f} K per atom  "
          f"{'UNFINISHED: ' if unfinished else 'ended: '}{s['ended']}")
    for k in sorted(c):
        print(f"    check {k}: {json.dumps(c[k])}")
if "--estimate" in sys.argv:
    def per_step(pred):                                        # the slowest of the trial runs of one kind, first chunk left out
        v = [s.get("seconds_per_step_after_first_chunk") or s.get("seconds_per_step") for s in rows if pred(s)]
        v = [x for x in v if x]
        return max(v) if v else None
    ref = per_step(lambda s: s["kind"] == "reference")
    on = per_step(lambda s: s["kind"] == "flashmd" and s["energy_fix"])
    off = per_step(lambda s: s["kind"] == "flashmd" and not s["energy_fix"])
    length_ps = float(sys.argv[sys.argv.index("--estimate") + 1])
    steps = [int(x) for x in sys.argv[sys.argv.index("--estimate") + 2].split()]
    combos = int(sys.argv[sys.argv.index("--estimate") + 3])     # settings of rotation x settings of drift removal
    if None in (ref, on, off):
        print("no estimate: a kind of run is missing from the trial")
    else:
        fs = length_ps * 1000.0
        h_ref = 2 * (fs / 0.25) * ref / 3600.0
        h_24 = sum((fs // S) * 2 * (on + off) for S in steps) / 3600.0      # thermostat on/off x fix on/off, for every step length
        print(f"estimate for the set at {length_ps:g} ps (slowest trial run of each kind, its first chunk left out; runs that the stop rule ends early cost less): "
              f"ordinary simulations {h_ref:.1f} card-hours (two runs, each {h_ref / 2:.1f} hours, which is also the shortest the set can take), "
              f"model runs as in the paper {h_24:.1f} card-hours, all {combos} settings of rotation and drift removal {combos * h_24:.1f} card-hours, "
              f"together {h_ref + combos * h_24:.1f} card-hours")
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
  [[ "${MAIN_GPU:-}" =~ ^[0-9]+$ ]] || { echo "name one free graphics card: MAIN_GPU=0 bash scripts/run_paper_water.sh trial"; exit 1; }
  MAIN_GPU=$((10#$MAIN_GPU))                                # 05 is card 5, for the check and for the program alike
  potential_ready || exit 1
  declare -A MODEL
  for S in 1 16 64; do MODEL[$S]="$(model_file "$S")" || exit 1; done
  cards_free "$MAIN_GPU" || { echo "nothing is started"; exit 1; }
  hold_cards "$MAIN_GPU" || exit 1
  selftest || exit 1
  WHERE="$OUT/trial_$(date '+%Y%m%d_%H%M%S')_$HOST"
  [ -e "$WHERE" ] && { echo "$WHERE exists; nothing is overwritten"; exit 1; }
  bad=0
  trial_run() {                                             # one_run after a look at the card; the state is looked at every 16 fs, so that every run has several chunks to time
    card_ready "$MAIN_GPU" || { echo "card $MAIN_GPU is in use by someone else; the remaining trial runs are not started"; return 2; }
    one_run "$MAIN_GPU" "$WHERE" "$@" --check_every_fs 16 || bad=1
  }
  #         kind      step thermostat fix rotation drift-removal length in ps
  trial_run reference ""   on         off ""       on            0.2  &&    # ref_Ton, 800 steps
  trial_run reference ""   off        off ""       on            0.2  &&    # ref_Toff, 800 steps
  trial_run flashmd   16   on         on  on       on            1.6  &&    # m16_Ton_Fon, 100 steps
  trial_run flashmd   16   off        off on       on            1.6  &&    # m16_Toff_Foff, 100 steps
  trial_run flashmd   16   off        off off      off           1.6  &&    # m16_Toff_Foff_Roff_Doff, 100 steps
  trial_run flashmd   1    on         on  on       on            0.16 &&    # m1_Ton_Fon, 160 steps
  trial_run flashmd   64   off        off on       on            6.4  ||    # m64_Toff_Foff, 100 steps
  bad=1
  NR=$(wc -w <<< "$ROTATION"); ND=$(wc -w <<< "$DRIFT")
  report "$WHERE" --estimate "$LENGTH_PS" "$STEPS" "$((NR * ND))"
  if [ $bad -eq 0 ]; then echo "$(date '+%F %T') trial: all seven runs wrote a summary"
  else echo "$(date '+%F %T') trial: NOT all seven runs wrote a summary (see $WHERE/logs)"; fi
  exit $bad

elif [ "$STAGE" = "set" ]; then
  SET="$OUT/${LENGTH_PS}ps"                                 # the length is part of the path: a set of another length is another set
  potential_ready || exit 1
  declare -A MODEL
  for S in $STEPS; do MODEL[$S]="$(model_file "$S")" || exit 1; done
  trial_done_here || { echo "no complete trial on $HOST (a folder $OUT/trial_<time>_$HOST with seven summaries): run the trial stage on this node first; nothing is started"; exit 1; }
  cards_free "${GPUS:-}" || { echo "nothing is started. Name free cards: GPUS=0,1 bash scripts/run_paper_water.sh set"; exit 1; }
  hold_cards "$GPUS" || exit 1
  selftest || exit 1
  IFS=',' read -r -a CARDS <<< "$GPUS"
  # a run is "name|kind|step|thermostat|fix|rotation|drift removal". The two ordinary simulations come first (the
  # longest runs), then the model runs with rotation and drift removal as in the paper (if asked for), then the others.
  JOBS=("ref_Toff|reference||off|off||on" "ref_Ton|reference||on|off||on")
  for D in on off; do for R in on off; do
    [[ " $ROTATION " == *" $R "* ]] && [[ " $DRIFT " == *" $D "* ]] || continue
    for S in $STEPS; do for T in off on; do for F in off on; do
      JOBS+=("$(run_name flashmd "$S" "$T" "$F" "$R" "$D")|flashmd|$S|$T|$F|$R|$D")
    done; done; done
  done; done
  mkdir -p "$SET/claims" || { echo "cannot create $SET/claims; nothing is started"; exit 1; }
  echo "$(date '+%F %T') ${#JOBS[@]} runs of $LENGTH_PS ps planned in $SET; this start uses cards ${CARDS[*]} of $HOST, one run at a time on each card"

  # One card: as long as the card is free, take the next run of the list that nobody has taken, and run it. Taking a
  # run is making the folder claims/<run>: mkdir succeeds for one taker only, also between two starts on two nodes
  # (the folder is on the shared disk). The card is looked at before a run is taken, so a taken run is always started.
  # A run that ends without a summary stops its card: whatever broke it may break every run, and each broken run
  # would use up a claim.
  worker() {
    local card=$((10#$1)) spec name kind S T F R D took
    while :; do
      card_ready "$card" || { echo "card $card is in use by someone else; this card takes no more runs"; return 1; }
      took=""
      for spec in "${JOBS[@]}"; do
        name="${spec%%|*}"
        [ -e "$SET/$name" ] && continue                     # a run folder is never touched again
        if mkdir "$SET/claims/$name" 2>/dev/null; then
          took="$spec"
          echo "$HOST card $card, start with process $$ at $(date '+%F %T'), code version $CODE" > "$SET/claims/$name/taken_by"
          break
        fi
        # mkdir failed: taken already (by another card or another start), or the folder could not be made at all
        [ -d "$SET/claims/$name" ] || { echo "cannot make $SET/claims/$name (disk full? no permission?); card $card takes no more runs"; return 1; }
      done
      [ -n "$took" ] || return 0                            # nothing left to take
      IFS='|' read -r name kind S T F R D <<< "$took"
      one_run "$card" "$SET" "$kind" "$S" "$T" "$F" "$R" "$D" "$LENGTH_PS" || { echo "$name wrote no summary (see $SET/logs/$name.log); card $card takes no more runs"; return 1; }
    done
  }

  PIDS=()
  for c in "${CARDS[@]}"; do worker "$c" & PIDS+=($!); done
  bad=0
  for pid in "${PIDS[@]}"; do wait "$pid" || bad=1; done
  report "$SET"
  missing=0
  for spec in "${JOBS[@]}"; do
    name="${spec%%|*}"
    [ -f "$SET/$name/summary.json" ] || { echo "no summary for $name (failed: see $SET/logs/$name.log; or taken by another start and still running)"; missing=$((missing + 1)); }
  done
  echo "$(date '+%F %T') set: this start has ended; $(( ${#JOBS[@]} - missing )) of ${#JOBS[@]} runs have a summary"
  [ $bad -eq 0 ] && [ $missing -eq 0 ]
  exit $?

else
  echo "usage: bash scripts/run_paper_water.sh export|trial|set"
  exit 1
fi
