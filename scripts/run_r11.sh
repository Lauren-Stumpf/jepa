#!/bin/bash
# R11: the published FlashMD models with steps of 1, 4, 8, 16, 32 and 64 fs on our organic test, with no corrections
# (see experiments/R11/card.md). Three stages, each run from the repository root:
#
#   on torrnode7 (it has the cache with the 8 fs model; this stage fetches the five other model files, 50 MB each):
#     tmux new-session -d -s r11d "bash scripts/run_r11.sh download > results/eval/run_r11_download.log 2>&1"
#   then on torrnode7 (one graphics card, about 15 minutes):
#     tmux new-session -d -s r11 "MAIN_GPU=0 bash scripts/run_r11.sh rollout > results/eval/run_r11_rollout.log 2>&1"
#   then on torrnode15 (PET-MAD 1.0.0, for the total energy, is in the cache on that node's disk):
#     tmux new-session -d -s r11e "WORKER_GPUS=0,1,2,3,4,5,6,7 bash scripts/run_r11.sh energy > results/eval/run_r11_energy.log 2>&1"
#
# Stage "download": the model files flashmd_{1,4,16,32,64}fs.pt from the authors' repository into the cache, at one
#   fixed version of that repository, each compared with its expected sha256. The 8 fs file already in the cache is
#   not touched, so that the 8 fs rollout uses the very file R10 used.
# Stage "rollout": every model rolled out from R04's 126 starts (FlashMD environment), the 8 fs model first. Its result
#   is compared with R10's (the same file, the same test: the numbers have to agree). Then, for every model, the
#   measures of eval/breakdown_organic.py and the longest bond of every rollout (no graphics card).
# Stage "energy": the total energy of every rollout, with PET-MAD in worker processes that are started once.
#
# What stops what. A failed check of the bookkeeping (exit code 1 of the rollout program), a failed check 1 for a step
# of 8 fs or less (exit code 3: there it would point at a fault), or an 8 fs result that does not reproduce R10 stops
# the stage at once. A rollout in which a start returned a value that is not a number (exit code 2) is reported, gets
# no measures and no energy, and the other step lengths are still run; the stage then ends with exit code 2.
# A failed check 1 for a step longer than 8 fs is reported and accepted (a long step can make a large first mistake).
# Nothing is overwritten or deleted: a step length whose folder exists in results/eval/r11 is refused by the rollout
# stage; STEPS="16 32" (for example) runs only those step lengths.
# Every line "exit code N" printed here is the exit code of the command named on that line.
STAGE="${1:-}"
OUT=results/eval/r11
STEPS="${STEPS:-8 1 4 16 32 64}"
REVISION=3db49e39947829bee9aa53513ea9dbb5b12cfe1f        # the authors' repository lab-cosmo/flashmd as of 27 May 2026
declare -A SHA=(                                          # sha256 of each model file at that version; the 8 fs one is the file R10 used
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
for f in results/eval/r04/trajectories.npz data/organic8/train.xyz data/organic8/test.xyz "$FLASH_PY"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
for S in $STEPS; do
  [ -n "${SHA[$S]:-}" ] || { echo "no published model with a step of '$S' fs is known to this script (1, 4, 8, 16, 32, 64)"; exit 1; }
done

# the one model file for a step length: it has to exist and to have the expected sha256. The cache may hold it under
# several snapshot folders that point at one stored file; those count as one.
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

if [ "$STAGE" = "download" ]; then
  [ -d "$HF_HOME" ] || { echo "the cache $HF_HOME is not on this node"; exit 1; }
  WANT=""
  for S in $STEPS; do [ "$S" = "8" ] || WANT="$WANT $S:${SHA[$S]}"; done
  "$FLASH_PY" - "$REVISION" $WANT <<'EOF'
import hashlib
import sys
from huggingface_hub import hf_hub_download
bad = 0
for item in sys.argv[2:]:
    s, want = item.split(":")
    path = hf_hub_download(repo_id="lab-cosmo/flashmd", filename=f"flashmd_{s}fs.pt", revision=sys.argv[1])
    with open(path, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    print(f"{s} fs: {path}  sha256 {got}  {'as expected' if got == want else 'NOT THE EXPECTED FILE (' + want + ')'}", flush=True)
    bad += got != want
sys.exit(1 if bad else 0)
EOF
  rc=$?
  echo "$(date '+%F %T') download: exit code $rc"
  exit $rc

elif [ "$STAGE" = "rollout" ]; then
  # everything is checked before anything is run
  for S in $STEPS; do
    [ -e "$OUT/${S}fs" ] && { echo "$OUT/${S}fs already exists; move it away, or leave ${S} out of STEPS, before running this stage"; exit 1; }
    model_file "$S" > /dev/null || exit 1
    if [ "$S" = "8" ] && [ ! -e results/eval/r10/summary.json ]; then
      echo "missing results/eval/r10/summary.json (the 8 fs result is compared with it)"; exit 1
    fi
  done
  STOPPED=""
  for S in $STEPS; do
    O="$OUT/${S}fs"
    mkdir -p "$O"
    MODEL="$(model_file "$S")" || exit 1
    echo "== ${S} fs: model file $MODEL (sha256 as expected)"
    # no download: the file is read from the cache
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${MAIN_GPU:-0}" "$FLASH_PY" eval/published_rollout_organic.py \
        --traj results/eval/r04/trajectories.npz --model "$MODEL" --step_fs "$S" --out_dir "$O" > "$O/run.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') ${S} fs rollout: exit code $rc"
    if [ $rc -eq 2 ]; then
      echo "the ${S} fs rollout has a start that was not followed to the end (see $O/run.log): no measures and no energy for this step length; the others are still run"
      STOPPED="$STOPPED $S"
      continue
    fi
    if [ $rc -eq 3 ] && [ "$S" -gt 8 ]; then
      echo "the ${S} fs rollout failed check 1 only (a first mistake above its limit, see $O/run.log): accepted for a step longer than 8 fs"
    elif [ $rc -ne 0 ]; then
      echo "the ${S} fs rollout did not pass its checks (see $O/run.log); nothing further is run"; exit $rc
    fi
    if [ "$S" = "8" ]; then
      # the same model file through the same test as R10: the distances from the true position have to agree
      "$FLASH_PY" - "$O/summary.json" results/eval/r10/summary.json <<'EOF'
import json
import sys
import numpy as np
new, old = (json.load(open(p)) for p in sys.argv[1:3])
a, b = new["distance_from_true_position_A"]["published"], old["distance_from_true_position_A"]["published"]
problems = []
if set(a) != set(b):
    problems.append(f"groups differ: {sorted(a)} against {sorted(b)}")
worst, n = 0.0, 0
for g in sorted(set(a) & set(b)):
    if set(a[g]) != set(b[g]) or a[g].get("starts") != b[g].get("starts"):
        problems.append(f"{g}: classes or numbers of starts differ")
        continue
    for c, v in b[g].items():
        if isinstance(v, list):
            x, y = np.array(a[g][c], float), np.array(v, float)
            if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
                problems.append(f"{g}, {c}: different lengths or a value that is not a number")
                continue
            worst, n = max(worst, float(np.abs(x - y).max())), n + x.size
        elif v != a[g][c]:
            problems.append(f"{g}, {c}: {a[g][c]} against {v}")
if n == 0:
    problems.append("no value was compared")
ok = not problems and worst < 0.01
print(f"8 fs against R10: {n} distances from the true position compared (every group, class of atom and step); largest difference "
      f"{worst:.2e} A (limit 0.01 A){'; ' + '; '.join(problems) if problems else ''}: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
      rc=$?
      echo "$(date '+%F %T') 8 fs against R10: exit code $rc"
      [ $rc -eq 0 ] || { echo "the 8 fs result does not reproduce R10; nothing further is run"; exit $rc; }
    fi
    CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/breakdown_organic.py --traj "$O/trajectories.npz" --out "$O/breakdown.json" \
        --chains published,model > "$O/breakdown.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') ${S} fs measures: exit code $rc"
    [ $rc -eq 0 ] || { echo "the measures failed for ${S} fs (see $O/breakdown.log); nothing further is run"; exit $rc; }
    CUDA_VISIBLE_DEVICES="" "$FLASH_PY" eval/direct_measures_organic.py --bonds_of "$O/trajectories.npz" --chains published,model \
        --out "$O/bonds.json" > "$O/bonds.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') ${S} fs longest bonds: exit code $rc"
    [ $rc -eq 0 ] || { echo "the longest bonds failed for ${S} fs (see $O/bonds.log); nothing further is run"; exit $rc; }
  done
  if [ -n "$STOPPED" ]; then
    echo "step lengths with a start that was not followed to the end:$STOPPED"; exit 2
  fi
  exit 0

elif [ "$STAGE" = "energy" ]; then
  TRAJ=()
  DIRS=()
  TODO=""
  for S in $STEPS; do
    O="$OUT/${S}fs"
    [ -e "$O/trajectories.npz" ] && [ -e "$O/summary.json" ] || { echo "run the rollout stage first ($O is not complete)"; exit 1; }
    if [ -e "$O/energy.json" ] || [ -e "$O/energy_workers" ]; then
      echo "$O already holds an energy result or the folder of an earlier attempt: left as it is, not computed again"; continue
    fi
    # only for a rollout in which every start was followed to the end and every check of the bookkeeping passed
    # (check 1, the size of the first mistake, is allowed to fail for a step longer than 8 fs only: see the rollout stage)
    "$FLASH_PY" - "$O/summary.json" "$S" <<'EOF'
import json
import sys
s, step = json.load(open(sys.argv[1])), int(sys.argv[2])
bad = [k for k, v in s["checks"].items() if v is False and not (k == "one_step_mistake_is_small" and step > 8)]
if s["stopped_at_step"]:
    print(f"{sys.argv[1]}: starts not followed to the end {s['stopped_at_step']}: no energy for this step length")
    sys.exit(2)
if bad:
    print(f"{sys.argv[1]}: failed checks {bad}: the energy is not computed for any step length")
    sys.exit(1)
EOF
    rc=$?
    [ $rc -eq 2 ] && continue
    [ $rc -eq 0 ] || exit 1
    TRAJ+=("$O/trajectories.npz")
    DIRS+=("$O/energy_workers")
    TODO="$TODO $S"
  done
  [ "${#TRAJ[@]}" -gt 0 ] || { echo "no step length is left to compute"; exit 1; }
  echo "total energy for the step lengths:$TODO"
  source env_train.sh >/dev/null 2>&1
  export OMP_NUM_THREADS=2
  # our own model's energy is not computed again: its states are the same in every file and its energy is in results/eval/r10/energy.json
  CUDA_VISIBLE_DEVICES="" python eval/energy_saved_organic.py --traj "${TRAJ[@]}" --chains published \
      --out_dir "${DIRS[@]}" --worker_python "$FLASH_PY" --worker_gpus "${WORKER_GPUS:-0,1,2,3,4,5,6,7}" --workers_per_gpu 3 > "$OUT/energy_$(date '+%Y%m%d_%H%M%S').log" 2>&1
  rc=$?
  # exit code 1 can mean only that the exact trajectory's own energy check was above its limit (as in R08 and R10): the
  # lines below say for each step length whether its result was written
  echo "$(date '+%F %T') total energy: exit code $rc"
  MISSING=0
  for S in $TODO; do
    O="$OUT/${S}fs"
    if [ -e "$O/energy_workers/energy_organic.json" ]; then
      cp "$O/energy_workers/energy_organic.json" "$O/energy.json"
      echo "${S} fs: result written to $O/energy.json"
    else
      echo "${S} fs: NO RESULT WAS WRITTEN (the program stopped before it; see the energy log in $OUT)"; MISSING=1
    fi
  done
  [ $MISSING -eq 0 ] || exit 4
  exit $rc

else
  echo "usage: [STEPS=\"8 1 4 16 32 64\"] bash scripts/run_r11.sh download|rollout|energy"; exit 1
fi
