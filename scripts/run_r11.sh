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
# Stage "download": the model files flashmd_{1,4,16,32,64}fs.pt from the authors' repository into the cache. The 8 fs
#   file already in the cache is not touched, so that the 8 fs rollout uses the very file R10 used.
# Stage "rollout": every model rolled out from R04's 126 starts (FlashMD environment), the 8 fs model first. Its result
#   is compared with R10's (the same file, the same test: the numbers have to agree). Then the measures of
#   eval/breakdown_organic.py on every new file (no graphics card).
# Stage "energy": the total energy of every rollout, with PET-MAD in worker processes.
# Nothing is overwritten or deleted: results/eval/r11 must not hold a result for a step length that is run again.
# Every line "exit code N" printed here is the exit code of the command named on that line.
STAGE="${1:-}"
OUT=results/eval/r11
STEPS="8 1 4 16 32 64"
R10_SHA=1eacc9e0573ce12bd9b49f3e10d0085161452535294fd901cfa886d3d241ec26      # the 8 fs model file R10 used
FLASH_PY=/storage3/lauren/code/flashmd/.venv/bin/python
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for f in results/eval/r04/trajectories.npz data/organic8/train.xyz data/organic8/test.xyz "$FLASH_PY"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done

# the one model file for a step length; the cache may hold it under several snapshot folders that point at one stored file
model_file() {
  mapfile -t FOUND < <(ls "$HF_HOME"/hub/models--lab-cosmo--flashmd/snapshots/*/flashmd_"$1"fs.pt 2>/dev/null | xargs -r -n 1 readlink -f | sort -u)
  if [ "${#FOUND[@]}" -ne 1 ]; then
    echo "expected exactly one flashmd_$1fs.pt in the cache on this node, found ${#FOUND[@]} different files: ${FOUND[*]:-none}" >&2
    return 1
  fi
  echo "${FOUND[0]}"
}

if [ "$STAGE" = "download" ]; then
  [ -d "$HF_HOME" ] || { echo "the cache $HF_HOME is not on this node"; exit 1; }
  "$FLASH_PY" - <<'EOF'
import hashlib
from huggingface_hub import hf_hub_download
for s in (1, 4, 16, 32, 64):
    path = hf_hub_download(repo_id="lab-cosmo/flashmd", filename=f"flashmd_{s}fs.pt", revision="main")
    with open(path, "rb") as f:
        print(f"{s} fs: {path}  sha256 {hashlib.sha256(f.read()).hexdigest()}", flush=True)
EOF
  rc=$?
  echo "$(date '+%F %T') download: exit code $rc"
  exit $rc

elif [ "$STAGE" = "rollout" ]; then
  [ -e results/eval/r10/summary.json ] || { echo "missing results/eval/r10/summary.json (the 8 fs result is compared with it)"; exit 1; }
  # everything is checked before anything is run
  for S in $STEPS; do
    [ -e "$OUT/${S}fs" ] && { echo "$OUT/${S}fs already exists; move it away before running this stage again"; exit 1; }
    model_file "$S" > /dev/null || exit 1
  done
  SHA8=$(sha256sum "$(model_file 8)" | cut -d' ' -f1)
  [ "$SHA8" = "$R10_SHA" ] || { echo "the 8 fs model file in the cache is not the file R10 used (sha256 $SHA8)"; exit 1; }
  for S in $STEPS; do
    O="$OUT/${S}fs"
    mkdir -p "$O"
    MODEL="$(model_file "$S")" || exit 1
    echo "== ${S} fs: model file $MODEL"
    sha256sum "$MODEL"
    # no download: the file is read from the cache
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${MAIN_GPU:-0}" "$FLASH_PY" eval/published_rollout_organic.py \
        --traj results/eval/r04/trajectories.npz --model "$MODEL" --step_fs "$S" --out_dir "$O" > "$O/run.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') ${S} fs rollout: exit code $rc"
    # 0: all checks passed. 3: only check 1 failed (a long step can make a first mistake above its limit); the file is complete.
    if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then
      echo "the ${S} fs rollout did not pass its checks (see $O/run.log); nothing further is run"; exit $rc
    fi
    if [ "$S" = "8" ]; then
      # the same model file through the same test as R10: the distances from the true position have to agree
      "$FLASH_PY" - "$O/summary.json" results/eval/r10/summary.json <<'EOF'
import json, sys
import numpy as np
new, old = (json.load(open(p)) for p in sys.argv[1:3])
worst = 0.0
for g, tab in old["distance_from_true_position_A"]["published"].items():
    for c, v in tab.items():
        if isinstance(v, list):
            worst = max(worst, float(np.abs(np.array(v) - np.array(new["distance_from_true_position_A"]["published"][g][c])).max()))
ok = worst < 0.01
print(f"8 fs against R10: largest difference in the distance from the true position, any group, class of atom and step: {worst:.2e} A "
      f"(limit 0.01 A): {'PASS' if ok else 'FAIL'}")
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
  done
  exit 0

elif [ "$STAGE" = "energy" ]; then
  for S in $STEPS; do
    O="$OUT/${S}fs"
    [ -e "$O/trajectories.npz" ] && [ -e "$O/summary.json" ] || { echo "run the rollout stage first ($O is not complete)"; exit 1; }
    if [ -e "$O/energy.json" ] || [ -e "$O/energy_workers" ]; then
      echo "$O already holds an energy result; move it away before running this stage again"; exit 1
    fi
    # only for a rollout in which every start was followed to the end and every check of the bookkeeping passed
    # (check 1, the size of the first mistake, is allowed to fail: see the rollout stage)
    "$FLASH_PY" -c "
import json, sys
s = json.load(open('$O/summary.json'))
bad = [k for k, v in s['checks'].items() if v is False and k != 'one_step_mistake_is_small']
if s['stopped_at_step'] or bad:
    print('$O: stopped starts', s['stopped_at_step'], 'or failed checks', bad, ': the energy is not computed')
    sys.exit(1)
" || exit 1
  done
  source env_train.sh >/dev/null 2>&1
  export OMP_NUM_THREADS=2
  WORST=0
  for S in $STEPS; do
    O="$OUT/${S}fs"
    mkdir -p "$O/energy_workers"
    CUDA_VISIBLE_DEVICES="" python eval/energy_saved_organic.py --traj "$O/trajectories.npz" --chains published,model \
        --out_dir "$O/energy_workers" --worker_python "$FLASH_PY" --worker_gpus "${WORKER_GPUS:-0,1,2,3,4,5,6,7}" --workers_per_gpu 3 > "$O/energy.log" 2>&1
    rc=$?
    # exit code 1 here can mean only that the exact trajectory's own energy check was above its limit (as in R08 and R10): read energy.log
    echo "$(date '+%F %T') ${S} fs total energy: exit code $rc"
    [ -e "$O/energy_workers/energy_organic.json" ] && cp "$O/energy_workers/energy_organic.json" "$O/energy.json"
    [ $rc -gt $WORST ] && WORST=$rc
  done
  exit $WORST

else
  echo "usage: bash scripts/run_r11.sh download|rollout|energy"; exit 1
fi
