#!/bin/bash
# R14: what the models do to the fast vibrations (experiments/R14/card.md). Approved by Lauren, 8 Dec 2026
# ("do this for water and oragnic the published models"). Run every stage from the repository root.
# Nothing here trains a model. The published-model stage runs with HF_HUB_OFFLINE=1 (no download); the PET-MAD
# workers of the true-path stage run as in R04, R08 and R11, without that setting, from the file already in the cache.
#
# Every command below is given from the main copy of the repository on the cluster, with R14 standing for the R14
# checkout:   cd /storage3/lauren/code/jepa; R14=/storage3/lauren/code/jepa_r14/scripts/run_r14.sh
# 1. Water, a small batch first to time it (one graphics card, 2 test runs, 20 fs rollouts):
#      GPU=2 bash $R14 water_try
# 2. Water, the three models side by side (three graphics cards; a few minutes each):
#      tmux new-session -d -s r14w "GPUS='2 3 4' bash $R14 water >> results/eval/r14/run_water.log 2>&1"
# 3. Water, the numbers (processors only):
#      bash $R14 water_numbers >> results/eval/r14/run_water.log 2>&1
# 4. Organic, the true paths with PET-MAD (where PET-MAD 1.0.0 is in the cache). First a small batch to time it
#    (it writes try_organic_truth.npz, never the real file), then all 126 starts:
#      MAX_STARTS=6 AFTER_FS=40 WORKER_GPUS=0 bash $R14 organic_truth
#      tmux new-session -d -s r14t "WORKER_GPUS=0,4,5,6,7 bash $R14 organic_truth >> results/eval/r14/run_organic.log 2>&1"
# 5. Organic, the cycle time of every bond and how steady it is (processors only; no model):
#      bash $R14 organic_cycle_times >> results/eval/r14/run_organic.log 2>&1
# 6. Organic, the published 1 fs and 4 fs models (where the model files are in the cache: torrnode7):
#      tmux new-session -d -s r14o "GPUS='5 6' bash $R14 organic_models >> results/eval/r14/run_organic.log 2>&1"
# 7. Organic, the numbers (processors only):
#      bash $R14 organic_numbers >> results/eval/r14/run_organic.log 2>&1
# Pictures: python "$CODE_DIR/eval/vib_plots.py" results/eval/r14/water.json --out_dir results/eval/r14/figures  (and organic.json)
#
# Nothing is overwritten: a stage refuses to start if a file it would write exists.
#
# Where things are. The CODE is the copy of the repository this script sits in. The DATA and RESULTS (results/runs,
# results/eval, data/organic8/*.xyz, which are not in git) are looked for in the folder the script is started from.
# So the script can be started from the main copy on the cluster (/storage3/lauren/code/jepa) while the code comes
# from a separate checkout of the R14 branch, without changing the main copy's files:
#     cd /storage3/lauren/code/jepa && bash /storage3/lauren/code/jepa_r14/scripts/run_r14.sh water_try
STAGE="${1:-}"
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -d results/runs ] && [ -d results/eval ] || { echo "start this script from the copy of the repository that holds results/ and data/ (now in $(pwd))"; exit 1; }
OUT=results/eval/r14
FLASH_PY=/storage3/lauren/code/flashmd/.venv/bin/python
export HF_HOME="${HF_HOME:-/scratch/local/ssd/lauren/hf_cache}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$OUT"
CODE="$(git -C "$CODE_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -n "$(git -C "$CODE_DIR" status --porcelain --untracked-files=no 2>/dev/null)" ] && CODE="$CODE with uncommitted changes"
echo "== $(date '+%F %T') run_r14.sh ${STAGE:-(no stage)} on $(hostname -s), code $CODE_DIR at version $CODE, data and results in $(pwd)"

refuse_if_exists() { for f in "$@"; do [ -e "$f" ] && { echo "$f already exists; move it away before running this stage"; exit 1; }; done; }
need() { for f in "$@"; do [ -e "$f" ] || { echo "missing $f"; exit 1; }; done; }

# the one published model file for a step length, with the sha256 that R11 recorded
declare -A SHA=([1]=b08c59c491e0cdc0fe2102a41f697487b8ba8ff90f497dc93dbb132cb2a5c5a7 [4]=6cc9a7ee78b58b9a6b9485f9120025d6b07e1b0678f9e413323fb59d2ba061fd)
model_file() {
  mapfile -t FOUND < <(ls "$HF_HOME"/hub/models--lab-cosmo--flashmd/snapshots/*/flashmd_"$1"fs.pt 2>/dev/null | xargs -r -n 1 readlink -e | sort -u)
  [ "${#FOUND[@]}" -eq 1 ] || { echo "expected exactly one flashmd_$1fs.pt in the cache on this node, found ${#FOUND[@]}" >&2; return 1; }
  [ "$(sha256sum "${FOUND[0]}" | cut -d' ' -f1)" = "${SHA[$1]}" ] || { echo "flashmd_$1fs.pt in the cache is not the file R11 used" >&2; return 1; }
  echo "${FOUND[0]}"
}

if [ "$STAGE" = "water_try" ]; then
  source "$CODE_DIR/env_train.sh" >/dev/null 2>&1
  need results/runs/flashmd_water1_scratch/model.pt configs/flashmd_water1_scratch.yaml
  T="$OUT/try_water_1fs.npz"; rm -f "$T"
  /usr/bin/time -v env CUDA_VISIBLE_DEVICES="${GPU:-2}" python "$CODE_DIR/eval/vib_run_water.py" results/runs/flashmd_water1_scratch/model.pt configs/flashmd_water1_scratch.yaml \
      --step_fs 1 --max_runs 2 --rollout_fs 20 --one_step_last_fs 370 --out "$T" 2>&1 | grep -v "^\s*\(Page\|Swaps\|File system\|Socket\|Signals\|Voluntary\|Involuntary\|Average\|Major\|Minor\|Exit\|Command being\)"
  echo "$(date '+%F %T') water_try: exit code ${PIPESTATUS[0]}"

elif [ "$STAGE" = "water" ]; then
  source "$CODE_DIR/env_train.sh" >/dev/null 2>&1
  read -r -a CARDS <<< "${GPUS:-2 3 4}"
  [ "${#CARDS[@]}" -eq 3 ] || { echo "GPUS must list three graphics cards"; exit 1; }
  STEPS=(1 4 16)
  for S in "${STEPS[@]}"; do
    need "results/runs/flashmd_water${S}_scratch/model.pt" "configs/flashmd_water${S}_scratch.yaml"
    refuse_if_exists "$OUT/water_${S}fs.npz"
  done
  PIDS=()
  for i in 0 1 2; do
    S=${STEPS[$i]}
    CUDA_VISIBLE_DEVICES=${CARDS[$i]} python "$CODE_DIR/eval/vib_run_water.py" "results/runs/flashmd_water${S}_scratch/model.pt" "configs/flashmd_water${S}_scratch.yaml" \
        --step_fs "$S" --out "$OUT/water_${S}fs.npz" >> "$OUT/water_${S}fs.log" 2>&1 &
    PIDS+=($!)
    echo "$(date '+%F %T') started the ${S} fs water model on graphics card ${CARDS[$i]} (log $OUT/water_${S}fs.log)"
  done
  RC=0
  for i in 0 1 2; do
    wait "${PIDS[$i]}"; rc=$?; echo "$(date '+%F %T') ${STEPS[$i]} fs water model: exit code $rc"; [ $rc -eq 0 ] || RC=$rc
  done
  exit $RC

elif [ "$STAGE" = "water_numbers" ]; then
  source "$CODE_DIR/env_train.sh" >/dev/null 2>&1
  need "$OUT/water_1fs.npz" "$OUT/water_4fs.npz" "$OUT/water_16fs.npz"
  refuse_if_exists "$OUT/water.json"
  CUDA_VISIBLE_DEVICES="" python "$CODE_DIR/eval/vib_analyse_water.py" --models "$OUT/water_1fs.npz" "$OUT/water_4fs.npz" "$OUT/water_16fs.npz" --out "$OUT/water.json"
  rc=$?; echo "$(date '+%F %T') water numbers: exit code $rc"; exit $rc

elif [ "$STAGE" = "organic_truth" ]; then
  need results/eval/r04/trajectories.npz data/organic8/train.xyz data/organic8/test.xyz "$FLASH_PY"
  ls "$HOME"/.cache/pet-mad/*1.0.0* >/dev/null 2>&1 || { echo "PET-MAD 1.0.0 is not in $HOME/.cache/pet-mad on this node; it would be downloaded. Stopped."; exit 1; }
  STAMP="$(date '+%Y%m%d_%H%M%S')"
  if [ -n "${MAX_STARTS:-}" ]; then T="$OUT/try_organic_truth.npz"; rm -f "$T"; else T="$OUT/organic_truth.npz"; refuse_if_exists "$T"; fi
  CUDA_VISIBLE_DEVICES="" "$FLASH_PY" "$CODE_DIR/eval/vib_run_organic.py" truth --traj results/eval/r04/trajectories.npz --out "$T" \
      --after_fs "${AFTER_FS:-1000}" --worker_python "$FLASH_PY" --worker_gpus "${WORKER_GPUS:-0,4,5,6,7}" --workers_per_gpu 3 --log_dir "$OUT/truth_workers_$STAMP" ${MAX_STARTS:+--max_starts "$MAX_STARTS"}
  rc=$?; echo "$(date '+%F %T') organic true paths ($T): exit code $rc"; exit $rc

elif [ "$STAGE" = "organic_cycle_times" ]; then
  need "$OUT/organic_truth.npz" "$FLASH_PY"
  refuse_if_exists "$OUT/organic_cycle_times.json"
  CUDA_VISIBLE_DEVICES="" "$FLASH_PY" "$CODE_DIR/eval/vib_cycle_times.py" --truth "$OUT/organic_truth.npz" --workers 16 --out "$OUT/organic_cycle_times.json"
  rc=$?; echo "$(date '+%F %T') organic cycle times: exit code $rc"; exit $rc

elif [ "$STAGE" = "organic_models" ]; then
  export HF_HUB_OFFLINE=1
  need "$OUT/organic_truth.npz" "$FLASH_PY"
  read -r -a CARDS <<< "${GPUS:-5 6}"
  [ "${#CARDS[@]}" -eq 2 ] || { echo "GPUS must list two graphics cards"; exit 1; }
  STEPS=(1 4)
  for S in "${STEPS[@]}"; do refuse_if_exists "$OUT/organic_${S}fs.npz"; model_file "$S" > /dev/null || exit 1; done
  PIDS=()
  for i in 0 1; do
    S=${STEPS[$i]}
    MODEL="$(model_file "$S")" || exit 1
    CUDA_VISIBLE_DEVICES=${CARDS[$i]} "$FLASH_PY" "$CODE_DIR/eval/vib_run_organic.py" model --truth "$OUT/organic_truth.npz" --model "$MODEL" --step_fs "$S" \
        --out "$OUT/organic_${S}fs.npz" ${MAX_STARTS:+--max_starts "$MAX_STARTS"} >> "$OUT/organic_${S}fs.log" 2>&1 &
    PIDS+=($!)
    echo "$(date '+%F %T') started the published ${S} fs model on graphics card ${CARDS[$i]} (log $OUT/organic_${S}fs.log)"
  done
  RC=0
  for i in 0 1; do
    wait "${PIDS[$i]}"; rc=$?; echo "$(date '+%F %T') published ${STEPS[$i]} fs model: exit code $rc"; [ $rc -eq 0 ] || RC=$rc
  done
  exit $RC

elif [ "$STAGE" = "organic_numbers" ]; then
  need "$OUT/organic_truth.npz" "$OUT/organic_1fs.npz" "$OUT/organic_4fs.npz"
  refuse_if_exists "$OUT/organic.json"
  CUDA_VISIBLE_DEVICES="" "$FLASH_PY" "$CODE_DIR/eval/vib_analyse_organic.py" --truth "$OUT/organic_truth.npz" --models "$OUT/organic_1fs.npz" "$OUT/organic_4fs.npz" --out "$OUT/organic.json"
  rc=$?; echo "$(date '+%F %T') organic numbers: exit code $rc"; exit $rc

else
  echo "usage: bash scripts/run_r14.sh water_try|water|water_numbers|organic_truth|organic_models|organic_numbers"; exit 1
fi
