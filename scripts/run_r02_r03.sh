#!/bin/bash
# R02 and R03 (approved by Lauren, 30 Nov 2026: "do all three"). Run on torrnode7 from the repository root:
#   tmux new-session -d -s r02r03 "GPUS='0 1 3 4' bash scripts/run_r02_r03.sh > results/eval/run_r02_r03.log 2>&1"
# Four runs of eval/rollout_error_water.py with --random_direction, side by side, one graphics card each:
#   R02: the R01 model;  R03: the three seeds of the same recipe trained for 100 epochs.
source env_train.sh >/dev/null 2>&1   # before set -u: activation scripts may read unset variables
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NAMES=(flashmd_water16_scratch e17_baseline_water16_all_s0 e17_baseline_water16_all_s1 e17_baseline_water16_all_s2)
OUTS=(results/eval/r02 results/eval/r03/s0 results/eval/r03/s1 results/eval/r03/s2)
read -r -a CARDS <<< "${GPUS:-0 1 2 3}"   # graphics cards to use, e.g. GPUS="0 1 3 4" when another user is on card 2
[ "${#CARDS[@]}" -eq 4 ] || { echo "GPUS must list four graphics cards"; exit 1; }
for i in 0 1 2 3; do
  for f in results/runs/${NAMES[$i]}/model.pt configs/${NAMES[$i]}.yaml; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
  done
done
PIDS=()
for i in 0 1 2 3; do
  mkdir -p "${OUTS[$i]}"
  CUDA_VISIBLE_DEVICES=${CARDS[$i]} python eval/rollout_error_water.py results/runs/${NAMES[$i]}/model.pt configs/${NAMES[$i]}.yaml \
      --random_direction --workers 16 --out_dir "${OUTS[$i]}" > "${OUTS[$i]}/run.log" 2>&1 &
  PIDS+=($!)
  echo "$(date '+%F %T') started ${NAMES[$i]} on graphics card ${CARDS[$i]}, output ${OUTS[$i]}"
done
FAILED=0
for i in 0 1 2 3; do
  if wait "${PIDS[$i]}"; then echo "$(date '+%F %T') ${NAMES[$i]}: finished, all checks passed"
  else echo "$(date '+%F %T') ${NAMES[$i]}: exit code not 0 (a check failed or the run stopped; see ${OUTS[$i]}/run.log)"; FAILED=$((FAILED + 1)); fi
done
echo "$(date '+%F %T') done; $FAILED of 4 with a non-zero exit code"
