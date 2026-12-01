#!/bin/bash
# R07 (approved by Lauren, 1 Dec 2026: "yes run those"). Run on a node from the repository root:
#   tmux new-session -d -s r07 "GPUS='0 1 2 3' bash scripts/run_r07.sh > results/eval/run_r07.log 2>&1"
# Four runs of eval/long_rollout_water.py side by side, one graphics card and 16 processors each:
# the main water model (300 epochs) and the three models of the same recipe trained for 100 epochs.
source env_train.sh >/dev/null 2>&1   # before set -u: activation scripts may read unset variables
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NAMES=(flashmd_water16_scratch e17_baseline_water16_all_s0 e17_baseline_water16_all_s1 e17_baseline_water16_all_s2)
OUTS=(results/eval/r07/main results/eval/r07/s0 results/eval/r07/s1 results/eval/r07/s2)
TRAJ=results/eval/r02/trajectories.npz
read -r -a CARDS <<< "${GPUS:-0 1 2 3}"   # graphics cards to use
[ "${#CARDS[@]}" -eq 4 ] || { echo "GPUS must list four graphics cards"; exit 1; }
[ -f "$TRAJ" ] || { echo "missing $TRAJ"; exit 1; }
for i in 0 1 2 3; do
  for f in results/runs/${NAMES[$i]}/model.pt configs/${NAMES[$i]}.yaml; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
  done
done
PIDS=()
for i in 0 1 2 3; do
  mkdir -p "${OUTS[$i]}"
  CUDA_VISIBLE_DEVICES=${CARDS[$i]} python eval/long_rollout_water.py results/runs/${NAMES[$i]}/model.pt configs/${NAMES[$i]}.yaml \
      --traj $TRAJ --n_steps "${N_STEPS:-1250}" --workers 16 --out_dir "${OUTS[$i]}" > "${OUTS[$i]}/run.log" 2>&1 &
  PIDS+=($!)
  echo "$(date '+%F %T') started ${NAMES[$i]} on graphics card ${CARDS[$i]}, output ${OUTS[$i]}"
done
for i in 0 1 2 3; do
  wait "${PIDS[$i]}"; rc=$?; echo "$(date '+%F %T') ${NAMES[$i]}: exit code $rc"
done
echo "$(date '+%F %T') done"
