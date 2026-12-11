#!/usr/bin/env bash
# Run one metatrain training to completion. If it is interrupted (crash, killed process,
# node reboot followed by launch_all.sh) it is started AGAIN FROM SCRATCH: metatrain's
# FlashMD trainer, when restarted from a checkpoint, trains num_epochs MORE epochs on a
# learning-rate curve that no longer matches, and a restarted fine-tune also loses its
# optimiser state, so a resumed run would not be comparable with an uninterrupted one.
#   [REQUIRE_FREE_CARD=1] bash scripts/train_supervisor.sh <name> <config.yaml> <gpu index>
# With REQUIRE_FREE_CARD=1 (set by scripts/launch_r12.sh, which gives every model a card of its own) the card has to
# be free before EVERY start, also the start five minutes after a failure: other people use the nodes, and a card
# that was free at the launch can have been taken since. If it is not free the supervisor says so in supervisor.log
# and ends; the model is started again with its launcher when a card is free. Without the variable nothing is
# checked here (older launchers put several small runs on one card on purpose).
# Each run lives in results/runs/<name>/ so its checkpoints (outputs/<date>/<time>/*.ckpt)
# cannot be confused with another run's. Finished when results/runs/<name>/model.pt exists.
set -uo pipefail
NAME=${1:?name}; CFG=${2:?config}; GPU=${3:?gpu index}
REPO=/storage3/lauren/code/jepa
RUN=$REPO/results/runs/$NAME
MAX_FAILS=${MAX_FAILS:-5}
mkdir -p "$RUN" && cd "$RUN" || { echo "cannot use $RUN; nothing is started"; exit 1; }
ln -sfn "$REPO/data" data            # configs read data/... relative to the working directory
cp "$REPO/$CFG" options.yaml
source "$REPO/env_train.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID      # the trainer numbers the cards as nvidia-smi does
export CUDA_VISIBLE_DEVICES=$GPU
[ "${REQUIRE_FREE_CARD:-0}" = "1" ] && source "$REPO/scripts/cards.sh"
echo "$GPU" > gpu
hostname -s > host   # which node runs this, so the launcher on the other node leaves it alone
fails=0
while [ ! -f model.pt ]; do
  if [ "${REQUIRE_FREE_CARD:-0}" = "1" ] && ! why="$(cards_free "$GPU" 2>&1)"; then
    echo "$(date '+%F %T') $NAME is NOT started on GPU $GPU: $why. It is not started on top of someone else's work; start it again with its launcher when a card is free" | tee -a supervisor.log
    exit 1
  fi
  if [ -d outputs ]; then
    echo "$(date '+%F %T') $NAME was interrupted; starting again from scratch (previous outputs moved aside)" | tee -a supervisor.log
    # the interrupted attempt's Weights and Biases run is removed (experiment project only), then its files moved aside
    [ -d wandb ] && { timeout 300 python "$REPO/scripts/wandb_delete_runs.py" wandb >> supervisor.log 2>&1; mv wandb "wandb_interrupted_$(date '+%Y%m%d_%H%M%S')"; }
    mv outputs "outputs_interrupted_$(date '+%Y%m%d_%H%M%S')"
    mv train.log "train_interrupted_$(date '+%Y%m%d_%H%M%S').log" 2>/dev/null
    for c in model.ckpt model_last.ckpt; do [ -f "$c" ] && mv "$c" "${c%.ckpt}_interrupted_$(date '+%Y%m%d_%H%M%S').ckpt"; done
  fi
  echo "$(date '+%F %T') starting $NAME on GPU $GPU" | tee -a supervisor.log
  mtt train options.yaml -o model.pt >> train.log 2>&1
  status=$?
  if [ ! -f model.pt ]; then
    fails=$((fails + 1))
    echo "$(date '+%F %T') $NAME stopped with status $status (failure $fails of $MAX_FAILS); last log lines:" | tee -a supervisor.log
    tail -5 train.log | tee -a supervisor.log
    if [ "$fails" -ge "$MAX_FAILS" ]; then
      echo "giving up on $NAME" | tee -a supervisor.log
      [ -d wandb ] && timeout 300 python "$REPO/scripts/wandb_delete_runs.py" wandb >> supervisor.log 2>&1
      exit 1
    fi
    sleep 300
  fi
done
echo "$(date '+%F %T') $NAME finished: $RUN/model.pt" | tee -a supervisor.log
