# R12: our own models at other step lengths

Status: agreed on 3 Dec 2026; nothing has run. The data scripts, the seven training configs and the script that starts the trainings are written and have had three rounds of independent review (7 Dec and twice on 11 Dec; nothing blocking in any round). The third round found every stage fit to run as it is, so the code is left exactly as it was reviewed (commit 3241c67; later commits change only the cards). Before the seven trainings are started Lauren is asked again, because on 8 Dec she said that model experiments wait for the next round. Lauren, 3 Dec 2026: "happy with those 7 models and cost - train model and generate the organic data, do the different timesteps and also do it for the sympeltic and original flashmd" and "time is not a problem". So: the seven models of Part B as listed (organic 64 fs included), the organic data up to 64 fs, and Part A. An organic 1 fs model was offered and not asked for; it is not in. New code is reviewed by an independent agent before it runs. The published models (the original family and the newer and symplectic ones) and a symplectic model of our own are separate cards (R11, R13). Update 15 Dec: the organic part is now planned as one set of ten step lengths with the vibration chat (section "One set of organic models" below), and the data script keeps the state every 1 fs (under review).

**Why this exists:** our organic model steps 8 fs and our main water model 16 fs. Every failure mode found so far (R07 to R10) was measured at one step length. This card trains the same kind of model at other step lengths with one recipe, so that each failure mode can be read against the length of the step. R11 does the same for the published models, which need no training.

**Question:** how do the loss of energy, the gain of total momentum, the change of spin, the distance from the true path and the breaking of bonds change with the step length of a model we trained ourselves?

## What we already have

| System | Step | Trained | Optimiser steps | Time on one card |
|---|---|---|---|---|
| Water | 1 fs | 10 to 11 Nov | 168,000 | 21 hours |
| Water | 4 fs | 10 to 11 Nov | 168,000 | 21 hours |
| Water | 16 fs | 10 to 11 Nov (the main model of R01 to R09) | 168,000 | 21 hours |
| Organic | 8 fs | 9 to 10 Nov (the model of R04, R08, R09) | 525,000 | 13.5 hours |

The water models at 1 and 4 fs were trained with the same recipe as the main 16 fs model and have not been used in this series.

## Part A: the water models we already have (no training)

The 1 fs, 4 fs and 16 fs water models through the 20 ps rollout of R07, with no corrections. Cost: one graphics card, under an hour. The rollout script has to be checked for step lengths other than 16 fs first.

## Part B: seven new models

| Arm | Frames seen | Labels seen | Total optimiser steps | Compared with | Tested on |
|---|---|---|---|---|---|
| Water 8 fs | 8,960 | 8,960 | 168,000 | water 1, 4, 16, 32, 64 fs | water test runs: 512 fs against exact dynamics, 20 ps rollout |
| Water 32 fs | 8,960 | 8,960 | 168,000 | as above | as above |
| Water 64 fs | 8,960 | 8,960 | 168,000 | as above | as above |
| Organic 4 fs | 84,000 | 84,000 | 525,000 | organic 8, 16, 32, 64 fs and the published model of the same step (R11) | the 126 starts of R04 (21 trained molecules, 21 unseen): 192 fs against exact dynamics, 5 ps rollout |
| Organic 16 fs | 84,000 | 84,000 | 525,000 | as above | as above |
| Organic 32 fs | 84,000 | 84,000 | 525,000 | as above | as above |
| Organic 64 fs | 84,000 | 84,000 | 525,000 | as above | as above |

What does each arm get that the others do not? Only the step length. Half of the frames of every arm are the same starting states, each with the exact state one step later as target. The other half are their time-reversed copies (the later state with reversed momenta as input, the starting state with reversed momenta as target), as in the authors' data; these start one step later, so their inputs differ between the arms by construction. This holds for water and for the organic molecules.

**One thing that is not matched, open for Lauren.** All seven new models and the 4, 8 and 16 fs models we have predict the momentum itself. The 1 fs water model we have predicts the change of each momentum (the FlashMD paper does this for short steps). Lauren, 8 Dec: models that do not predict the same thing should not be compared. So the 1 fs water model is kept out of the comparison across step lengths, unless a 1 fs water model that predicts the momentum itself is trained as well (21 hours on one card of torrnode15, pairs exist already).

**Data for the new models.**
- Water: the 280 simulation runs are stored every 0.25 fs, so pairs for 8, 32 and 64 fs are cut from them by the script that made the 1, 4 and 16 fs pairs. No new simulation. Minutes, no graphics card.
- Organic: the authors' file holds 8 fs pairs only. For each of the 52,500 starting states (training, validation and test) the exact state after 4, 16, 32 and 64 fs has to be computed with PET-MAD, in steps of 0.25 fs, as R04 did for its exact trajectories. One run of 64 fs per state gives all four. That is 13.4 million force evaluations. I do not have a measured rate to hand: R04's card estimated 1 million in 30 to 60 minutes on the 8 cards of torrnode15, which would make this 7 to 13 hours; the real rate may be two to three times faster. The rate is measured on a small batch before the full run. Stopping at 32 fs halves the cost. The script is data/make_organic_strides.py, run through scripts/run_r12_data.sh.

**Cost.**

| Item | Where | Cost |
|---|---|---|
| Organic data up to 64 fs | torrnode15, the 5 cards the water models do not use | about 10 hours at the rate read from R10's log (6 hours on all 8 cards); measured on a small batch first |
| 3 water models | torrnode15, one 46 GB card each (a water model at batch 16 needs about 28 GB, more than a 24 GB card of torrnode7 has; the 1, 4 and 16 fs water models were trained on torrnode15) | 21 hours each |
| 4 organic models | torrnode7, one card each | 13.5 hours each |
| Total | | about 117 card-hours of training, plus 24 to 104 card-hours of data; one to two days if the seven train side by side |

**Seeds.** One training seed per arm. The spread between seeds is known for the water 16 fs model trained for 100 epochs (R03). A difference between two step lengths is read as real only where it is several times that spread; for the organic models the spread between seeds is not known.

**A limit to keep in mind.** Every arm gets the same number of optimiser steps. If a longer step needs more training to reach its best, this comparison is unfair to the long steps. The learning curves are checked at the end for whether each arm had stopped improving.

## Predictions (Claude's, written before anything runs)

1. The mistake after one step grows with the step length, for water and for organic molecules, at every pair of neighbouring step lengths: 85%.
2. Water, 20 ps rollout: the energy lost per picosecond is larger at 64 fs than at 16 fs, and larger at 16 fs than at 1 fs: 55%.
3. Organic, 5 ps rollout: more rollouts run away (more than 500 K per atom above the start) at 64 fs than at 8 fs: 55%.
4. Organic: the 64 fs model breaks a bond in more of the 126 rollouts than the 8 fs model's 8: 65%.

## Order of the work (7 Dec, commands added 11 Dec)

Every command names its graphics cards, and a card with 500 MiB or more in use stops the command before anything is started: other people use the nodes. The cards below are the plan; they are checked on the day. All commands are run from /storage3/lauren/code/jepa after `git pull`.

1. Water pairs for 8, 32 and 64 fs (minutes, no graphics card, either node), with their two checks:
   `tmux new-session -d -s r12w "bash scripts/run_r12_data.sh water >> results/r12_data_water.log 2>&1"`
2. The three water models on cards 5, 6 and 7 of torrnode15:
   `bash scripts/launch_r12.sh water 5 6 7 2>&1 | tee -a results/launch_r12.log; echo "exit code ${PIPESTATUS[0]}"`
3. At the same time, on cards 0 to 4 of torrnode15, a sample of the organic data: 240 pairs spread over all 210 molecules, and the 60 hottest starts of the whole data (where a trajectory is most likely to go wrong). It gives the rate and the three looks below.
   `tmux new-session -d -s r12t "WORKER_GPUS=0,1,2,3,4 bash scripts/run_r12_data.sh timing >> results/r12_data_timing.log 2>&1"`
4. If the sample is as expected (exit code 0; exit code 3 means a look failed or a pair was flagged, and that is understood first), the full organic data on the same cards. If the sample's typical difference at 8 fs is near 1e-7 Å or below, `--limit_typical_A 1e-6` is added after `organic`: a limit that close would also catch a wrong table of masses (about 8e-6 Å in the first review's test).
   `tmux new-session -d -s r12d "WORKER_GPUS=0,1,2,3,4 bash scripts/run_r12_data.sh organic >> results/r12_data_organic.log 2>&1"`
5. When the organic data is written (the script writes it only if its checks pass): the four organic models on cards 2 to 5 of torrnode7 (cards 0 and 1 of that node are used by someone else):
   `bash scripts/launch_r12.sh organic 2 3 4 5 2>&1 | tee -a results/launch_r12.log; echo "exit code ${PIPESTATUS[0]}"`
6. While the models train: the code for rollouts at other step lengths (Part A and the tests of the new models), written and reviewed.

**Rules for the person who runs it (from the third review, 11 Dec).**
- Before `git pull` on the cluster: no session whose name starts with `train_` may be running there (`tmux ls`), because the pull changes the script that supervises trainings.
- The commands are run in bash (`${PIPESTATUS[0]}` does not exist in sh). Options are written out in full; shortened options are not used.
- One minute after a start of trainings: `tmux ls` and each model's `results/runs/<name>/supervisor.log`. "started" in the starting script's output means that the session was started; if someone took the card in the seconds between the two looks at it, the log says so and that model is not training.
- Ten minutes into the organic stage, and once more before it is left alone for hours: read the lines of the finished blocks in the log. Flagged pairs are expected only as whole hot reference runs, that is 25 pair numbers in a row. Flagged pairs scattered over a block mean that a worker or a card is at fault: the stage is stopped, and its blocks are not used.
- Pairs are left out (`write --leave_out_at_most N`) only if every flagged pair belongs to such a run of 25, and only after Lauren has decided. Otherwise nothing is written and the blocks are computed again. The reason: the check at 8 fs cannot see what a trajectory does after 8 fs. In the third review's test a worker with a slightly wrong time step was flagged in 67 of 220 pairs, and 74 further pairs that were not flagged had wrong states at 64 fs.
- Right after the organic stage the sample of step 3 is run once more (a few minutes): if it is no longer as expected, the workers changed during the run and the blocks are not used.
- If limit options were given to the organic stage, the same options are given to the write stage, so that the manifests record them.

## A rate measured since the card was written

R10's log (read on 3 Dec): 3,150 single evaluations of PET-MAD took 5 seconds on the 8 cards of torrnode15 once the worker processes were running, about 630 a second. If a step of exact dynamics costs the same as one evaluation, the 13.4 million steps for the organic data take about 6 hours. This is still measured on a small batch before the full run.

## What the organic data has to pass (limits written on 11 Dec, before anything runs)

Before anything is computed, the three input files are read once: their hashes have to be those of data/organic8/manifest.json, and all 52,500 pairs have to be pairs (every second frame the time-reversed copy of the frame before it, to 1e-7 Å; the rounding of the file allows about 2e-8).

Three looks at every one of the 52,500 exact trajectories:

1. **Is our exact dynamics the authors'?** The exact state after 8 fs is saved on the way and compared with the 8 fs target in the authors' file (for each pair: the root mean square, over its atoms, of the distance between the two positions). Limits: the typical pair of a block of 500, and of a split, at most 1e-5 Å in the positions and 1e-4 of their size in the momenta; any single pair at most 1e-4 Å. For scale: measured before (per coordinate, about 1.7 times smaller than per atom), the typical difference was 5e-8 Å on 50 frames and the largest over R04's 126 starts 2.8e-6 Å; the wrong version of the potential gave 2.5e-3 Å. A block whose typical pair fails stops the computing at once (exit code 3), because then the dynamics is not the authors' and every further hour is wasted. The limits are applied again when the data sets are written, block by block and split by split.
2. **Did an atom travel an absurd distance?** How far the atom that moved furthest is from its start at 4, 8, 16, 32 and 64 fs, against half the height of the box.
3. **Is the total energy kept?** Kinetic plus potential energy at each time against the start. This is recorded and printed, not judged, because its usual size over 64 fs of these molecules has not been measured; the sample of step 3 gives it.

A pair is flagged if its trajectory gave a value that is not a number, if its 8 fs state is above the single-pair limit, or if an atom moved more than half the box height. The computing goes on past flagged pairs, however many, as long as the typical pair of the block agrees (it also stops if more than half of a block's trajectories are not a number). The reason: the data hold a few very hot reference runs of 25 pairs in a row (E10 found three runs that do not keep their energy, the hottest at 1,890 K), nobody knows yet whether exact dynamics reproduces their 8 fs targets, and they must not stop a night's run. The data sets are not written while any pair is flagged: the script lists the pairs and stops (exit code 3), and what to do with them is decided with Lauren. The script can leave pairs out of all four data sets and list them in the manifests (`bash scripts/run_r12_data.sh write --leave_out_at_most N`, no graphics card); the starting script refuses the smaller sets as it stands, and accepting them is a change of that script.

## One set of organic models with the vibration chat (plan of 15 Dec 2026; Lauren said yes to planning it on 14 Dec; nothing starts without a further yes)

Two chats had each planned organic models at other step lengths: this card (4, 16, 32, 64 fs) and the vibration chat
(1, 8, 9, 11, 12 and 15 fs; it made its data on 11 Dec with an adapted copy of the data script, in `data/r15/`; none of
its trainings has started). They become one set, so that the ten models differ in the step length and in nothing else.

1. **Data: one run.** `data/make_organic_strides.py` now keeps the exact state of every trajectory at every fs from 1
   to 64 (changed 15 Dec; reviewed the same day: fit to run as it is, see Reviews). One run computes all 52,500
   trajectories, about a quarter longer than one uninterrupted run (the earlier estimate was 12 hours on five cards,
   so about 15). The ten data sets are then written from the same trajectories. Node: torrnode7 (PET-MAD ran there on
   14 Dec). Commands, in this order and no other (rules below):

   ```
   ANY_NODE=1 WORKER_GPUS=<five free cards> bash scripts/run_r12_data.sh timing >> results/r12_data.log 2>&1
   ANY_NODE=1 WORKER_GPUS=<five free cards> bash scripts/run_r12_data.sh organic --compute_only >> results/r12_data.log 2>&1
   bash scripts/run_r12_data.sh write --strides 1,4,8,9,11,12,15,16,32,64 --out_root data/organic_steps >> results/r12_data.log 2>&1
   ```

   Rules that the review of 15 Dec added to those under "Order of the work":
   - Never a plain `organic` or `write` (without `--compute_only`, or without `--strides` and `--out_root`): it would
     put the four default sets into `data/`, and the starting script then refuses every later organic or write stage
     until those four folders are moved.
   - `ANY_NODE=1` is needed on torrnode7: the starting script otherwise insists on torrnode15.
   - The timing sample is run again first with this version: earlier rates do not include the extra quarter. Its
     typical 8 fs difference should be near 1e-7 A; a value ten times larger would still pass the limit and would
     point at the hand-over between pieces.
   - One writing for all ten sets, with one set of limit options, so that the same pairs are in every set.
   - The wrapper `data/make_r15_pairs.py` of the vibration branch must not be run against this version of the script.
   - Disk: the blocks need about 4 GB and the ten data sets about 0.5 GB each, about 10 GB in all.
2. **A check that costs nothing:** the new 1, 8, 9, 11, 12 and 15 fs targets must equal those the vibration chat wrote
   on 11 Dec (`data/r15/organic<S>`) to the rounding of the files. They come from two separate runs of the dynamics.
3. **Models: eleven trainings from one recipe.** The config of our 8 fs model with only the step length, the data
   folder and the run name changed: 1, 4, 8, 9, 11, 12, 15, 16, 32 and 64 fs, plus a second 1 fs model that predicts
   the change of each momentum where the first predicts the momentum itself (Lauren, 8 Dec: models that do not
   predict the same thing are not compared; this pair measures what that choice does). The 8 fs model is trained again
   on the new pairs, as agreed in the vibration chat, so that all ten see data made the same way. The time-reversed
   copy of every pair stays in the training data (Lauren, 11 Dec). About 13.5 hours each on one card.
4. **Still to write and review before any training:** the config generator and the starting script for these eleven
   (the reviewed ones of this card cover 4, 16, 32 and 64 fs from `data/organic<S>`; the organic part is replaced, the
   three water models stay parked).
5. **Then, on the trained models:** the one-step measurements of `experiments/lean_and_runaways` (how much of the
   true speed the answer holds, the energy of the mistake, what one step does to the energy) and the 192 fs rollouts
   of R04, for each step length.

What the measurements of 14 Dec add to the reasons for this set: in the published models the 1 fs and 4 fs steps gain
energy in a single step and the 8 to 32 fs steps lose it. Whether that comes from the step length or from how those
models were trained can only be told with models that differ in the step length alone.

### Started on 19 Dec 2026

Lauren, 19 Dec 2026, in the vibration chat, asked whether to start the single data run and then the trainings: "do data first and then models". The vibration chat runs it; nothing of it is started from the step-length chat.

- **Its own pairs first (read only).** The six sets the vibration chat wrote on 11 Dec (`data/r15/`) were checked on 19 Dec: 8 fs states typical 9.5e-8 Å from the authors' targets, largest 5.2e-4 Å (one training pair), none above 0.01 Å; forward and reversed inputs alike in all six sets (`experiments/R15/card.md` on the branch `r14-vibrations`). That largest pair is above the single-pair limit of this card (1e-4 Å), so at least one pair is expected to be flagged in the run below, and the writing then waits for Lauren's decision as this card says.
- **Open question for Lauren before the writing (found by the review of 19 Dec).** The rule above says pairs are left out only if every flagged pair belongs to a run of 25 in a row, and that otherwise the blocks are computed again. A single flagged pair is not such a run, and computing it again gives the same pair, because on 11 Dec a separate run of the same dynamics already put that pair 5.2e-4 Å from the authors' target. So the rule does not say what to do with it. Two ways, both handled by the code: leave such pairs out of all ten sets (`write --leave_out_at_most <number>`, recorded in every manifest, and `LEFT_OUT_PAIRS=<number>` in front of the starting command), or write with a looser single-pair limit and keep them. Flagged pairs scattered over many blocks would still mean a faulty worker or card, and nothing would be written. For the eleven models of this section the sentence further up that accepting smaller sets "is a change of that script" does not hold: `scripts/launch_steps.sh` takes the number of left-out pairs as said here.
- **Sample (13:24 to 13:34, torrnode7, cards 3 to 7, code cc11844):** exit code 0. 300 pairs (240 spread over the files, the 60 hottest starts, up to 4,825 K): 8 fs states typical 8.9e-8 Å from the authors' targets, largest 6.9e-6 Å, no pair flagged; furthest atom at 64 fs 3.1 Å (0.27 of half the box height at most); total energy at 64 fs against the start typical 0.03, largest 1.2 meV per atom; 303 steps a second, so about 12.3 hours for all 52,500 trajectories.
- **Full run started 13:34** with exactly the second command above (`organic --compute_only`, default limits, tmux session `r12d`, log `results/r12_data.log`). The option `--limit_typical_A 1e-6` of step 4 of "Order of the work" was not added, because the plan of 15 Dec lists its commands as the only ones; the limits are applied again when the sets are written.

- **First block (13:35 to 13:42):** pairs 0 to 499 of the training file, 401 s (so about 11.7 hours for the 105 full blocks of 500 pairs: 84 of the training file, 10.5 each of the validation and test files, in 106 block files): 8 fs states typical 1.1e-7 Å, largest 2.1e-7 Å from the authors' targets; no pair flagged; total energy at 64 fs typical 0.012, largest 0.19 meV per atom.

- **The run ended on 20 Dec at 00:44 with exit code 0** (11 hours 10 minutes; 106 block files; read on 22 Dec, when the laptop that reaches the cluster was connected again). No value that is not a number. **Two pairs are flagged, both in the training file and each alone in its block:** pair 16694 (C2N8O2), 5.16e-4 Å from the authors' 8 fs target, and pair 28347 (C8H3N5O10), 1.48e-4 Å (limit 1e-4 Å). The run of 11 Dec, a separate run of the same dynamics, gave the same largest values for these two blocks to three figures (5.16e-4 and 1.48e-4 Å, `results/r15_data.log`), so the two pairs are a property of these two trajectories against the authors' data and not of a worker or a card: a faulty worker flags many pairs of a block (67 of 220 in the third review's test), and here every other block's typical pair is at about 1e-7 Å. Recorded and not judged, as this card says: the largest change of the total energy over 64 fs is 46 meV per atom, in the block of training pairs 10000 to 10499, which has no flagged pair (its largest 8 fs difference is 1.1e-5 Å); the next largest are 8.1 (the block of pair 16694), 5.3 and 2.5 meV per atom.
- **Sample once more after the run (22 Dec, 14:09 to 14:20, same five cards):** exit code 0, and the same numbers as before the run: 8 fs states typical 8.91e-8 Å, largest 6.86e-6 Å, total energy at 64 fs typical 0.029, largest 1.198 meV per atom, 305 steps a second. The workers did not change during the run; the blocks are used.
- **Lauren's decision on the two flagged pairs, 22 Dec, in the vibration chat:** "leave them out itssuch a small amount ofdata". So training pairs 16694 and 28347 are left out of all ten sets (2 of 52,500 pairs): the writing is started with `--leave_out_at_most 2`, and the trainings with `LEFT_OUT_PAIRS=2`.
- **Writing started 22 Dec 14:41** on torrnode7, before any `git pull` there, so that the manifests name the code that computed the blocks (cc11844):
  `bash scripts/run_r12_data.sh write --strides 1,4,8,9,11,12,15,16,32,64 --out_root data/organic_steps --leave_out_at_most 2 >> results/r12_data.log 2>&1`

- **Written 22 Dec, 14:41 to 14:51, exit code 0:** ten sets in `data/organic_steps/` (1, 4, 8, 9, 11, 12, 15, 16, 32 and 64 fs), each with 83,996 training frames (41,998 pairs: the two left out), 10,500 validation and 10,500 test frames; manifests name code cc11844 and the two pairs left out. Largest change of the total energy against the start, training file: 3.8 meV per atom at 1 fs, 1.4 to 2.3 at 4 to 16 fs, 8.1 at 32 fs (pair 16693) and 46 at 64 fs (pair 10437); typical 0.01 to 0.02 at every step.
- **The check that costs nothing (item 2), 22 Dec, exit code 0** (`results/compare_steps_with_r15.log`; the cluster's clone was first brought to ca70908, with no data stage and no training running). Prediction held. The authors' states are the same in both sets at all six steps. The computed states of the two runs: validation and test files identical to the last digit at every step; training file identical in the typical frame, largest difference 3.4e-9 Å at 1 fs, 4.1e-8 at 8 fs, 4.4e-8 at 9 fs, 5.6e-8 at 11 fs, 8.1e-8 at 12 fs and 1.4e-7 Å at 15 fs; no frame over 1e-5 Å. Momenta: largest 9e-7 of their size. So the run that keeps the state every fs gives the trajectories of the run of 11 Dec.
- **The change set, 22 Dec, exit code 0** (`results/make_change_set.log`): `data/organic_steps/organic1_change`, 83,996 / 10,500 / 10,500 frames; read again, the new column differs from the source's by at most 2e-8 and everything else is equal.
- **The eleven trainings were started on 22 Dec** with `LEFT_OUT_PAIRS=2 bash scripts/launch_steps.sh ...` (`results/launch_steps.log`, exit code 0 on both nodes; all sixteen cards of the two nodes were free): on torrnode7 at 15:06 the models 12, 11, 9, 15, 8, 1, 1c (change) and 4 fs on cards 0 to 7; on torrnode15 at 15:08 the models 16, 32 and 64 fs on cards 0 to 2. Looked at after one minute and again after eight: eleven sessions, each supervisor log says "starting", every card in use by its model (4 to 6 GB), no error in any `train.log`.
- **The two 1 fs models, what metatrain prints about their data** (the review's remark on the scales): the spread of the stored momentum target is 0.261 (eV u)^(1/2) in the 1 fs set and 0.721 in the change set, because the change set stores the input momentum plus the mass-scaled change. Whether the loss of the change model is scaled by this number or by the spread of the change itself is not printed at the start; to be read from the first epochs' losses of the two models before they are compared.
- **How the eleven trainings ended (read 23 Dec, 21:25):** all eleven ran their 100 epochs with no error in any `train.log`; each `supervisor.log` ends with "finished", each run folder holds `model.pt`. The eight on torrnode7 ended between 07:29 and 07:33 on 23 Dec (16.4 hours), the three on torrnode15 between 02:57 and 03:17 (about 12 hours). Error on the validation set after the last epoch, as metatrain prints it (momentum in (eV u)^(1/2) per atom, position in Å per atom; the momentum is the mass-scaled one of the stored target):

  | step | momentum | position |
  |---|---|---|
  | 1 fs | 0.00324 | 0.00016 |
  | 4 fs | 0.00989 | 0.00215 |
  | 8 fs | 0.01508 | 0.00684 |
  | 9 fs | 0.01633 | 0.00862 |
  | 11 fs | 0.01851 | 0.01187 |
  | 12 fs | 0.01924 | 0.01303 |
  | 15 fs | 0.02380 | 0.01704 |
  | 16 fs | 0.02538 | 0.01834 |
  | 32 fs | 0.05358 | 0.04628 |
  | 64 fs | 0.12428 | 0.13930 |
  | 1 fs, predicts the change | 0.00351 | 0.00018 |

  The error grows evenly with the step; nothing stands out at 11 or 12 fs in these numbers (they are single steps on the validation pairs, all atoms together).
- **The two 1 fs models' losses (the open point above).** At the last epoch the two have nearly the same errors (table), but the validation loss is 0.147 for the momentum model and 3.59 for the change model (training loss 0.213 and 2.67). The same error counts 12 to 24 times more in the change model's loss. This is what one expects if metatrain scales the momentum part of the loss by the spread of what the network itself puts out: for the change model that is the change over 1 fs, which is much smaller than the momentum. Not checked in metatrain's code. Consequence: inside the loss the change model weighs momentum error against position error more heavily than the momentum model does. The two are the same recipe as far as the config goes, and this difference in weighting comes with the choice "predict the change"; it is stated wherever the two are compared.

### The eleven trainings: configs, the change set, the starting script and the comparison with the pairs of 11 Dec (written and reviewed 19 Dec; see Reviews)

- `scripts/make_steps_configs.py` writes the eleven configs from `configs/flashmd_organic8_scratch.yaml`: `flashmd_organic<step>_steps` for 1, 4, 8, 9, 11, 12, 15, 16, 32 and 64 fs (reading `data/organic_steps/organic<step>`), and `flashmd_organic1_steps_change`. All eleven also record to the Weights and Biases project `jepa-flashmd-experiments` where the base config names `jepa-flashmd` (as the other models of this card do; `scripts/wandb_delete_runs.py` only cleans up that project). With `--check` it compares the files in `configs/` with what it builds and shows that the ten differ from each other only in the step, the run name and the three data paths, and that the change model differs from the 1 fs model only in `predict_momenta_as_difference`, the run name and the data paths. The names are new on purpose: `flashmd_organic8_scratch` is the model trained in November on the authors' pairs, and the configs `flashmd_organic{4,16,32,64}_scratch` of this card read `data/organic<step>`, which this plan does not write.
- `data/make_change_set.py` makes the data set of the change model from the written 1 fs set: only the momentum target changes, from p1 / sqrt(m) to p0 + (p1 − p0) / sqrt(m), which is what metatrain expects with `predict_momenta_as_difference: true` (as `data/water/parse_runs.py` does for the 1 fs water set). After writing it reads both sets again and compares them.
  `source env_train.sh && python data/make_change_set.py data/organic_steps/organic1 data/organic_steps/organic1_change` (the training environment has ase and yaml)
- `scripts/check_steps_data.py` checks that all eleven sets are complete and alike (same frames, same pairs left out, same 8 fs check, same input files, masses of the configs, files as their manifests describe them, the change set made from the 1 fs set that is there). `scripts/launch_steps.sh` runs it before it starts anything, for all eleven sets whichever models it is asked to start.
- `scripts/launch_steps.sh` is `scripts/launch_r12.sh` with the list of models and the data checks changed; the part that checks the cards and starts the sessions is the reviewed one. Models are given as `<model>:<card>`, `1c` being the change model:
  `bash scripts/launch_steps.sh 12:3 11:4 9:5 15:6 8:7 2>&1 | tee -a results/launch_steps.log; echo "exit code ${PIPESTATUS[0]}"`
  `bash scripts/launch_steps.sh 4:0 16:1 32:2 64:3 1:4 1c:5 2>&1 | tee -a results/launch_steps.log; echo "exit code ${PIPESTATUS[0]}"` (on torrnode15; `1c` is the change model)
  The card numbers are examples. The cards are read on the day (`nvidia-smi`) and only free ones are named: if one named card is in use, the whole command is refused and nothing starts. An organic model needs a card with 24 GB; the eleven go on whichever cards are free then, on the two nodes.
  If pairs were left out of the sets after Lauren's decision, it refuses unless told their number (`LEFT_OUT_PAIRS=<number>` in front of the command).
- `checks/compare_steps_with_r15.py` is the check "that costs nothing" of item 2: it goes through the new 1, 8, 9, 11, 12 and 15 fs sets and the sets of 11 Dec frame by frame. It reads the data files and their manifests and writes nothing (the command below keeps its output in a log file). Each pair's computed state is measured between the two runs as the data script measures it against the authors' 8 fs target (root mean square over the atoms), with the data script's limits: the typical frame (the median) at most 1e-5 Å and 1e-4 of the momenta's size, a single frame at most 1e-4 Å.
  **Written before the result.** The authors' states (inputs of the forward frames, targets of the reversed copies) are the same in both sets. The computed states differ between the two runs by about 1e-7 Å in the typical frame (the size of the difference to the authors' own run) or less, at every one of the six steps. "Equal to the rounding of the files" as item 2 says would show as differences of about 2e-8 Å or less; it is not expected for every frame, because the forces are computed on graphics cards in single precision and the two runs handed the state over between pieces at different times. A few frames between 1e-5 and 1e-4 Å in hot pairs are expected and are no fault: the sample's largest pair was already 6.9e-6 Å from the authors. A frame over 1e-4 Å makes the comparison end with exit code 1; its pair number is printed and looked up: it counts as explained only if that pair's own 8 fs state in the run of 19 Dec is more than 1e-5 Å from the authors' target, a hundred times the typical pair (a hot pair that every run computes a little differently), and as a fault otherwise. That number is not in the log, which names only flagged pairs; it is in the block files: pair k of a split is entry k mod 500 of the array `check_dq_A` in block k div 500 of that split (`data/organic_strides_work/<split>_<block, five digits>.npz`). The largest momentum difference of each line has no limit of its own, as in the data script, and is read by eye.
  `source env_train.sh && python checks/compare_steps_with_r15.py 2>&1 | tee -a results/compare_steps_with_r15.log; echo "exit code ${PIPESTATUS[0]}"`
- To look at once the two 1 fs models have started (from the review, not checked in metatrain's code): metatrain's documentation says each target is rescaled to unit spread. If that spread is taken of what the network learns, the momentum model and the change model weigh momentum error against position error differently inside the loss. The first lines of each `train.log` show the scales; they are noted here when the two have started.
- Tests: `python checks/compare_steps_with_r15.py --selftest`, `python scripts/make_steps_configs.py --check`, `python data/make_change_set.py --selftest`, `python checks/test_steps_set.py` (the change set and the eleven-set check on sets written by the real data script from a made-up input).
- Order after the data run: the sample once more; the writing of the ten sets; the comparison of the new 1, 8, 9, 11, 12 and 15 fs sets with `data/r15`; the change set; then the trainings, on whichever cards are free on the day.

## Reviews

- **Third review 19 Dec (the fixes of the second), by a third independent agent: nothing blocking, no fault in the code.** It found the comparison's measure to be the data script's expression for expression, a value that is not a number refused in each of 32 places it tried, missing files and manifest entries reported with a line, pair numbers right also with pairs left out, no file opened for writing, and the tests left nothing changed between their cases. Its one point to settle was wording: the rule for a frame over 1e-4 Å named the log, which does not hold the number (now the block files, with the size that counts). Kept on purpose and to be known when the result is read: the reversed copies' targets are compared on the furthest atom with a bound of 1e-7 Å; a single frame's momenta have no limit; the list of pairs left out is read from the new manifest only (the sets of 11 Dec hold every pair); three malformed manifests still end in a traceback, with exit code 1.

- **Second review 19 Dec (the fixes of the first, and `checks/compare_steps_with_r15.py`, which the first had not seen), by another independent agent: nothing blocking.** It found the fixes to do what they claim and to break nothing, and the comparison's arithmetic and pairing right: on sets written twice by the real data script it reported the size of the difference that was put in, kept calling the authors' states the same, refused at 1e-4, refused every misaligned pair it built, and changed no file. Its points, fixed the same day: the comparison passed a value that is not a number (now refused); its "typical" was a root mean square over the frames and its per-frame number the furthest atom (now the median, and the root mean square over the atoms, as in the data script); it applied the data script's limit for the typical pair to every single frame (now the data script's two limits each for what they are meant, and the card says before the result how frames over them are read); a missing file gave a traceback (now a line); the eleven-set check now names the entry in which a manifest differs and prints the code version; the test of the change set's unchanged file now reaches the condition it is named after; the examples name all eleven models. Left as it is: the eleven-set check would refuse sets that are fine if one of the ten look-ups of the code version failed during the writing (it would say so by name: `code_version`).

- **The eleven trainings (scripts/make_steps_configs.py and its configs, data/make_change_set.py, scripts/check_steps_data.py, scripts/launch_steps.sh, checks/test_steps_set.py): first review 19 Dec by an independent agent, nothing blocking.** It found the eleven configs to differ from the base only as said; the change target to follow the convention of `data/water/parse_runs.py` and of `eval/eval_onestep.py` for forward frames and reversed copies; every line outside the target columns reproduced as text; the rounding of the new column about one part in ten million of a hydrogen's change of momentum in 1 fs; the starting script to refuse every faulty argument, config, data set and card it tried, and to start the right sessions in a stand-in run. Its points, fixed the same day: the eleven-set check now also compares how and with which code each set was made, asks that all three files of the change set differ from the 1 fs set's, and checks all three data paths and the target setting of every config; `make_steps_configs.py --check` now describes the files on disk; the card says that the Weights and Biases project changes, that the card numbers in the commands are examples, and that a lone flagged pair is an open question for Lauren (above). Not checkable off the cluster: whether the November 8 fs model ran with exactly the current base config (`cmp results/runs/flashmd_organic8_scratch/options.yaml configs/flashmd_organic8_scratch.yaml`); it does not touch the eleven among themselves, since 8 fs is trained again.

- Data scripts (data/make_organic_strides.py, scripts/run_r12_data.sh): first review 7 Dec, nothing blocking. It found the targets, signs, units, scaling, frame order and layout right by test, and the 8 fs check too weak (only the typical pair was limited, at 1e-3 Å, and only at the end). Fixed on 11 Dec: the limits above, judged after every block; the pass over the input before anything is computed; the sample spread over all 21 test molecules instead of the first one; cards named and checked every time; the two further looks; the water pairs checked against the stored runs as the 1, 4 and 16 fs pairs were; a real pair of the authors' file in the built-in tests. Second review 11 Dec, nothing blocking: 91 hand-written pairs went through the unmodified program and the real worker pool with stand-in workers and matched the reviewer's own integrator to the rounding of the file in all 364 combinations of pair and step length; no way was found to write a wrong target or to lose finished work. Its points were fixed on 11 Dec: options that would replace the checked cards are refused; a stage that only writes needs no cards; the limits are applied to every block again at writing, so a block computed under looser limits cannot get in under stricter ones; a hot reference run can no longer stop the computing (before, more than 10 flagged pairs in a block of 500 did); the sample covers all 210 molecules and the hottest starts instead of the 21 test molecules; existing blocks are compared with the input before any worker is started; a result stopped by a check ends with exit code 3. Third review 11 Dec: nothing blocking; the timing, organic and write stages and the water stage fit to run as they are. In its own whole-program tests (a clean run, a kill while computing and while writing, a wrong dynamics, odd pairs of three kinds, loose limits then default limits, the sample with the hottest starts) the written data equalled its own truth to the rounding of the file, no worker was started on a card that had not been looked at, and no finished block was lost. Its one point to settle before running is a rule for the person, not a change of code: the rules above under "Order of the work". Small points left as they are, so that what runs is what was reviewed: a shortened option such as `--self` or `--help` after the stage runs only the built-in tests or the help text and the stage then reports exit code 0 (nothing is started or written); the message for a missing block at the write stage names an option that stage refuses; the header of the run script does not list exit code 2 (a mistyped option); the 60 hottest starts can come from as few as 3 reference runs; a block of 500 stops only from 250 pairs off.
- Configs and the starting script (scripts/make_r12_configs.py, scripts/launch_r12.sh): first review 7 Dec, nothing blocking; its points fixed on 7 Dec; on 11 Dec the starting script also asks that the water pairs passed their check. Second review 11 Dec, nothing blocking: the seven configs are byte for byte what the generator builds and differ from their base config in exactly six entries (the step, the three data paths, the run name, the logging project); in 77 cases the starting script started nothing when a requirement had failed for any model. Its points were fixed on 11 Dec: the documented command prints the starting script's own exit code; a training that failed is started again only if its card is still free (before, it was started again after five minutes whatever had happened to the card; the older launchers keep the old behaviour); the cards are numbered as nvidia-smi numbers them; a run folder that cannot be written is said so. Third review 11 Dec: nothing blocking; the starting script with the supervisor fit to run as it is. `REQUIRE_FREE_CARD=1` reaches the supervisor through tmux; a card taken during the five minutes after a failure is not used again; the six older callers of the supervisor behave as before. Small points left as they are: only the exact value 1 turns the card rule on; a passing failure of nvidia-smi at a restart ends the supervisor (it fails closed); after a supervisor's refusal the files `gpu` and `host` of that run stay and make the starting script on the other node stop with a message; the reboot hook of the older experiments (scripts/launch_all.sh) counts a card with one run of ours as free for small runs, which matters only if a node reboots while older unfinished runs exist (there are none).

- **Change of 15 Dec (the state kept every 1 fs; `--strides`), reviewed the same day by an independent agent: both
  files fit to run as they are, nothing blocking.** It ran the real program with real worker processes in stand-in
  mode through the starting script: the two planned commands on 1,160 pairs with a kill in the middle of the computing
  and one during the writing, old blocks, flagged pairs, the timing stage. Every written target (11,600 for the ten
  planned step lengths, forward and reversed frame) equalled its own uninterrupted run to the rounding of the file.
  A trajectory taken in 64 pieces through 15 worker processes was bit for bit the same as one uninterrupted call
  (74,240 states). With the real potential it expects differences of the size two separate runs already have (about
  3e-8 A at 8 fs, 4e-7 A at 64 fs in its simulation). 30 planted faults: 25 caught by the built-in tests, the other
  5 by its whole-program runs. Cost as stated: 321 force evaluations per pair (258 for one uninterrupted run), about
  4 GB of blocks. The code is left exactly as reviewed (b826a1e). Small points, not changed:
  - the starting script refuses a second writing once `data/organic4`, `16`, `32`, `64` exist (rule above);
  - a block of the earlier version is refused with a KeyError and not with the intended message, and the built-in
    test of that refusal uses a made-up old block; nothing is computed, written or mixed in either way;
  - nothing compares the states after 8 fs with an independent reference, as before the change; the energy and the
    half-box look exist at every fs, and step 2 of the plan compares up to 15 fs with the vibration chat's data;
  - written targets are tested by the built-in tests at 1, 4, 9, 16, 32 and 64 fs only.

## For Lauren to decide (answered on 3 Dec: the seven models as listed; Part A is included)

1. Are these seven models the right list? An organic 1 fs model would add 13.5 hours on one card and almost no data cost. Leaving out the organic 64 fs model halves the cost of the organic data; the authors' own advice for organic systems is 8 fs (careful) to 16 fs (bold), so 32 fs is already beyond what they recommend.
2. Part A can run before any training. Do you want it first?

## Result

Not yet run.
