# R15: does a model's error add up when its step is as long as one swing of a bond?

Status: approved by Lauren on 11 Dec 2026 ("do all these and also 1 fs because im curios make sure its fair between them"; on adding an 8 fs model and keeping the time-reversed copies: "yes to both go ahead"). The six models are part of the set of eleven of `experiments/R12/card.md`, trained on the data of one run of the dynamics (Lauren, 19 Dec: "do data first and then models"); the eleven trainings were started on 22 Dec. The measurement code (this card, "The measurement") was written on 22 Dec while they train; it has not run on a trained model, and it is run on the cluster only with Lauren's go-ahead.

**Why this exists.** A bond swings back and forth with a fixed cycle time. If a model's step is as long as one cycle, every step lands the bond on the same part of its swing. If the model's error depends on the part of the swing, the error would then point the same way step after step and add up. With any other step length the landing place moves round the swing and such errors partly cancel. R14 found that none of our existing models has a step that matches a cycle, so they could not show this.

**Question.** Does the error in a bond's length grow faster through a rollout when the model's step matches that bond's cycle time than when it does not?

## What R14 measured (true paths only, no model)

In the 126 organic test starts (exact dynamics with PET-MAD, the potential the training data was made with), bonds to hydrogen have a steady cycle and bonds between heavier atoms do not:

| Bond | Cycle time (fs) | How much one bond's cycles differ (fs) |
|---|---|---|
| C-H, carbon with 4 neighbours | 12.25 | 0.35 |
| C-H, carbon with 3 neighbours | 12.07 | 0.28 |
| N-H | 10.87 | 0.23 |
| O-H | 10.02 | 0.23 |
| C-C, C-O, C-N | 23 to 38 | 3 to 7 |

With a step of 12 fs the typical C-H bond lands within a quarter of a cycle of the same place for about 7 steps (the best-matched quarter of the bonds for 13 or more); with 11 fs the typical N-H bond for about 9 steps; with 8 fs, the step of our existing model, no bond for even one step. These cycle times are those of the PET-MAD data, which is what the models are trained and tested on; a real C-H stretch is about 1 fs shorter.

## What is trained

Six models, one graphics card each, about 13.5 hours each:

| Step | Role |
|---|---|
| 12 fs | in line with C-H |
| 11 fs | in line with N-H; a near neighbour for C-H |
| 9 fs, 15 fs | comparison: in line with nothing |
| 8 fs | comparison at the step of our existing model |
| 1 fs | asked for by Lauren out of curiosity |

**How it is kept fair.** The models differ in the step length and in nothing else.
- Same trajectories: for each of the 52,500 starting states of the 8 fs files (42,000 training, 5,250 validation, 5,250 test), one exact trajectory of 15 fs is computed (PET-MAD 1.0.0, steps of 0.25 fs) and the states at 1, 8, 9, 11, 12 and 15 fs are kept. Every model learns from the same molecules and the same number of frames (84,000 training, 10,500 validation, 10,500 test).
- What is and is not identical between the sets: half of the frames are forward frames, and these are the same starting states in all six sets. The other half are the time-reversed copies (as in the authors' file), which start from the state S fs later with its momenta reversed, so they are a different point of the same trajectory for every step length S. The starts come from constant-energy runs, so a state a few femtoseconds later is as typical as the start; this is an assumption (listed below) and is looked at on the written files after the data stage and before training (`bash run_r15.sh check`, which runs `checks/r15_sets_compare.py`: kinetic energy and C-H bond lengths of forward and reversed inputs, per set). For the 1 fs set each reversed input is only 1 fs from its forward input, so that set holds about half as many distinct arrangements of atoms as the others: one more reason to read the 1 fs model as a curiosity and not as a point on a trend. Removing the difference would need a second trajectory per start and would make the 8 fs set differ from the authors' layout; not done.
- Same split: the 168 training, 21 validation and 21 test molecules of our existing 8 fs model.
- Same recipe: the config of our 8 fs model (`configs/flashmd_organic8_scratch.yaml`) with only the step length, the data paths, the run name and the Weights and Biases project changed (the project is the same for all six); same network, 100 passes over the data, same learning rate, same seed. `scripts/make_r15_configs.py --check` verifies that the six configs differ in nothing else.
- Same target: every model predicts the momentum itself, also the 1 fs model (the paper predicts the change of momentum at 1 fs; doing that for one model only would make it incomparable).
- The 8 fs model is trained again on pairs made by the same code as the others, not taken from the existing model, which was trained on the authors' own pairs.

Cost: the pairs, 3.15 million steps of exact dynamics, about 2 to 3 hours on five cards; the training, six cards for about 13.5 hours.

## Predictions (written 11 Dec, before any result)

1. The 12 fs model's error in C-H bond lengths after 10 steps is larger for the C-H bonds whose own cycle time is within 0.2 fs of 12 fs than for those 0.5 fs or more away, by more than the difference between the same two groups of bonds in the 9 and 15 fs models. Confidence 25 in 100. (Reason for the low number: in water, R14 found no dependence of the one-step error on the place in the swing, which this failure needs.)
2. The same for N-H bonds and the 11 fs model. Confidence 20 in 100 (fewer bonds, so harder to see).
3. Error after one step grows smoothly with the step length from 1 to 15 fs, with no jump at 11 or 12 fs. Confidence 80 in 100.
4. Over a rollout of 200 fs, the 12 fs model is not worse in C-H bond length than the 15 fs model. Confidence 70 in 100.

## The measurement (written 22 Dec, before any model had finished training)

**What is run** (`eval/steps_run_organic.py`, one call per model, `scripts/run_steps_measure.sh`). Each model is stepped by itself, with nothing correcting it.
- Single steps: one step from the true state at 0, 5, ..., 195 fs after each of R04's 126 starts.
- Rollouts: from the true state at 0, 3, 6 and 9 fs after each start, the model fed its own output for 300 fs, every step saved. The four start times put the same bond on four different places of its swing; this is Lauren's proposal of 10 Dec (start rollouts at different places in the cycle and see whether the error builds up differently).
- The true states are the true paths of R14 (exact PET-MAD dynamics, saved every 1 fs up to 1000 fs after each start).

**How it is kept fair.** Every model gets the same true states, the same start times and the same total time; a step is a whole number of fs, so every state a model reaches has a true state at exactly the same time. The same bonds, grouped by the same rule from the true paths alone, are looked at in every model. The models have the same recipe and data (see `experiments/R12/card.md`). The 1 fs model that predicts the change of momentum is compared with the 1 fs model that predicts the momentum itself and with nothing else, and is left out of the four predictions (Lauren, 8 Dec: models that do not predict the same thing are not compared).

**What is measured** (`eval/steps_analyse_organic.py`). The error of a bond is its length in the model's rollout minus its true length at the same time. A bond's cycle time, whether that cycle time is well defined, and for how many steps the bond stays in line with a model's step come from the true paths with the code of R14 (`eval/vib_cycle_times.py`).
- A rollout is used up to the last step at which every bond of the molecule is within 0.5 Å of its true length. After that the molecule has come apart in the model, and its errors would swamp every average. How many rollouts are still used at each step is given beside every curve; it is itself a result.
- A typical error is the root mean square over bonds, start times and starts. How well it is known comes from drawing the molecules again with replacement, because the three states of a molecule and its bonds are not independent of each other.
- Every number is given for all 42 molecules (21 the models were trained on, 21 they never saw) and again for the 21 never seen.

**How each prediction is read** (fixed now, before any result).
1. and 2. "Near" bonds have a cycle time within 0.2 fs of the step, "far" bonds 0.5 fs or more away; D is the typical error of the near bonds minus that of the far bonds after 10 steps. The statistic is D of the model in line (12 fs for C-H, 11 fs for N-H) minus the larger D of the 9 and 15 fs models, with the same two groups of bonds in all three. Held if it is above zero by more than twice its uncertainty, failed if below zero by more than twice its uncertainty, undecided otherwise.
   Added 22 Dec, before any result: a model with a longer step has a larger error everywhere, which a difference of errors inherits, so the ratio near / far is given for every model as well. If the difference and the ratio point different ways, both are reported and the prediction counts as undecided.
3. The typical error of C-H bond lengths after one step from true states, for the ten models that predict the momentum. On logarithmic axes a straight line is drawn through the 8, 9, 15 and 16 fs models. A jump is an 11 or 12 fs model above that line by more than a factor of 1.15 and by more than three times the largest distance of those four models from their own line (the second condition is there because a smoothly bending curve lies off a straight line in its middle). Held if there is no jump. The 1.15 is a choice: there is one training run per step, so the difference between two runs of the same recipe is not known for these models.
4. The 12 and 15 fs models at the times both reach (60, 120, 180 fs), the same bonds, start times and starts, only where both rollouts are still used. Failed if the 12 fs model's typical C-H error at 180 fs is larger by more than twice the uncertainty of the difference, held otherwise.

**The direct look** (no prediction number; the mechanism itself). For the bonds in line with a model's step for 8 steps or more, and for those in line for 2 steps or fewer: the error after k steps against the place of the swing at which the rollout started. If errors add up in line, the part of the error that goes up and down once per cycle of the starting place grows with k for the bonds in line and not for the others. Written before the result: I expect no such growth beyond its uncertainty (the same reason as for prediction 1; confidence 75 in 100 that at 10 steps this part is below twice its uncertainty for the C-H bonds in line with the 12 fs model).

**Tests** (`python eval/steps_run_organic.py --selftest`, `python checks/test_steps_measure.py`; both on made-up data, no model). The runner with the exact dynamics of a made-up potential as "model" reproduces the true path at every step and start time, and its checks catch a model that does not move the atoms, one with wrongly scaled momenta, one that answers differently the second time, and a rollout that stops being a number. The analysis is run on made-up molecules with known cycle times and two made-up "models": one in which every step adds an error that depends on the place of the swing (predictions 1 and 2 read "held" and the direct look grows by the amount put in per step), and one whose errors do not depend on the place (nothing reads "held", errors grow as the square root of the steps).

## Checks

- Before any dynamics: a first pass reads every pair of the three 8 fs files and checks that it is a forward frame followed by its time-reversed copy.
- The computed state at 8 fs is compared with the authors' own 8 fs target for every starting state; nothing is written if the typical difference in a split is above 0.001 Å. That limit is loose (R14 measured 0.000003 Å for 126 states), so before training the typical and the largest difference and the number of pairs above 0.01 Å are printed (`bash run_r15.sh check`) and looked at. The states at 1, 9, 11, 12 and 15 fs have no outside data to be checked against; they rest on the counting of steps, which the tests cover.
- `checks/test_r15_pairs.py`: on a made-up file and potential, every written set holds the exact state at its step, the reversed copies are right, the 8 fs set equals the file it was made from, and the forward frames of all six sets are the same starting states in the same order.
- Before training starts: the six configs equal what the script builds and differ only in step, name and data; every data set has its manifest with the expected numbers of frames and the same 8 fs check.

## Assumptions

- The cycle times of R14 were measured on the 21 seen and 21 unseen molecules of R04, not on all 210. The training molecules are assumed to have the same C-H and N-H cycle times.
- The stored starting states are typical points of their constant-energy runs, so that the state S fs later, which is where the time-reversed copies start, is as typical as the start for every S (looked at before training, see above).
- Our exact dynamics is the authors' (checked at 8 fs for every state, see above).
- One training run per step length, one seed. A difference between two models smaller than the seed-to-seed difference of the existing 10 percent runs cannot be read; the prediction is therefore about a pattern across bonds inside one model, compared between models.

## Code

`data/make_r15_pairs.py` (the pair-making script of R12, `data/make_organic_strides.py`, with other times), `checks/test_r15_pairs.py`, `scripts/make_r15_configs.py`, `configs/flashmd_organic{1,8,9,11,12,15}_r15.yaml`, `scripts/run_r15.sh`.

**The measurement:** `eval/steps_run_organic.py`, `eval/steps_analyse_organic.py`, `checks/test_steps_measure.py`, `scripts/run_steps_measure.sh`; they use `eval/vibrations.py` and `eval/vib_cycle_times.py` of R14, which are on the branch `frozen-water-experiments` since 22 Dec together with R14's other files and its card. The data sets and trainings are those of `experiments/R12/card.md` (`data/make_organic_strides.py`, `scripts/launch_steps.sh`). The files named above for the pairs of 11 Dec (`data/make_r15_pairs.py`, `scripts/run_r15.sh`, `scripts/make_r15_configs.py`, the `_r15` configs and their tests) are kept on the branch `r14-vibrations` only: they belong to the earlier version of the data script and are not to be run.

## Review

First independent review, 11 Dec, before anything ran: nothing blocking. Taken up: the card's wording about "the same starting states" (above), a first pass over the layout of the files before any dynamics, the 8 fs check printed in full before training, the built-in tests of the underlying script run on the cluster, the masses of the data compared with those of the training configs, a lock against two data stages at once, and the test extended to the boxes and periodic flags of the reversed copies. Second look, 11 Dec: nothing blocking; its leftovers taken up (a stage of its own, `check`, that prints the 8 fs check in full and the six sets side by side and starts nothing; the configs compared by their entries; the bonds of the side-by-side comparison chosen once per pair). Those last small edits were tested but not reviewed a third time. Noted and left: the timing batch is one molecule (240 pairs of the first test molecule), so its hours estimate is for that molecule's size.

## Result

No measurement yet (22 Dec): the eleven models are training since 22 Dec, 15:06.

**The pairs (computed 11 Dec on torrnode7, 2 hours 10 minutes on six cards; checked 19 Dec with `run_r15.sh check`).**
- Written: 84,000 training, 10,500 validation and 10,500 test frames for each of 1, 8, 9, 11, 12 and 15 fs (`data/r15/organic<step>`).
- Our computed 8 fs state against the authors' 8 fs target, all 52,500 starting states: typical difference 0.0000001 Å in every split. Largest single difference 0.0005 Å (one training pair; momenta 0.8 in 100 of their size); in validation and test the largest is 0.000003 Å. No pair above 0.01 Å.
- The six sets side by side (validation split, 34,486 C-H bonds, the same bonds in every column): forward inputs have a kinetic energy of 0.1100 eV per atom and C-H lengths of 1.1142 ± 0.0569 Å in every set (they are the same states). The time-reversed inputs have 0.1094 to 0.1099 eV per atom and a C-H spread of 0.0569 to 0.0574 Å. The largest difference between any two of the twelve groups is 0.0006 eV per atom and 0.0005 Å. So the reversed inputs are as typical as the forward ones at every step length: the assumption below holds.

**Change of plan, 14 to 15 Dec (made in the step-length chat).** These six models became part of one set with the four of R12 (4, 16, 32, 64 fs) and a second 1 fs model that predicts the change of momentum. All of them are to be trained on data from one new run of the dynamics that keeps the state every 1 fs up to 64 fs (`experiments/R12/card.md` on the branch `frozen-water-experiments`, section "One set of organic models with the vibration chat"). The pairs above then serve as a free check of that run: its 1, 8, 9, 11, 12 and 15 fs targets have to equal these to the rounding of the files. That plan was carried out from 19 to 22 Dec (`experiments/R12/card.md`): the run of 19 Dec gave the trajectories of these pairs again (validation and test files identical to the last digit, the training file to 1.4e-7 Å at most), two training pairs further than 0.0001 Å from the authors' 8 fs targets were left out of all ten sets on Lauren's decision, and the eleven trainings were started on 22 Dec. Each set therefore has 83,996 training frames, not the 84,000 written above.

## Assumptions check

- "The stored starting states are typical points of their runs": holds, by the side-by-side numbers under Result.
- "Our exact dynamics is the authors'": holds at 8 fs for all 52,500 states (typical 0.0000001 Å).

## Next
