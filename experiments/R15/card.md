# R15: does a model's error add up when its step is as long as one swing of a bond?

Status: approved by Lauren on 11 Dec 2026 ("do all these and also 1 fs because im curios make sure its fair between them"; on adding an 8 fs model and keeping the time-reversed copies: "yes to both go ahead"). Code for the pairs and the training written and reviewed twice on 11 Dec. The pairs were computed on 11 Dec and checked on 19 Dec (see Result); no training has started. On 14 to 15 Dec the six models became part of one set of ten step lengths planned in the step-length chat (see Result). The code that will read the result (rollouts and bond errors) is written and reviewed while the models train.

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

## Review

First independent review, 11 Dec, before anything ran: nothing blocking. Taken up: the card's wording about "the same starting states" (above), a first pass over the layout of the files before any dynamics, the 8 fs check printed in full before training, the built-in tests of the underlying script run on the cluster, the masses of the data compared with those of the training configs, a lock against two data stages at once, and the test extended to the boxes and periodic flags of the reversed copies. Second look, 11 Dec: nothing blocking; its leftovers taken up (a stage of its own, `check`, that prints the 8 fs check in full and the six sets side by side and starts nothing; the configs compared by their entries; the bonds of the side-by-side comparison chosen once per pair). Those last small edits were tested but not reviewed a third time. Noted and left: the timing batch is one molecule (240 pairs of the first test molecule), so its hours estimate is for that molecule's size.

## Result

Nothing trained yet (19 Dec).

**The pairs (computed 11 Dec on torrnode7, 2 hours 10 minutes on six cards; checked 19 Dec with `run_r15.sh check`).**
- Written: 84,000 training, 10,500 validation and 10,500 test frames for each of 1, 8, 9, 11, 12 and 15 fs (`data/r15/organic<step>`).
- Our computed 8 fs state against the authors' 8 fs target, all 52,500 starting states: typical difference 0.0000001 Å in every split. Largest single difference 0.0005 Å (one training pair; momenta 0.8 in 100 of their size); in validation and test the largest is 0.000003 Å. No pair above 0.01 Å.
- The six sets side by side (validation split, 34,486 C-H bonds, the same bonds in every column): forward inputs have a kinetic energy of 0.1100 eV per atom and C-H lengths of 1.1142 ± 0.0569 Å in every set (they are the same states). The time-reversed inputs have 0.1094 to 0.1099 eV per atom and a C-H spread of 0.0569 to 0.0574 Å. The largest difference between any two of the twelve groups is 0.0006 eV per atom and 0.0005 Å. So the reversed inputs are as typical as the forward ones at every step length: the assumption below holds.

**Change of plan, 14 to 15 Dec (made in the step-length chat).** These six models became part of one set with the four of R12 (4, 16, 32, 64 fs) and a second 1 fs model that predicts the change of momentum. All of them are to be trained on data from one new run of the dynamics that keeps the state every 1 fs up to 64 fs (`experiments/R12/card.md` on the branch `frozen-water-experiments`, section "One set of organic models with the vibration chat"). The pairs above then serve as a free check of that run: its 1, 8, 9, 11, 12 and 15 fs targets have to equal these to the rounding of the files. Nothing of that plan has run (19 Dec), and it says that nothing starts without a further yes from Lauren.

## Assumptions check

- "The stored starting states are typical points of their runs": holds, by the side-by-side numbers under Result.
- "Our exact dynamics is the authors'": holds at 8 fs for all 52,500 states (typical 0.0000001 Å).

## Next
