# R04: how does error build up for organic molecules, on molecules the model was trained on and on molecules it never saw?

Status: done (run 1 Dec 2026), with two open points. Approved to run by Lauren, 30 Nov 2026 ("do all three"). New code, reviewed by an independent agent before it runs.

**Why this exists:** R01 and R02 measured how error builds up in a short rollout of the water model. Water tests new arrangements of a system the model knows. The organic data allow a second question: does error build up differently on a molecule the model has never been trained on?

**Question:** for the organic model fed its own output for up to 192 fs: how large is the one-step error, how much has built up, and what is the build-up ratio, (a) from new states of training molecules and (b) from states of molecules that were never in the training set?

**The model:** flashmd_organic8_scratch. FlashMD with the PET backbone, 8 fs per step, trained with labels on all 84,000 training frames (168 molecules, 500 frames each), 100 epochs, one seed. No pretraining. No corrections in the rollout.

| Model | Frames seen | Labels seen | Total optimiser steps | Compared with | Tested on |
|---|---|---|---|---|---|
| flashmd_organic8_scratch | 84,000 (168 molecules) | 84,000 | 525,000 | exact dynamics and the control curves | see below |

**Data:** isolated organic molecules (3 to 84 atoms; hydrogen, carbon, nitrogen, oxygen) simulated at constant energy with the PET-MAD potential, at a wide range of temperatures (median about 770 K). 210 molecules, split by molecule: 168 for training, 21 for validation, 21 for testing. For each molecule the data hold 10 separate runs.

**Tested on, two groups of starts:**

| Group | Molecules | What the model has seen |
|---|---|---|
| Training molecules, new states | 21 of the 168 training molecules, chosen at random with a fixed seed | The molecule, and frames of the same run 42 fs earlier and 50 fs later. Not the start state itself |
| Test molecules | all 21 test molecules | Nothing of this molecule |

Three starts per molecule, from three different runs (126 starts in all). Every start is a stored frame advanced by 50 fs of exact dynamics. This is done for both groups, so that they differ only in whether the molecule was in the training set. Without it, the training-molecule starts would be frames the model was trained on.

**Ground truth:** exact dynamics with the potential that made the data (PET-MAD 1.0.0, steps of 0.25 fs). Our code already reproduces the published frames with these settings. The stored data hold no continuous path (only pairs of frames 8 fs apart), so the truth is computed, not read.

## What is run

The curves of R01 and R02, for 24 steps (192 fs): truth; model; one mistake then exact dynamics; the same at half size; the model's mistakes kept or reversed at random (one sign for the whole molecule), also at half size; and every atom's mistake turned to a random direction. Two random copies per start.

## What is measured

Per group and per element (hydrogen, carbon, nitrogen, oxygen), for positions and momenta, defined as in R01:
1. the one-step error;
2. the error at the reading step;
3. the build-up ratio (model divided by "kept or reversed"), and the two ratios of R02 (model and "kept or reversed", each divided by "turned at random").

Uncertainty: 68% intervals from resampling molecules.

## Predictions (confidence, Claude's; Lauren's to add)

1. The one-step position error of hydrogens is larger on test molecules than on training molecules: 85%.
2. Errors stay proportional to the size of the mistake for at least 96 fs in both groups: 60%.
3. The build-up ratio for hydrogen positions is between 0.9 and 1.1 in both groups: 50%.
4. The build-up ratios of the two groups differ by less than 0.1 (hydrogen and carbon positions): 60%. If so, a molecule being new makes each mistake larger but does not change how mistakes combine.

## Checks of the code (PASS or FAIL)

1. One exact step from each stored frame reproduces the stored frame 8 fs later (position within 0.00001 A).
2. The "kept or reversed" rule with the direction always kept stays on the model rollout.
3. and 4. The first step of each control has the same error size as the model's first step; a turned mistake is unrelated in direction to the original.

The bookkeeping was tested with stand-in worker processes and a made-up potential.

## Assumptions

1. One model, one training seed.
2. "New states of training molecules" are on runs the model was trained on. The training frames of a run are 100 fs apart (each with a copy 8 fs later). Starting 50 fs after one, the true path never falls exactly on a training frame, but it passes within 2 fs of one at steps 6, 7, 19 and 20. So they are new states, not new runs, and at those steps nearly seen states. A stricter version would need new simulations of the training molecules at other energies. Look for dips in the size of the mistake at those steps.
3. Molecules differ in size and temperature. Numbers are pooled over the atoms of an element across the group's starts, so large molecules weigh more.
4. The window and the reading step are found separately for each group. The two groups are compared at a common step (the earlier of the two reading steps), because the ratio changes with time.
5. The exact dynamics uses the atomic masses the data were made with (the standard masses of the ASE library). The training config has slightly different masses (hydrogen 1.00794 against 1.008); those are used only where training used them.

**Cost:** about 1 million force evaluations of PET-MAD: 30 to 60 minutes on the eight graphics cards of node 15, after 5 to 15 minutes in which the 21 worker processes start one at a time (scripts/run_r04.sh). Check 1 is printed right after start-up; if it fails the run is stopped.

## Result
Run 1 Dec 2026 on node 15 (results/eval/r04/). 63 starts on 21 training molecules and 63 starts on the 21 test molecules, 24 steps of 8 fs.

**Checks:** 2, 3 and 4 passed in both groups. Check 1 failed narrowly on momenta: one exact step reproduces the stored frame to 0.0000028 A (limit 0.00001 A), but the largest momentum difference over the 126 starts is 0.012% of that start's momentum (limit 0.010%). The run was left to finish. Likely reason, not yet verified: the worst start is a cold one, where the momentum is small and a fixed difference is a larger share. With the wrong masses the position difference would have been about ten times larger.

**Where the numbers can be read.** Training molecules: errors stay proportional up to step 9 (72 fs); the build-up ratio is the same at full and half size up to step 4. Test molecules: the proportionality test fails at step 3 for hydrogens (twice the half-size error over the full-size error is 0.55 for momenta), which points to a few starts whose error does not scale with the mistake, and they dominate the pooled numbers. Both groups are therefore compared at step 2 (16 fs).

| | Training molecules, new states | Test molecules, never trained on |
|---|---|---|
| One-step position error, hydrogen | 0.0072 A, 2.5% of the distance moved | 0.0092 A, 3.2% |
| One-step position error, carbon | 2.4% | 3.5% |
| One-step position error, nitrogen | 2.7% | 4.3% |
| One-step position error, oxygen | 1.6% | 3.0% |
| Position error at 16 fs, hydrogen | 3.6% | 5.2% |
| Build-up ratio at 16 fs, hydrogen positions | 1.17 (1.13 to 1.20) | 1.12 (1.08 to 1.21) |
| Build-up ratio at 16 fs, carbon positions | 1.14 (1.11 to 1.18) | 1.25 (1.21 to 1.28) |
| Build-up ratio, hydrogen positions, later | 1.22 at 32 fs, 1.37 at 64 fs | not read |
| Kept-or-reversed over turned-at-random, carbon positions | 0.93 at 16 fs, 0.88 at 32 fs, 0.67 at 64 fs | 0.88 at 16 fs |

- One-step mistakes are larger on molecules never trained on: by about 30% for hydrogens and by 45 to 90% for carbon, nitrogen and oxygen.
- The build-up ratio is above 1.1 in both groups and grows with time on training molecules (1.17, 1.22, 1.37). In water it was 1.05 to 1.15. So for organic molecules the consistent direction of the mistakes matters more.
- The size of the mistake stays the same along the rollout in both groups (hydrogens: 0.0066 to 0.0087 A on training molecules, 0.0087 to 0.0112 A on test molecules). The lowest values on training molecules are at steps 6, 7 and 19, where the true path passes within 2 fs of a training frame, but they are within the step-to-step scatter.
- Turned-at-random mistakes build up much more than mistakes with the model's pattern for the heavy atoms (0.67 for carbon at 64 fs). In water this effect was small.

**Predictions:** 1 held. 2 failed (72 fs and 16 fs, not 96 fs). 3 failed (1.17 and 1.12). 4: hydrogen differs by 0.05 (held), carbon by 0.11 (failed).

## Assumptions check
- Pooling over atoms lets a few starts dominate. On the test molecules this limits the reading to the first two steps. Medians over starts, and a look at the individual starts, are needed before anything later is read for that group.
- 21 molecules per group and 2 random copies per start: intervals are wider than for water.
- Check 1's narrow failure is not yet explained by measurement.

## Next
Look at the individual starts of the test group (which molecules, how hot) and repeat the summary with medians; verify the reason for check 1.
