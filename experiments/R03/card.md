# R03: how much do the R01 numbers change between training seeds?

Status: done (run 1 Dec 2026). Approved to run by Lauren, 30 Nov 2026 ("do all three"). Runs with the code of R02.

**Why this exists:** R01 used one trained model. A second training of the same recipe, started from different random numbers (a different seed), gives a slightly different model. Until we know how much the one-step error and the build-up ratio change between such copies, a difference between any two models cannot be read.

**Question:** across three training seeds of one recipe, how much do the one-step error, the error at 160 fs and the build-up ratio vary?

**Models:** there is no second seed of the R01 model (300 epochs). There are three seeds of the same recipe trained for 100 epochs, which differ from the R01 model only in the number of epochs and the seed. They are used here, so this measures the spread for the 100-epoch recipe. Two more seeds of the 300-epoch recipe would need two new training runs; that is left until we know whether it is needed.

| Model | Frames seen | Labels seen | Total optimiser steps | Compared with | Tested on |
|---|---|---|---|---|---|
| e17_baseline_water16_all_s0, s1, s2 | 8,960 | 8,960 | 56,000 | each other; the R01 model (168,000 steps) | water test runs |

What does each compared model get that the others do not? Among the three: only the seed. Against the R01 model: the seed and a third of the training steps.

**What is run:** exactly R02's run (all R01 curves and the "turned at random" curve) for each of the three models: the same 112 starts in the 28 water test runs (the same liquid as training; runs never used in training), no corrections.

**Measured:** for each seed the three numbers of R01 (one-step error, error at the reading step, build-up ratio), per element. The spread is the largest minus the smallest of the three seeds. Read at each model's own reading step and also at step 10, so that the seeds are compared at the same time.

## Predictions (confidence, Claude's; Lauren's to add)

1. The one-step error of every 100-epoch seed is larger than that of the R01 model: 90%.
2. For each of the four build-up ratios (hydrogen and oxygen, position and momentum) the three seeds lie within 0.05 of each other at step 10: 60%.
3. The oxygen position ratio is above 1.05 in all three seeds: 70%.

**Cost:** three runs of about 30 to 60 minutes, side by side on three graphics cards of node 7.

## Result
Run 1 Dec 2026 on node 7 (results/eval/r03/s0, s1, s2). All four checks passed for every seed. Tested on the same 112 starts in the 28 water test runs (same liquid as training, runs never used in training).

**First attempt (30 Nov), 32 steps:** all three runs stopped between steps 26 and 32 (about 420 to 510 fs) because one curve reached an arrangement of atoms for which the exact force field returns no finite energy. Nothing was saved (the script writes at the end), so which curve it was is not known. The runs were repeated with 20 steps (320 fs), the same code.

Errors stay proportional up to step 7 or 8 (112 to 128 fs), against step 10 for the R01 model. Read at step 7 (112 fs) for all three seeds.

| | Seed 0 | Seed 1 | Seed 2 | R01 model (300 epochs), at its step 10 |
|---|---|---|---|---|
| One-step position error, hydrogen (A) | 0.0084 | 0.0089 | 0.0086 | 0.0044 |
| One-step position error, hydrogen (% of distance moved) | 3.0 | 3.1 | 3.0 | 1.6 |
| Position error at 112 fs, hydrogen (%) | 9.5 | 9.6 | 9.4 | (8.4 at 160 fs) |
| Position error at 160 fs, hydrogen (%) | 14.8 | 14.5 | 14.4 | 8.4 |
| Build-up ratio, hydrogen positions | 1.08 | 1.07 | 1.11 | 1.09 |
| Build-up ratio, oxygen positions | 1.19 | 1.19 | 1.20 | 1.15 |
| Build-up ratio, hydrogen momenta | 1.05 | 1.06 | 1.07 | 1.05 |
| Build-up ratio, oxygen momenta | 1.09 | 1.10 | 1.11 | 1.07 |
| Kept-or-reversed over turned-at-random, hydrogen momenta | 0.81 | 0.78 | 0.77 | 0.86 |
| Kept-or-reversed over turned-at-random, oxygen positions | 0.85 | 0.85 | 0.84 | 0.92 |

- The three seeds agree closely: every ratio differs by at most 0.04 between seeds, at step 7 and at step 10.
- These models have twice the one-step error of the R01 model. Their build-up ratios are the same as the R01 model's to within 0.05. So halving the one-step error did not change how mistakes combine; it lowered the error at 160 fs from 14.5% to 8.4%.
- With larger mistakes the proportional window is shorter (112 against 160 fs).

**Predictions:** all three held (one-step error larger for every seed; seeds within 0.05 at step 10; oxygen position ratio above 1.05 in all seeds).

## Assumptions check
- This is the spread for the 100-epoch recipe. The 300-epoch recipe still has one seed.
- The comparison with the R01 model changes two things at once (epochs and seed); the seed spread measured here (0.04) is small against the factor of two in one-step error.

## Next
A difference of more than about 0.05 in a build-up ratio between two models is larger than the spread between seeds. Save results during the run, so that a rollout that reaches an unphysical state still leaves its earlier steps.
