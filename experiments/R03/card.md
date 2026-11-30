# R03: how much do the R01 numbers change between training seeds?

Status: approved to run by Lauren, 30 Nov 2026 ("do all three"). Runs with the code of R02.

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
(to be filled in)

## Assumptions check
(to be filled in)

## Next
(to be filled in)
