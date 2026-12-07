# R12: our own models at other step lengths

Status: agreed, code not yet written (3 Dec 2026). Lauren, 3 Dec 2026: "happy with those 7 models and cost - train model and generate the organic data, do the different timesteps and also do it for the sympeltic and original flashmd" and "time is not a problem". So: the seven models of Part B as listed (organic 64 fs included), the organic data up to 64 fs, and Part A. An organic 1 fs model was offered and not asked for; it is not in. New code is reviewed by an independent agent before it runs. The published models (the original family and the newer and symplectic ones) and a symplectic model of our own are separate cards (R11, R13).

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

What does each arm get that the others do not? Only the step length: the same starting states, with the target being the exact state one step later. One exception already in the models we have: the 1 fs water model predicts the change of each momentum and the others predict the momentum itself, as the FlashMD paper does for short and long steps.

**Data for the new models.**
- Water: the 280 simulation runs are stored every 0.25 fs, so pairs for 8, 32 and 64 fs are cut from them by the script that made the 1, 4 and 16 fs pairs. No new simulation. Minutes, no graphics card.
- Organic: the authors' file holds 8 fs pairs only. For each of the 52,500 starting states (training, validation and test) the exact state after 4, 16, 32 and 64 fs has to be computed with PET-MAD, in steps of 0.25 fs, as R04 did for its exact trajectories. One run of 64 fs per state gives all four. That is 13.4 million force evaluations. I do not have a measured rate to hand: R04's card estimated 1 million in 30 to 60 minutes on the 8 cards of torrnode15, which would make this 7 to 13 hours; the real rate may be two to three times faster. The rate is measured on a small batch before the full run. Stopping at 32 fs halves the cost. This needs a new script.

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

## Order of the work (7 Dec)

1. Water pairs for 8, 32 and 64 fs (minutes, no graphics card), then the three water models on three cards of torrnode15.
2. At the same time, the organic data on the other five cards of torrnode15: a timing batch first, then the full run.
3. When the organic data is written and has passed its check against the authors' 8 fs targets: the four organic models on four free cards of torrnode7.
4. While the models train: the code for rollouts at other step lengths (Part A and the tests of the new models), written and reviewed.

## A rate measured since the card was written

R10's log (read on 3 Dec): 3,150 single evaluations of PET-MAD took 5 seconds on the 8 cards of torrnode15 once the worker processes were running, about 630 a second. If a step of exact dynamics costs the same as one evaluation, the 13.4 million steps for the organic data take about 6 hours. This is still measured on a small batch before the full run.

A free check comes with the data: the exact state after 8 fs is also saved on the way, and has to agree with the 8 fs target in the authors' file. If it does not, our exact dynamics differs from theirs and nothing is trained on it.

## For Lauren to decide (answered on 3 Dec: the seven models as listed; Part A is included)

1. Are these seven models the right list? An organic 1 fs model would add 13.5 hours on one card and almost no data cost. Leaving out the organic 64 fs model halves the cost of the organic data; the authors' own advice for organic systems is 8 fs (careful) to 16 fs (bold), so 32 fs is already beyond what they recommend.
2. Part A can run before any training. Do you want it first?

## Result

Not yet run.
