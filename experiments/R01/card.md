# R01: how does error build up in a short rollout of the water model?

Status: agreed and approved to run by Lauren, 30 Nov 2026 ("explain more clearly what this first iteration will be and then run it"). The code is reviewed by an independent agent before it runs.

**New series.** On 30 Nov 2026 Lauren set aside every earlier experiment result (cards E00 to E29). The code, the data and the trained checkpoints are kept. Cards in this series (R01, R02, ...) do not use any earlier number as known: what is needed is measured again.

**Why this exists:** before building anything that steps in feature space, we want to understand error in an ordinary FlashMD rollout: how much builds up, and why. The idea agreed with Lauren: start from the error of one step, then ask how the errors of successive steps combine.

**Question:** when the water model is fed its own output for a few steps, does its error build up as fast as its one-step mistakes would if they pointed in unrelated directions from step to step, faster, or slower?

**The model:** flashmd_water16_scratch. FlashMD with the PET backbone, 16 fs per step, trained with labels on all 8,960 training frames (168,000 optimiser steps). One training seed. No pretraining.

| Model | Frames seen | Labels seen | Total optimiser steps | Compared with | Tested on |
|---|---|---|---|---|---|
| flashmd_water16_scratch | 8,960 | 8,960 | 168,000 | exact dynamics and the control curves below | water test runs |

**Tested on:** liquid water (64 molecules, q-TIP4P/f force field, 300 K, constant energy). The data are 280 separate simulation runs, split by run. Starts are stored frames of the 28 test runs, four per run (at 0, 0.5, 1.0 and 1.5 ps): 112 starts. No frame of a test run was used in training. "Unseen" therefore means new arrangements of a liquid the model knows (same box, same temperature), not a new substance.

**No corrections:** no energy correction, no thermostat, no fixing of the total momentum, no random rotation.

## What is run

G is 16 fs of exact dynamics (the force field that made the data, in steps of 0.25 fs). F is one step of the model. Every curve starts from the same stored frame and is compared with the truth at the same step, for 32 steps (512 fs).

| Curve | Rule | What it shows |
|---|---|---|
| Truth | exact dynamics from the start | the reference; zero error by definition |
| Model | the model fed its own output | what actually happens |
| One mistake | the model's first step, then exact dynamics | how one real mistake of the model grows by the true dynamics alone |
| Half mistake | as above with the first mistake halved | used to find the window (below) |
| Random direction | at every step: take the exact step, then add the model's mistake at that state, with its direction kept or reversed at random | the model's real mistakes, at their real size, but with no consistent direction from step to step |

**Why the controls use the model's real mistakes (Lauren's point, 30 Nov):** an earlier proposal was a random nudge whose size was matched to the model's error per element. That assumes the error depends only on the element. It may also depend on the state (how stretched a bond is, the angle of the molecule, how fast an atom moves), and the mistakes of the atoms of one molecule may be related. Using the model's own mistake at each state keeps all of that without our having to describe it. The "random direction" curve then differs from the model rollout in exactly one thing: whether the direction of each step's mistake is kept. (With the direction always kept, the rule gives back the model rollout; the code checks this.)

**The window:** inside some span of time, errors are proportional to the size of the mistake that caused them: halve the mistake and the error at every later time halves. The window is the largest step up to which twice the error of "half mistake" stays within 10% of the error of "one mistake" (positions and momenta, hydrogens and oxygens). Results are read inside the window only.

**The reading step (added after the code review, before the run):** the window tests one mistake. The model and the "random direction" curve make a mistake at every step and reach larger errors than one mistake does. So both are run a second time with every mistake halved (same random directions), and the build-up ratio is computed at both sizes. The three numbers are read at the last step inside the window up to which the two ratios differ by at most 0.05. Up to there the ratio depends only weakly on the size of the mistakes. Both ratios are reported, because their difference (up to 0.05) is not small against the 0.9 to 1.1 band used below: a ratio is called different from 1 only if both sizes put it outside the band on the same side.

**Also saved (added after the code review):** the size of the model's mistake at every step along the "random direction" chain and along the model's own chain. If the ratio differs from 1, this shows whether the two chains were making mistakes of the same size.

## What is measured

Error of a curve at a step: the root mean square, over atoms and starts, of the distance between its position and the true position, given in A and as a share of how far the true atoms have moved since the start. The same for momenta, as a share of the typical size of the true momentum. Always per element. Uncertainty: resampling of the 28 runs.

Three numbers:

| Number | Definition | What it tells us |
|---|---|---|
| One-step error | the model's error after step 1 | how good each prediction is |
| Error at the reading step | the model's error at the reading step | how much has built up |
| Build-up ratio | the model's error divided by the "random direction" error, at that step | 1: the mistakes combine as if their directions were unrelated. Above 1: they point the same way and add up. Below 1: consistent mistakes partly cancel (possible when the motion oscillates, because a push in a fixed direction is undone half a vibration later) |

## Predictions (confidence, Claude's; Lauren's to add)

1. The window ends before step 32 (512 fs): 80%. It reaches at least step 6 (96 fs): 70%.
2. At the reading step the build-up ratio is between 0.9 and 1.1 for all four of hydrogen and oxygen, position and momentum: 55%.
3. If a ratio is outside 0.9 to 1.1, it is above 1: 60%.

## Checks of the code (printed PASS or FAIL)

1. The truth after one step matches the stored frame 16 fs later, to the rounding of the stored file.
2. The "random direction" rule with the direction always kept stays on the model rollout (distance below 1% of the model's own error at every step inside the window; later steps are reported, not judged, because two model calls on a graphics card need not agree to the last digit and exact dynamics magnifies any difference).
3. The first step of "random direction" has the same error size as the first step of the model.

The bookkeeping was tested on a stand-in system that can be solved exactly (independent oscillators): with mistakes that have no fixed direction the ratio came out at 0.98 to 1.01, and with a constant push added to every step it moved away from 1 in both directions (2.3 for the slow atoms, 0.55 for the fast ones).

## Assumptions

1. One model, one training seed. How much the three numbers change between training seeds is the next thing to measure, before any two models are compared.
2. The four starts of one run are 0.5 ps apart and are not treated as independent: uncertainty comes from resampling runs.
3. One sign per start and step is used for the whole box. Reversing each atom's mistake separately would be a different control (it would also break the relation between the mistakes of neighbouring atoms).
4. The stored start frames are rounded to 6 significant figures. Every curve starts from the same rounded frame, so this cannot favour one curve.

**Measure and rule:** the three numbers, per element, for positions and momenta. A build-up ratio differs from 1 if its 68% interval from resampling runs excludes 1 and it is outside 0.9 to 1.1.

**Cost:** about 20 to 30 minutes on one graphics card and 24 processors of node 7 (eval/rollout_error_water.py).

## Not in this iteration (later, one at a time)

- Organic molecules, with starts from new states of training molecules and from molecules never trained on (Lauren, 30 Nov).
- Other training seeds; weaker models; models with 1 and 4 fs steps.
- Splitting the error by kind of motion (whole molecule moved, turned, or deformed) and by the step at which it was made.
- Whether the one-step error depends on bond stretch, angle or speed.

## Result
(to be filled in)

## Assumptions check
(to be filled in)

## Next
(to be filled in)
