# R01: how does error build up in a short rollout of the water model?

Status: done (run 30 Nov 2026). Agreed and approved to run by Lauren, 30 Nov 2026 ("explain more clearly what this first iteration will be and then run it"). The code is reviewed by an independent agent before it runs.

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
Run 30 Nov 2026 on node 7 (results/eval/r01/summary.json, trajectories.npz, run.log). All three checks of the code passed. The half-size curves were confirmed afterwards to have exactly half the error at step 1.

Tested on: 112 starts in the 28 water test runs (the same liquid as training, runs never used in training). Model: flashmd_water16_scratch, no corrections.

**Window and reading step:** errors stay proportional to the size of the mistake up to step 10 (160 fs). The numbers are read at step 10.

| | Hydrogen | Oxygen |
|---|---|---|
| One-step position error | 0.0044 A, 1.6% of the distance moved (0.28 A) | 0.0009 A, 0.8% of the distance moved (0.10 A) |
| One-step momentum error | 2.6% of the typical momentum | 1.7% |
| Position error at 160 fs, model | 8.4% (7.8 to 9.0) | 4.2% (4.0 to 4.3) |
| Position error at 160 fs, random direction | 7.7% (7.2 to 8.1) | 3.6% (3.4 to 3.8) |
| Position error at 160 fs, one mistake only | 4.9% | 2.0% |
| Momentum error at 160 fs, model | 17.9% | 10.9% |
| Build-up ratio, position (with every mistake halved) | 1.09, interval 1.03 to 1.16 (1.10) | 1.15, interval 1.10 to 1.20 (1.15) |
| Build-up ratio, momentum (with every mistake halved) | 1.05, interval 1.03 to 1.07 (1.06) | 1.07, interval 1.04 to 1.11 (1.09) |

Position error of the model against time, hydrogens, as a share of the distance moved: 1.6% (16 fs), 3.2% (64 fs), 5.9% (128 fs), 8.4% (160 fs), 16.6% (256 fs), 31% (384 fs), 51% (512 fs).

- The model's error is 5 to 15% larger than the error of the same mistakes with their direction kept or reversed at random. By the rule on this card only the oxygen positions count as different from 1 (1.15 at both sizes, interval excludes 1). Hydrogen positions are at the edge of the band (1.09 and 1.10). The momentum ratios are inside the band, though their intervals exclude 1.
- So most of the build-up is explained by the size of the one-step mistakes and by how the true dynamics magnifies them. The consistent direction of the mistakes adds a small amount.
- One mistake, left alone, grows from 1.6% to 4.9% of the distance moved in 160 fs (hydrogens; in A, from 0.0044 to 0.034). That growth is the true dynamics.
- The size of the model's mistake does not change along the rollout: 0.0044 A at the first step, 0.0045 A at the tenth, 0.0045 A at the thirty-second (hydrogens), and the same along the random-direction chain. Within 512 fs the model does not make larger mistakes on its own output than on true states.

**Predictions:** 1 held (the window ends at step 10: before step 32, and at least step 6). 2 failed (oxygen positions are at 1.15). 3 held (the ratio outside the band is above 1).

## Assumptions check
- One training seed: not yet known how much these numbers change between seeds.
- The ratio at full and at half size agree to within 0.01 at step 10, so the reading does not depend on the size of the mistakes there. After step 10 they separate (hydrogen positions at step 12: 1.16 against 1.25).
- Beyond the window the ratio falls back towards 1 (1.04 and 1.06 for positions at 512 fs): once the true dynamics has magnified the errors a great deal, the direction of each new mistake matters less.

## Next
To be agreed with Lauren. Candidates, one at a time: a second control with every atom's mistake pointed in a fully random direction (does the pattern of the mistakes matter, or only their size?); other training seeds; organic molecules (new states of training molecules, and molecules never trained on).
