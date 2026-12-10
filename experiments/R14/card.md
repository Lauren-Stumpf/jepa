# R14: what the models do to the fast vibrations (bonds and angles)

Status: agreed and approved to run by Lauren, 8 Dec 2026 ("do this for water and oragnic the published models", in reply to the list of three runs below). New code. Predictions written on 8 Dec before any result was seen and not changed since. First independent review of the water code on 9 Dec: nothing blocking, eight points to fix and ten small ones, all taken up. Second review (of those changes) and first review of the organic code on 9 to 10 Dec: each found the same fault in how prediction 1 would be read, plus smaller points; taken up as described in the section "Review" below. Nothing had been run on the cluster when any of these points were applied.

**Why this exists.** Atoms joined by a bond move towards and away from each other again and again, like a weight on a spring; the angle between two bonds opens and closes in the same way. These vibrations are the fastest motions in our data. A model that jumps forward in steps has to get two things right about each of them: how big the swing is, and where in its swing the bond is. Lauren asked (8 Dec) to look at this directly, for single bonds and angles, before any more theory:

1. **Graph 1.** "can we look at the one step error across an oscillation to see how they're distributed for different bonds / angles". For one model step: is the model's error the same wherever the bond is in its swing when the step starts, or does it depend on that?
2. **Graph 2.** "can we plot the oscillation graph we get for rolling out vs the oscillation in the graph for different bonds / angles so we can [see] whether it gets it right - we can also add what a perfect spring would look like". Follow single bonds and angles through a rollout, next to the truth and next to a perfect spring.

Lauren's choices of 8 Dec: both water and organic molecules; a 1 fs model first for graph 1; for graph 2 a step chosen from how long the vibration's cycle is (at least four dots per cycle); other step lengths later.

Parked by Lauren on 8 Dec, to come back to after this card: how energy is shared between kinds of motion, and repeating the measurements with heavier hydrogens.

## Words

- **Coordinate:** one bond length (Å) or one angle between two bonds (degrees).
- **Cycle time:** the time one full swing takes. Measured from the true path, per kind (all O-H bonds together) and per coordinate.
- **Position in the cycle:** a number from 0 to 1 computed from one state: 0 = longest (or widest), 0.5 = shortest (or narrowest).
- **Swing size:** the largest distance from its resting value that the coordinate would reach if it went on as a perfect spring from the state it is in.
- **Resting value:** the value a coordinate swings about. It drifts slowly as the surroundings of the bond change, so at each time it is taken as the coordinate's average over the four cycle times around that time.
- **Clean:** once the slow drift of the resting value is taken out, is what is left one vibration, or several motions mixed? A coordinate is clean if at least half of that fast movement is at one cycle time. Coordinates that are not clean are left out and counted, because "position in the cycle" means little for them. (This does not test whether a coordinate drifts: the drift is removed first.)
- **Perfect spring:** a formula, no network. "Own spring" knows that coordinate's own resting value and cycle time, read off its true path. "Kind spring" uses one resting value and one cycle time for every coordinate of the kind, known in advance. The two differ mainly in the resting value.
- **Change of swing size after a step:** given as two numbers, because each can mislead in one way. The plain difference (swing size of the model's state minus swing size of the true state) is pushed upwards by random error, since a distance grows on average when noise is added to it. The part of the error that points along the swing is not, but it goes negative for a model that keeps every swing and is only ahead or behind in time. The second is never above the first.

The exact definitions are at the top of `eval/vibrations.py`.

## What is run

**Water** (our own models; the truth is already stored every 0.25 fs, so no simulation is needed):

| Model | Step | Predicts | Trained on | Tested on |
|---|---|---|---|---|
| flashmd_water1_scratch | 1 fs | positions, and the change of each momentum | 8,960 frames, 168,000 optimiser steps | the 28 water test runs: same liquid as training, runs never used in training |
| flashmd_water4_scratch | 4 fs | positions and momenta | as above | as above |
| flashmd_water16_scratch | 16 fs | positions and momenta | as above | as above |

For each model: one step from the true state at 46 times in each test run (every 37 fs from 74 fs), and a rollout of about 200 fs from four true states in each run (112 rollouts), every step saved. No correction of any kind (no rotation, no momentum fix, no energy rescaling, no thermostat), as in R01 to R11.

The 1 fs model differs from the other two in what it predicts (the change of the momentum, not the momentum). Each model gets its own pictures; the sizes of their errors are not compared with each other here. A 1 fs model that predicts the momentum itself is to be trained afterwards (Lauren, 8 Dec).

**Organic molecules** (the authors' published models at 1 and 4 fs; our own organic model steps 8 fs): the 126 starts of R04 (63 on molecules our 8 fs model was trained on, 63 on molecules it never saw; the published models were trained on all of them). The true path is recomputed with PET-MAD and saved every 1 fs from 60 fs before each start to 260 fs after it. Then, for each published model: one step from the true state at 0, 5, ..., 195 fs after every start (40 times), and one rollout of 200 fs from every start (126 rollouts). A kind of bond or angle is named by its elements (C-H, H-C-H, ...) and analysed only if its main cycle time is at most 40 fs and it has at least 30 coordinates; for kinds slower than 30 fs the resting value is averaged over 120 fs, which is fewer than four cycles. R11 expected, but did not check, that the published 1 and 4 fs models were trained on all 42 molecules.

Cost: water, one graphics card per model, expected well under an hour in all, with a small batch timed first. Organic true paths: five graphics cards with three worker processes each; published models: two cards.

## Predictions (Claude's, written before any result; confidence in brackets)

Graph 1:
1. For the 16 fs water model, the average error in swing size after one step is negative for the O-H bond: one step makes the swing a little smaller (65%). I have no prediction for the 1 fs model.
2. The one-step error depends on where the bond is in its cycle: for the O-H bond, the average line of the value error moves up and down along the cycle by more than five times its own uncertainty, for all three models (80%).
3. For the swing-size error of the O-H bond, the part that is the same at opposite places in the cycle ("twice per cycle") is larger than the part that reverses ("once per cycle") for the 1 fs model (55%, close to a coin toss).

Graph 2:
4. In the rollouts of the 1 fs water model the bonds go out of time before their swing changes size: at the first time when 25 of every 100 O-H bonds are more than a quarter of a cycle out, the model's average swing size is still within one tenth of the true one (60%).
5. The O-H bonds go out of time sooner than the H-O-H angles: at every time after 50 fs, more bonds than angles are more than a quarter of a cycle out (75%).

Perfect spring:
6. Over 1 fs, the own spring predicts the O-H bond length better than the 1 fs model does (60%). Over 16 fs the model is better than both springs (85%).

What would count against the ideas discussed on 8 Dec: if the average lines of graph 1 are flat (prediction 2 fails), the error of a step does not depend on where the step starts, and there is no step length at which errors could add up for that reason. If in graph 2 the swing shrinks while the timing stays right, the shrink does not come from the model losing track of the timing.

## Assumptions

- A coordinate's position in its cycle can be read from one state (value and rate of change). Checked in the run: it is compared with an independent definition (time since the last peak of the true path) on 400 random coordinates and times; the two should agree within a tenth of a cycle for at least nine in ten.
- The resting value of a bond drifts slowly as its surroundings change, so the resting value used at each time is the coordinate's average over the four cycle times around that time.
- One trained model per step length: differences between models could be differences between training runs. R03 measured that spread for the 16 fs model only.

## Checks built into the run

- The model step used here gives the same next state as the function that was checked against the stored training pairs (6 states, limit 1e-5).
- After one step from a true state the model is much closer to the true next state than the state moved, for hydrogens and oxygens, positions and momenta. A wrong unit, mass or momentum convention would fail this.
- The same state stepped twice gives the same result, by the measure and limit of the first check (1e-5; two calls on a graphics card can differ in the last digit of a single-precision number, which is 1.9e-6 Å at a position of 17.8 Å).
- Organic: the new true path agrees with the one R04 saved (at 8 fs after each start within 0.001 Å); the one-step check is made for hydrogens and for heavier atoms; the masses the runner uses are the ones the analysis uses.
- Tests on made-up data with a known answer: `checks/test_vibrations.py`, `checks/test_vib_analyse_water.py`, `checks/test_vib_organic.py`.

## How the predictions are read (added 9 Dec after the review, before any result)

The predictions above are unchanged. The review showed that three of the measurements they were written for can mislead, so each is read as follows:

- Prediction 1 (one step makes the swing smaller): decided by the plain difference of swing sizes, which is the quantity the prediction names, averaged per run, with the spread across the 28 runs as its uncertainty. It holds if that average is below zero by more than twice its uncertainty and fails if it is above zero by more than twice its uncertainty. The part of the error along the swing is given beside it and is always the lower of the two. If the plain number is not below zero, the swing is not smaller after one step, whatever the second number says. (Changed on 10 Dec, before any result: the second review showed that the second number alone, which this line named on 9 Dec, reads a pure timing error as a shrink.)
- Prediction 2 ("more than five times its own uncertainty"): holds for a model if the larger of the once-per-cycle and twice-per-cycle parts of the value error is more than five times its run-to-run uncertainty. The highest minus the lowest of the 24 averages is not used: with no pattern at all it comes out at about four times the uncertainty of one average.
- Prediction 3 (twice against once per cycle): each of the two sizes is compared with its own run-to-run uncertainty first. A size below about twice its uncertainty counts as "no such part", and a timing error alone leaves a small once-per-cycle part, so a difference between two small sizes will not be read as a result.
- Prediction 4 (timing goes before swing size): the model's swing is measured about the truth's resting value, which reads too large once the model has left the truth. So the swing about the model's own resting value is used where the step allows it (at least four dots per cycle), and a control shows what the measurement does to a motion with nothing wrong with it: the true path of the same bonds from another start time, put through the same measurement. The control pairs start times 500 fs apart in the same run; the analysis stores how much a bond's resting value differs between two times against the time between them, which shows whether 500 fs is long enough for the two to be unrelated. The own-resting-value numbers do not exist for the first 19 fs (O-H) or 43 fs (H-O-H) of a rollout or the same stretch before its end; if the time the prediction asks about falls there, the ordinary number is used (early in a rollout the two agree). For the 16 fs model, and for O-H at 4 fs, there is no own-resting-value measure, so there a real shrink reads smaller than it is.
- Timing row of graph 1: random error that is larger in the value than in the rate gives the timing error a twice-per-cycle part with zero average. No prediction rests on that row, and such a pattern alone is not read as a finding.

The stored true runs hold 6 significant figures. The analysis estimates the size of that rounding in a bond length and in an angle from the true path itself; a one-step error below it cannot be seen.

## Review

First independent review (9 Dec 2026, water code, before anything ran): nothing blocking. It ran both test files, ran the model stage end to end with stand-ins for the network, and tested the analysis on a made-up water that is not a perfect spring (bonds steeper when squeezed than when stretched, coupled, resting values drifting): a "model" equal to the truth gave errors of exactly zero at 1, 4 and 16 fs; the truth shifted by 0.10 fs was read as +0.100 to +0.102 fs; every swing multiplied by 0.97 was read as 0.97 to eight digits.

Taken up from it: the model's swing in graph 2 is measured about the truth's resting value (control and own-resting-value measure added, medians stored); the swing difference of graph 1 is pushed up by random error (unbiased measure added and used in the pictures); the once- and twice-per-cycle sizes had no uncertainty (run-to-run uncertainty added); check 3 asked for bit-for-bit equality on a graphics card (now a limit, sizes reported; the limit was corrected after the second review, see below); worker processes were started after the model was on the graphics card (now before); three faults in the pictures (axis title over the legend, dots joined where there are fewer than four per cycle, springs named by cycle time only); the search for a kind's cycle time is limited to below 60 fs and its result is checked against the expected range; strict JSON; wording.

Second review of the water code (9 Dec, of the changes above) and first review of the organic code (9 to 10 Dec), both before anything ran. Both found one blocking point, the same one: the measure added after the first review (the part of the error along the swing) reads a model that is only out of time as a shrinking swing, and the card read prediction 1 from it alone. Taken up: prediction 1 is read from the plain difference, both numbers are stored, logged and drawn, and a test with a pure time shift is added. Also taken up: the yardstick for prediction 2 (above); the limit of the "same state twice" check, which was tighter than one last digit of a single-precision number, in both runners; a value that is not a number is now kept by the first check wherever it stands; groups (runs, molecules) count in proportion to their number of values in the run-to-run uncertainties; statements in this card about the organic runs that did not match the code. Still open from the organic review, to be done and reviewed before the organic stages run: the run script (a small timing batch with its own file names, logs added to and not replaced, stages refusing when an earlier check failed), how a kind's cycle time is found, kinds that mix single and double bonds, the position-in-the-cycle check per kind, and pictures with more than three kinds.

Third review of the water code (10 Dec, of the changes after the second): nothing blocking for running the water stages or reading their results. Its one picture fault (the second line of graph 1's middle row could fall outside the panel) and its small points were fixed; those last fixes touch one plot limit, one list of time separations and wording, and were not reviewed again.

## Code

`eval/vibrations.py` (definitions), `eval/vib_run_water.py` (runs a water model), `eval/vib_analyse_water.py` (numbers), `eval/vib_plots.py` (pictures). Organic: `eval/vib_run_organic.py`, `eval/vib_analyse_organic.py`.

## Result

(to be filled in)

## Assumptions check

(to be filled in)

## Next

(to be filled in)
