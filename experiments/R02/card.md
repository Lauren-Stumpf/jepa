# R02: does the pattern of the model's mistakes matter, or only their size?

Status: approved to run by Lauren, 30 Nov 2026 ("do all three"). The code change is reviewed by an independent agent before it runs.

**Why this exists:** R01 compared the model with a control that keeps the model's real mistakes and only reverses the whole box's mistake at random at each step. Lauren's proposal is a simpler control: at each step, point every atom's mistake in a completely random direction. That control removes more than the first one. It also removes the pattern of the mistake: which atoms are wrong together (for example both hydrogens of a molecule pushed outward), and which way a mistake points relative to its molecule (along a stiff bond, or sideways). Running both controls shows whether that pattern matters.

**Question:** over the first 160 fs, does the error build up differently when every atom's mistake is turned to a random direction, compared with the same mistakes kept or reversed as a whole?

**Model and data:** as R01. flashmd_water16_scratch (16 fs, all 8,960 training frames, 168,000 optimiser steps, one seed), no corrections. 112 starts in the 28 water test runs (the same liquid as training; runs never used in training).

## Curves

Everything of R01 is run again unchanged (same random numbers), plus one new curve.

| Curve | Rule at each step | What it removes compared with the model |
|---|---|---|
| Model | the model fed its own output | nothing |
| Kept or reversed (R01) | exact step, plus the model's mistake at that state, kept or reversed for the whole box | only the consistency of direction from step to step |
| Turned at random (new) | exact step, plus the model's mistake with every atom's part turned to a new random direction of the same length | that consistency, and the pattern of the mistake |

An atom's position mistake and momentum mistake are turned together. The new curve is also run with every mistake halved, as in R01.

**Measured:** at the R01 reading step (step 10, 160 fs) and at every step: the error of "kept or reversed" divided by the error of "turned at random", per element, for positions and momenta, with a 68% interval from resampling the 28 runs. 1 means the pattern does not matter. Above 1: mistakes with the model's pattern build up more than patternless mistakes of the same size. Below 1: less.

## Predictions (confidence, Claude's; Lauren's to add)

1. At step 10 the ratio is outside 0.9 to 1.1 for at least one of the four (hydrogen and oxygen, position and momentum): 65%.
2. If it is outside, it is above 1: 60%. Reason: a randomly pointed mistake puts part of the error along the stiff bonds, where it turns into a fast vibration and does not grow; the model's own mistakes may sit more in the soft motions (a molecule turning or moving as a whole), which do grow.

## Checks of the code

The three checks of R01, and a fourth: the first step of the new curve has the same error size as the model's first step (turning keeps the length), and a turned mistake is unrelated in direction to the original. The R01 numbers must be reproduced, because the R01 curves are unchanged by the new option.

**Cost:** about 30 to 60 minutes on one graphics card of node 7 (it does more than R01, on fewer processors).

## Result
(to be filled in)

## Assumptions check
(to be filled in)

## Next
(to be filled in)
