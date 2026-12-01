# R06: one mistake at the first step, at several sizes (water)

Status: approved to run by Lauren, 1 Dec 2026 ("yes run those"; the reading of the control agreed the same day: "yep agreed"). Code reviewed by an independent agent before it runs.

**Why this exists:** Lauren's proposal for another control: "change the amount of error we apply in the first step for the one error added and then rolled out like normal". R01 has this control at two sizes: the model's own first mistake followed by exact steps ("only the first mistake"), and the same at half size. This card runs it at seven sizes. It answers: if a model's first mistake were 2, 4 or 8 times smaller, or larger, how would the error at later times change, with the liquid itself doing everything after that first step?

**Model and data:** the first mistake of the main water model (flashmd_water16_scratch, 16 fs steps, 300 epochs), as saved by R02 for 112 starts in the 28 test runs (same liquid as training; runs never used in training). No model is run here: only exact dynamics (q-TIP4P/f, processors).

## What is run

For each start and each size s in 1/8, 1/4, 1/2, 1, 2, 4, 8:
- step 1 = the true state after one step, plus s times the model's first mistake (positions and momenta);
- steps 2 to 32 = exact 16 fs steps;
- at every step, the distance of every atom from the truth.

Size 0 is run as well: it must stay on the truth.

**Measured:** for hydrogens and oxygens, at every step and size: the root mean square distance from the truth in ångströms (95% interval from resampling the 28 runs) and the median distance. Shown as one curve per size.

## Predictions (Claude's, written before the run)

1. For sizes 1/8 to 2, the error up to 160 fs is in proportion to the size: at 160 fs the hydrogen error of size s is within 10% of s times the error of size 1. 85%. (R01 found this for sizes 1/2 and 1.)
2. For size 8 proportion fails before 160 fs: its hydrogen error at 160 fs is more than 10% below 8 times that of size 1. 60%. Reason: a large error cannot keep growing at the same rate once molecules are far from where they should be.
3. Each doubling of the first mistake brings forward the time at which the hydrogen error reaches 0.1 Å by a roughly constant amount, between 40 and 70 fs. 60%. (In R02, halving every mistake of the rollout delayed it by about 55 fs.)

**What the outcomes would mean:** if 3 holds, the gain from a smaller one-step mistake is a fixed amount of time per halving, however small the mistake already is. That is the limit on "make the one-step error lower" as a way to follow the true path for longer.

## Checks of the code
1. Size 0 stays on the saved truth (largest distance below 0.000001 Å).
2. Sizes 1 and 1/2 reproduce the two curves R02 saved (root mean square error within 0.1% at steps 1 to 8).

**Cost:** about 15 minutes on the processors of one node. No graphics card.

## Result
(to be filled in)
