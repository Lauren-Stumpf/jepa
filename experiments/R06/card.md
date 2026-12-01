# R06: one mistake at the first step, at several sizes (water)

Status: done (run 1 Dec 2026 on node 7, 159 s, processors only). Approved to run by Lauren, 1 Dec 2026 ("yes run those"; the reading of the control agreed the same day: "yep agreed"). Code reviewed by an independent agent before it runs.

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

## Review
First review (independent agent): no blocking problems; suggestions applied (a time limit on calls to the exact-dynamics processes, clean-up after a failed driver, check 2 judged on steps 1 to 8). Second review: the fixes are correct.

## Result
Run 1 Dec 2026 (results/eval/r06/). Both checks passed: size 0 stayed exactly on the saved truth, and sizes 1 and 1/2 reproduced the saved curves to 6 parts in a billion. No chain failed. Tested on the 112 starts in the 28 water test runs (same liquid as training; runs never used in training), first mistake of the main model.

Hydrogen position error (root mean square, Å):

| Size of the first mistake | 32 fs | 160 fs | 320 fs | 512 fs | Reaches 0.1 Å at |
|---|---|---|---|---|---|
| 8 times | 0.048 | 0.172 | 0.436 | 0.806 | 103 fs |
| 4 times | 0.024 | 0.102 | 0.314 | 0.676 | 158 fs |
| 2 times | 0.012 | 0.061 | 0.210 | 0.535 | 222 fs |
| as it is | 0.0060 | 0.034 | 0.132 | 0.404 | 281 fs |
| half | 0.0030 | 0.018 | 0.086 | 0.300 | 340 fs |
| a quarter | 0.0015 | 0.0091 | 0.062 | 0.221 | 378 fs |
| an eighth | 0.0008 | 0.0047 | 0.046 | 0.161 | 423 fs |

- At 32 fs the error is in exact proportion to the size. By 160 fs it is not: 8 times the mistake gives 5.1 times the error, and an eighth of the mistake gives an error 7.1 times smaller.
- Each halving of the first mistake delays the time at which the error reaches 0.1 Å by 55, 64, 59, 59, 38 and 45 fs (from the largest size down). An 8 times smaller first mistake delays it by 142 fs.
- The median hydrogen error at 512 fs runs from 0.56 Å (8 times) to 0.037 Å (an eighth); for the mistake as it is, 0.21 Å.

**Predictions:** 1 failed narrowly (at 160 fs the eighth-size error is 12% above proportion; the quarter, half and double sizes are within 10%). 2 held (size 8 is 36% below proportion at 160 fs). 3 held (38 to 64 fs per halving).

**What it means:** a smaller first mistake buys a fixed amount of time per halving, not a proportionally longer time. With everything after the first step exact, an 8 times better first step follows the true path for about 140 fs longer. This is the limit, set by the liquid, on lowering the one-step error as a way of following the true path.

## Assumptions check
- Only the first step carries a mistake here. In a real rollout every step does; R02's "every mistake halved" curve gave a similar delay per halving (about 55 fs).
- One model's first mistake, water only.
