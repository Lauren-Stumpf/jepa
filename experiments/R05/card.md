# R05: what is the error of the water rollout made of?

Status: done (analysis run 1 Dec 2026). Asked for by Lauren, 1 Dec 2026 ("lets break the position errors down and also look at the momentum errors", and "can we test this" about the sentence quoted below). Nothing new is run on the nodes: this card only reads the rollouts that R02 saved. The analysis code is reviewed by an independent agent before it is run on the real file.

**Why this exists:** R01 to R03 measured how large the error of a rollout is at each time, as one number per element (the root mean square distance from the true position). One number hides what the error consists of. This card splits that number in several ways, and tests a sentence I wrote to Lauren on 1 Dec: "The model's drifted state is still an ordinary arrangement of liquid water: its bond lengths stay in the same range as the truth, and its mistakes do not get bigger."

**Model and data:** the file `results/eval/r02/trajectories.npz`. Model flashmd_water16_scratch (16 fs steps, trained on all 8,960 frames, one seed), fed its own output for 32 steps (512 fs) with no corrections. 112 starts, 4 in each of the 28 water test runs (the same liquid as training; runs never used in training). The file also holds the exact trajectory from each start and the control rollouts of R01 and R02.

## Questions and how each is measured

Atoms are compared at the same time: the model's rollout at step k against the exact trajectory at step k. "Truth" is the exact trajectory.

1. **Is the error spread over all atoms or carried by a few?** For each time: the root mean square distance from the truth (the number used so far), the median (half the atoms are closer than this), and the distance that 9 atoms in 10 are closer than. If the error is spread evenly, with no atoms far out, the root mean square is about 1.13 times the median (the value for errors that follow a bell curve in each direction). If the root mean square is far above that, a few atoms carry it.

2. **Position: wrong place, turned, or wrong shape?** A water molecule can differ from its true counterpart in three ways. Its centre can be in the wrong place. It can be turned the wrong way. Its shape can be wrong (bond lengths, angle between the bonds). For every molecule the difference is split into exactly these three parts, in this order: the difference of the centres of mass; then the turn that brings the true molecule as close as possible to the model's molecule; then what is left. The three parts add up to the full difference of every atom. For hydrogens the size of each part is reported in ångströms. The squares of the three sizes need not add up exactly to the square of the total; the code reports how close they come.

3. **Momentum: whole-molecule movement, turning, or vibration?** The momenta of a molecule's three atoms are split into the movement of the molecule as a whole, its turning, and what is left (the bonds stretching and bending). This split is exact: the three kinetic energies add up to the molecule's kinetic energy. It is applied to (a) the model's state and the true state, giving a temperature for each kind of motion, and (b) the difference between the model's momenta and the true momenta, giving how wrong each kind of motion is. In (b) the scale is a temperature too: 0 K means identical, and on average twice the true temperature means the model's motion of that kind has no relation to the true one (if the model's state is as hot as the true one). At late times the model's molecules are turned relative to the true ones, so (b), which uses the true molecule to decide what counts as turning and what as vibration, mixes the three kinds; (a) does not have this problem.

4. **Are the model's states ordinary?** Quantities that can be measured on a state with no reference to the true path, compared between the model's states and the true states at the same time: average bond length and its spread, average angle and its spread, temperature of each kind of motion, temperature of hydrogens and of oxygens, the distance from each oxygen to the nearest oxygen of another molecule, the distance from each hydrogen to the nearest oxygen of another molecule, and the smallest such distances (two molecules too close together would be a state the liquid never visits). The uncertainty of each difference comes from resampling the 28 runs.

5. **Does one step of the model make a kind of motion smaller than it should be?** After the first step only (where the model and the truth start from the same state): for each kind of motion, how much of the true motion is present in the model's output. 1 means all of it. A mistake that is unrelated to the true motion leaves this number at 1 on average, so a value below 1 is a mistake with a consistent direction. It can come about in two ways: the model returns that motion smaller than it is, or it returns it at the right size with the wrong direction or timing. To tell the two apart the kinetic energy of that kind of motion in the model's output is reported next to it, divided by the true one: both below 1 means smaller; a share below 1 with an energy ratio near 1 means wrong direction or timing. Both sets of momenta are split using the true molecule, so that a wrong position alone cannot move the number.

Controls: the same splits for "turned at random" (exact steps plus mistakes of the same size in random directions) and for "only the first mistake". If a feature of the model's error appears in the controls as well, it comes from the liquid and not from the model.

## Predictions (Claude's, written before the analysis was run)

I had already looked at one of the 112 starts (the one shown in the viewer), so predictions 1 and 2 are informed by that one box.

1. From 200 fs on, the median hydrogen error is less than half of the root mean square, in the model and in the "turned at random" control alike: 75%.
2. The first mistake is mostly wrong shape and wrong turn, with "wrong place" the smallest of the three for hydrogens. By 512 fs "wrong place" is the largest: 70%. Reason: one 16 fs step is longer than one bond vibration (about 9 fs), so the stage the vibration has reached is the hardest thing to predict; a molecule's centre moves slowly.
3. The wrong-shape part stops growing within the first 150 fs, at about 0.03 to 0.05 Å for hydrogens: 60%. Reason: a bond can only be wrong by as much as bonds vary.
4. The model's bond-vibration temperature is below the true one by more than 10 K at 512 fs, while whole-molecule movement and turning stay within 10 K of the truth: 55%. Reason: a model trained to minimise the squared error returns an average of what it cannot resolve, which is smaller than the real motion. I am least sure of this one.
5. Average bond length, average angle and the two neighbour distances of the model's states match the truth within the resampling interval at all times: 70%. If prediction 4 holds, the spread of the bond lengths is narrower in the model than in the truth.
6. After one step the share of the true motion present in the model's output is below 0.99 for vibration and within 0.01 of 1 for whole-molecule movement: 55%.

**What the outcomes would mean:** if 4 and 5 hold, the sentence quoted above is right about the arrangement of the molecules and wrong about their vibration, and the vibration is where a longer rollout should be watched (R07). If the temperatures of all three kinds of motion match the truth, the model's states are ordinary by every measure taken here, over 512 fs.

## Checks of the code

Printed with PASS or FAIL:
1. Built-in test on made-up molecules: a molecule that is only moved, only turned or only stretched is attributed to the right part; a made-up rigid rotation has zero vibration energy; made-up random momenta at 300 K give 300 K for each kind of motion (also for 64 molecules, the size of the real box); hydrogens and oxygens are not mixed up; an atom's own molecule is not counted as its neighbour.
2. In the real file: atoms are ordered oxygen, hydrogen, hydrogen, and every true bond is shorter than 1.3 Å.
3. The three position parts add up to the full difference for every atom; the three kinetic energies add up to the total.
4. The root mean square hydrogen and oxygen error of the model computed here equals the value in R02's summary at every step.

## Review
First review (independent agent, 1 Dec 2026): one blocking problem (the "only the first mistake" rollout is saved as undefined at step 0, which stopped the script) and three points to improve (the first-step number could be moved by a wrong position alone; it could not tell a smaller motion from a wrongly timed one; the built-in test missed several kinds of mistake). All fixed. Second review: no blocking problems; all five deliberately planted mistakes are now caught by the built-in test; one minor tightening applied.

## Result
Run 1 Dec 2026 on a copy of `results/eval/r02/trajectories.npz` (no node used). All four checks passed; the model's error computed here equals R02's summary to within 4e-10 Å. Full output: `experiments/R05/breakdown.json`. Tested on the 112 starts in the 28 water test runs (same liquid as training, runs never used in training), main model (300 epochs), 512 fs, no corrections.

**1. Spread over atoms (hydrogens).** A few atoms carry much of the error, and this comes from the liquid, not from the model.

| Time | Root mean square | Median | 9 in 10 below | Root mean square over median |
|---|---|---|---|---|
| 16 fs | 0.0044 Å | 0.0036 Å | 0.0069 Å | 1.22 |
| 160 fs | 0.058 Å | 0.028 Å | 0.061 Å | 2.04 |
| 320 fs | 0.221 Å | 0.104 Å | 0.278 Å | 2.13 |
| 512 fs | 0.560 Å | 0.339 Å | 0.840 Å | 1.65 |

An even spread would give 1.13 in the last column. At 160 fs the worst 1 hydrogen in 20 carries 67% of the squared error (41% at 512 fs). The "turned at random" control gives 1.22, 1.73, 2.12, 1.64 in the last column, and "only the first mistake" is more uneven still (80% in the worst 1 in 20 at 160 fs).

**2. Position, hydrogens: mostly "turned".**

| Time | Total | Turned | Wrong place | Wrong shape |
|---|---|---|---|---|
| 16 fs | 0.0044 Å | 0.0038 Å | 0.0007 Å | 0.0022 Å |
| 160 fs | 0.058 Å | 0.051 Å | 0.026 Å | 0.008 Å |
| 320 fs | 0.221 Å | 0.179 Å | 0.129 Å | 0.021 Å |
| 512 fs | 0.560 Å | 0.380 Å | 0.430 Å | 0.046 Å |

The squares of the three parts add up to the square of the total to within 6% at every step. "Turned" is the largest part until 464 fs, then "wrong place" overtakes it. "Wrong shape" stays small and grows slowly for the whole 512 fs. After one step the bond-length error is 0.0014 Å, against a spread of bond lengths of 0.025 Å: the model predicts the bond vibration well. Compared with mistakes of the same size in random directions, the model's first mistake has more turning (0.0038 against 0.0030 Å) and less shape (0.0022 against 0.0030 Å). Size of the turn: root mean square 4.2 degrees at 160 fs (median 1.9), 33.8 degrees at 512 fs (median 19.8).

**3. Momentum difference by kind of motion** (0 K identical, about 600 K unrelated).

| Time | Whole-molecule movement | Turning | Vibration |
|---|---|---|---|
| 160 fs | 3 K | 9 K | 11 K |
| 320 fs | 45 K | 113 K | 79 K |
| 512 fs | 259 K | 443 K | 360 K |

Vibration is the largest part for the first 150 fs, then turning. By 512 fs the turning motion is about three quarters of the way to unrelated.

**4. Are the model's states ordinary?** By every structural measure, yes over 512 fs. Model minus truth, largest difference at any step: average bond length (0.9634 Å) 0.0004 Å; spread of bond lengths (0.0250 Å) 0.0004 Å; average angle (104.8 degrees) 0.12 degrees; spread of the angle (4.85 degrees) 0.07 degrees; nearest oxygen to oxygen (2.707 Å) 0.001 Å; nearest hydrogen to oxygen of another molecule (1.980 Å) 0.002 Å. The smallest such distances are the same as in the truth (2.555 Å and 1.585 Å): no molecules too close together.

Temperatures, model minus truth, averaged over 160 to 512 fs: whole-molecule movement -0.4 K, vibration +1.1 K, turning -3.3 K. For turning the interval excludes zero at 17 of the 32 steps (movement 4, vibration 1). So the model's turning motion is about 1 part in 100 colder than the truth; the other two match.

The total momentum of the box, zero in the truth, reaches 0.0051 per atom at 512 fs (a hydrogen's typical momentum is 0.28). The "turned at random" control reaches 0.0055, so this is what any mistake of this size does.

**5. One step.** Share of the true motion present in the model's output, and kinetic energy of that kind of motion over the true one (95% intervals):

| Kind | Share present | Kinetic energy, model over truth |
|---|---|---|
| Whole-molecule movement | 0.9998 (0.9996 to 1.0000) | 0.9999 (0.9995 to 1.0003) |
| Turning | 0.9992 (0.9987 to 0.9996) | 0.9991 (0.9983 to 1.0000) |
| Vibration | 0.9995 (0.9993 to 0.9998) | 0.9997 (0.9992 to 1.0001) |

For the "turned at random" control every number is within 0.0006 of 1. The model returns the turning motion slightly smaller than it is: about 1 part in 1,000 per step.

**Predictions:** 1 failed as written (the median is below half the root mean square from 224 to 352 fs only; later more atoms join and the ratio falls). 2 held, with the wrong reason: turning is the largest part of the first mistake and shape is small. 3 failed: the shape part is far smaller than predicted and never levels off. 4 failed: vibration matches the truth; turning is the kind that is colder, and all three are within 10 K. 5 held. 6 failed: vibration is at 0.9995, not below 0.99.

**The sentence tested:** "The model's drifted state is still an ordinary arrangement of liquid water" holds over 512 fs for the arrangement, the bonds and two of the three temperatures. The one consistent difference is small: turning motion comes out of each step at 0.9992 of its true size, and the turning temperature is about 3 K low from 160 fs on.

## Assumptions check
- One model, one seed, 512 fs. Nothing here says what happens later. A loss of 1 part in 1,000 of the turning energy per step would be large over 1,250 steps (20 ps) if nothing replaced it; the liquid moves energy between kinds of motion, so this has to be measured (R07), not extrapolated.
- The momentum difference in part 3 uses the true molecule to decide what is turning and what is vibration. Once molecules are turned by tens of degrees (after about 400 fs) the three kinds are mixed in that table. Part 4 does not have this problem.
- The medians and percentiles are pooled over all atoms and starts and have no interval.
- At step 0 the file reports a meaningless value for "three squares over total square" (0 divided by 0); it is not used.

## Next
R06 (the first mistake at several sizes) and R07 (rollouts of up to 20 ps, watching the turning temperature, total energy and the one-step mistake) wait for Lauren's written permission. The same breakdown for the organic molecules (R04's saved file) is not done yet.
