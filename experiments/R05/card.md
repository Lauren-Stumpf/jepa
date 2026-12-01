# R05: what is the error of the water rollout made of?

Status: analysis running (1 Dec 2026). Asked for by Lauren, 1 Dec 2026 ("lets break the position errors down and also look at the momentum errors", and "can we test this" about the sentence quoted below). Nothing new is run on the nodes: this card only reads the rollouts that R02 saved. The analysis code is reviewed by an independent agent before it is run on the real file.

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
First review (independent agent, 1 Dec 2026): one blocking problem (the "only the first mistake" rollout is saved as undefined at step 0, which stopped the script) and three points to improve (the first-step number could be moved by a wrong position alone; it could not tell a smaller motion from a wrongly timed one; the built-in test missed several kinds of mistake). All fixed; second review before the run on the real file.

## Result
(to be filled in)
