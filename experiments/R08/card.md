# R08: three simple signals in the saved rollouts (water and organic molecules)

Status: analysis running (1 Dec 2026). Asked for by Lauren, 1 Dec 2026 ("yep agreed can you get these as graphs for organic and water"). Nothing new is run on the nodes: this card only reads the rollouts saved by R02 (water) and R04 (organic molecules). The analysis code is reviewed by an independent agent before it is run on the real files. (R06 and R07 are reserved for two runs that wait for Lauren's permission.)

**Why this exists:** R05 split the water error in several ways at once, and three of its four graphs were hard to read. This card keeps to three plain signals, each as one graph, for both data sets:

1. **Averages with a direction.** Is the model's system hotter or colder than the true one, and are its bonds longer or shorter? A mistake that always pushes the same way appears here first.
2. **A quantity that exact dynamics keeps constant.** Total momentum. Any change is caused by the model alone. (Total energy is the other one; it needs the force field and therefore a run on a node, which waits for permission.)
3. **Which atoms carry the error.** Of every 100 atoms, how many are close to the truth and how many are far from it.

**Models and data:**
- Water: `results/eval/r02/trajectories.npz`. Main model (flashmd_water16_scratch, 16 fs steps, 300 epochs, one seed), 32 steps (512 fs), no corrections, 112 starts in the 28 test runs (same liquid as training; runs never used in training).
- Organic molecules: `results/eval/r04/trajectories.npz`. Model flashmd_organic8_scratch (8 fs steps, 100 epochs, all 84,000 frames), 24 steps (192 fs), no corrections. 63 starts on 21 molecules seen in training (new states of them: each start is a stored frame followed by 50 fs of exact dynamics) and 63 starts on 21 molecules never seen.

## How each signal is measured

Everything compares the model's rollout at a step with the exact trajectory ("truth") from the same start at the same step.

- **Temperature (K):** the average kinetic energy per atom, written as a temperature, of the model's state minus that of the true state. Water: all atoms of the box. Organic: all atoms of all molecules of the group, so molecules with many atoms count for more (the same holds for the bond average and the bins). This includes the travelling and turning of a whole molecule, so it is not exactly the temperature a thermometer would define, but it is the same measure for the model and the truth.
- **Bond length (Å):** the model's bond length minus the true one, averaged over all bonds. Water: the O-H bonds. Organic: a bond is a pair of atoms whose true distance, averaged over the saved trajectory, is below 1.3 times the sum of their covalent radii (H 0.31, C 0.76, N 0.71, O 0.66 Å).
- **Total momentum, as a speed (Å per picosecond):** the size of the total momentum the model has added, divided by the total mass. Water: the whole box of 64 molecules (its true total momentum is zero). Organic: the whole molecule. For scale: a single water molecule at 300 K travels at about 6 Å per picosecond.
- **Which atoms:** the distance of every atom from its true position. Reported as the number of atoms out of 100 in each of six bins (below 0.025 Å, 0.025 to 0.05, 0.05 to 0.1, 0.1 to 0.2, 0.2 to 0.4, 0.4 Å or more), and as the root mean square for each molecule separately (organic).

Uncertainty: for temperature, bond length and speed, a 95% interval from resampling the 28 runs (water) or the 21 molecules of a group (organic). The bins and the per-molecule values have no interval.

## Predictions (Claude's, written before the organic analysis was run)

The water numbers are largely known from R05 (hydrogen and oxygen temperatures within about 5 K of the truth, bonds within 0.0004 Å, total momentum 0.0051 per atom at 512 fs), so the predictions are about the organic molecules.

1. The model's organic molecules are colder than the true ones by more than 5 K at 192 fs, in both groups: 55%. Reason: in water the model returned one kind of motion slightly too small.
2. The average bond length of the model's organic molecules stays within 0.002 Å of the truth at all times for the seen molecules: 65%.
3. The speed the model gives a whole organic molecule is below 1 Å per picosecond at 192 fs in both groups: 60%.
4. At 160 fs the median hydrogen error is below 0.6 times the root mean square in both organic groups (the error is as uneven as in water): 65%.
5. In the unseen group, 3 of the 21 molecules carry more than half of the squared hydrogen error at 160 fs: 50%. This is the open point of R04 ("a few starts dominate").

## Checks of the code

Printed with PASS or FAIL:
1. Built-in tests on made-up molecules (water script as in R05, plus: the bins, the temperature of all atoms, the speed of the box; organic script: bonds of methane and of a C-O-H fragment are found correctly, momenta scaled by 1.1 give 1.21 times the temperature, a bond stretched by 0.06 Å is reported as such and only in its own class, a molecule given 2 Å per picosecond is reported at 2 Å per picosecond, padding and the second copy of a chain are not read).
2. Organic file: every atom has at least one bond, no bond joins two hydrogens, no true bond is ever longer than 2.6 Å.
3. Organic file: the true trajectory keeps its total momentum (change of the whole-molecule speed below 0.01 Å per picosecond).
4. Water file: the four checks of R05.

## Result
(to be filled in)
