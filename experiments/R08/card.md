# R08: three simple signals in the saved rollouts (water and organic molecules)

Status: done for temperature, bond length, total momentum and which atoms (analysis run 1 Dec 2026). Total energy is not done: it needs a run on a node. Asked for by Lauren, 1 Dec 2026 ("yep agreed can you get these as graphs for organic and water"). Nothing new is run on the nodes: this card only reads the rollouts saved by R02 (water) and R04 (organic molecules). The analysis code is reviewed by an independent agent before it is run on the real files. (R06 and R07 are reserved for two runs that wait for Lauren's permission.)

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

## Total energy (added 1 Dec 2026, approved by Lauren: "yes run those")

The second conserved quantity. For every saved state of the truth, the model's rollout and the controls, the potential energy is computed with the force field that made the data (q-TIP4P/f for water; PET-MAD 1.0.0 for the organic molecules) and added to the energy of motion. Reported as chain minus truth, per atom, divided by 1.5 kB so that it reads in kelvin: in these units the kinetic part is the temperature difference of signal 1. If the total falls together with the kinetic part, energy is lost. If the total stays at zero while the kinetic part falls, energy has moved from motion into the arrangement of the atoms.

Check: the truth must keep its total energy (largest change from the start below 0.5 K per atom). This is also the answer to "how far can the truth be trusted as exact dynamics of its potential".

Predictions (Claude's, before the run): (1) the truth keeps its energy within 0.2 K per atom in both data sets: 75%. (2) For the organic seen molecules the model's total energy at 192 fs is lower than the truth's by more than 20 K per atom: 60% (energy is lost, not moved). (3) For water the model's total energy stays within 2 K per atom of the truth over 512 fs: 70%.

Result (run 1 Dec 2026; code reviewed twice, no blocking problems; results/eval/r08/energy_water.json and energy_organic.json):

| | The truth's own total energy | Model at the end, minus truth (95% interval) | Control 1 at the end | Control 2 at the end |
|---|---|---|---|---|
| Water, 512 fs | average change below 0.01 K; worst start 0.25 K | -3.3 K (-4.4 to -2.2) | +18.5 K | +35.9 K |
| Organic, seen molecules, 192 fs | typical start 0.43 K, worst 3.7 K | -47.1 K (-62.8 to -35.9) | +61.6 K | +84.4 K |
| Organic, unseen molecules, 192 fs | (same check, all starts) | -29.0 K (-48.2 to -11.1) | +113.6 K | +116.8 K |

All values are per atom, in units of energy per atom divided by 1.5 kB.

- The model loses total energy steadily in both data sets: about 0.1 K per atom per 16 fs step in water and about 2 K per atom per 8 fs step in the organic seen molecules (20 times more per step; about 40 times more per unit of time). In the organic molecules both the kinetic part (-36 K) and the potential part (-12 K) are below the truth at 192 fs, so the energy is lost, not moved into the arrangement.
- Mistakes of the same size with no repeatable part add energy (both controls, both data sets). The model ends below zero all the same, so its repeatable part removes more energy than the size of its mistakes adds.
- "Only the first mistake, then exact" stays flat after the first step (water -0.18 K; organic +1.9 K on seen and +1.4 K on unseen molecules), as it must: exact steps keep the energy.
- A point to follow up in R09: in the organic molecules the model's first step from a true state adds energy (+1.9 K) while the later steps, from its own states, remove about 2 K each.
- Check on the truth: passed for water (limit 0.5 K). Failed against the same limit for the organic molecules: 61 of the 126 starts change by more than 0.5 K at some step and 27 by more than 1 K. The limit was set without knowing the size for hot molecules (770 K, 0.25 fs steps); the wandering is 100 times smaller than the effect measured, and the pooled total of "only the first mistake" stays constant to 0.1 K.

Predictions: 1 failed (the worst water start changes by 0.25 K, the worst organic start by 3.7 K). 2 held (-47 K). 3 failed (-3.3 K at 512 fs).

## Review
First review (independent agent, 1 Dec 2026): no blocking problems; four suggestions (the built-in test did not check the absolute temperature; the number of atoms behind each per-molecule value was not written; a chain missing from the file was dropped without a message; each chain was read from the file twice). All applied. Second review: no blocking problems; the two versions give identical numbers; the built-in test now catches a doubled temperature.

## Result
Run 1 Dec 2026 on copies of the two saved files (no node used). All checks passed. Full outputs: `experiments/R08/water.json` and `experiments/R08/organic.json`.

**1. Averages with a direction.**

Temperature, model minus truth:

| | True temperature | At 96 fs | At 192 fs (95% interval) | Later |
|---|---|---|---|---|
| Water, whole box | 300 K | -0.4 K | -0.5 K (-1.1 to +0.2) | between -3.9 and +0.8 K up to 512 fs |
| Organic, seen molecules | about 750 K | -10.9 K | -35.6 K (-55 to -17) | not run further |
| Organic, unseen molecules | about 790 K | -7.2 K | -10.0 K (-23 to +7) | not run further |

- Water is within 1 K of the truth for the first 192 fs and about 1 K low on average afterwards (the interval excludes zero at 12 of the 32 steps).
- The organic model's molecules get colder: on seen molecules by about 21 K on average over the last 100 fs (the interval excludes zero at 14 of 24 steps). On unseen molecules the average is -14 K with intervals that mostly include zero.
- The controls go the other way. With the model's own mistakes kept or reversed at random the seen molecules are 21 K hotter than the truth at 192 fs; with mistakes turned at random, 46 K hotter. Mistakes with no consistent direction add energy. The model's rollout loses energy, so its momentum mistakes have a consistent direction: towards smaller momenta.

Bond length, model minus truth: water within 0.0004 Å at every step. Organic: all bonds within 0.001 Å, bonds to a hydrogen within 0.002 Å, with intervals that include zero at nearly every step. Bonds are neither longer nor shorter.

**2. Total momentum, as the speed the model gives the whole system.** The truth keeps its total momentum (largest change 0.0000015 Å per picosecond).

| | At 96 fs | At 192 fs (95% interval) |
|---|---|---|
| Water, whole box of 64 molecules | 0.027 | 0.044 (0.084 at 512 fs) |
| Organic, seen molecules | 0.25 | 0.43 (0.36 to 0.52) |
| Organic, unseen molecules | 0.36 | 0.65 (0.53 to 0.79) |
| Organic, seen, control with mistakes kept or reversed at random | 0.18 | 0.24 |

In Å per picosecond. For scale, a whole molecule of this size travels at roughly 3 to 4 Å per picosecond at this temperature, and a single water molecule at about 6. The model's line grows steadily and is above the control from 32 fs on: the pushes on the whole molecule point the same way step after step.

**3. Which atoms.** Of every 100 hydrogens at 160 fs, the number at each distance from the truth:

| Distance | Water | Organic, seen | Organic, unseen |
|---|---|---|---|
| under 0.025 Å | 42 | 5 | 2 |
| 0.025 to 0.05 Å | 43 | 16 | 14 |
| 0.05 to 0.1 Å | 12 | 33 | 31 |
| 0.1 to 0.2 Å | 2.5 | 29 | 31 |
| 0.2 to 0.4 Å | 0.6 | 13 | 15 |
| 0.4 Å or more | 0.2 | 4 | 8 |

- Water: 84 of 100 hydrogens are within 0.05 Å. The average (0.058 Å) is set by the 3 in 100 that are beyond 0.1 Å.
- Organic: the errors are larger and wider spread. Median 0.092 Å against a root mean square of 0.229 Å (seen), 0.105 against 0.229 Å (unseen).
- Organic, by molecule: the hydrogen error at 160 fs ranges from 0.07 to 0.46 Å between the seen molecules (median molecule 0.17 Å) and from 0.08 to 0.39 Å between the unseen ones (median 0.21 Å). The three worst molecules carry 54% of the squared error in the seen group and 44% in the unseen group.

**Predictions:** 1 held for the seen molecules (-36 K); for the unseen ones the value is -10 K but the interval includes zero. 2 held (largest difference 0.0009 Å). 3 held (0.43 and 0.65). 4 held (0.40 and 0.46). 5 failed (44%, and it is the seen group where three molecules carry more than half).

## Assumptions check
- "Temperature" here is kinetic energy per atom pooled over a group, so large molecules count for more.
- 192 fs for the organic molecules and 512 fs for water. Whether the cooling and the drift continue at the same rate is not known; that is the purpose of R07.
- The bins, medians and per-molecule values have no interval.
- The second conserved quantity, total energy, is missing. It needs the force field of each data set.

## Next
With Lauren's permission: total energy of the saved rollouts (a short run on a node for each data set), R06 and R07. Which molecules are the worst ones, and what they have in common, has not been looked at.
