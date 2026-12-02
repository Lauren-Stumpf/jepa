# R09: the organic model rolled out for 5 ps

Status: approved to run by Lauren, 1 Dec 2026 (to the sentence "For organic a longer rollout is a new run of about 30 minutes, which needs your yes": "yes"). Code reviewed by an independent agent before it runs.

**Why this exists:** R08 found that over 192 fs the organic model's molecules get colder than the true ones (36 K on molecules seen in training) and gain total momentum, while mistakes of the same size with no repeatable part make a molecule hotter. Lauren: "do you think we could roll these graphs out for longer". This card follows the same molecules for 5 ps (625 steps of 8 fs) with no corrections.

**Model and data:** flashmd_organic8_scratch (8 fs steps, 100 epochs, all 84,000 frames). The 126 starts of R04: 63 on 21 molecules seen in training (new states of them) and 63 on 21 molecules never seen. The reference potential is PET-MAD 1.0.0, which made the data. No correction of any kind.

## What is recorded

At every step, for the model's state of each molecule:
- **Total energy** (energy of motion plus PET-MAD's energy of the arrangement). Exact dynamics keeps it constant.
- **Temperature** (energy of motion per atom).
- **Total momentum**, as the speed of the whole molecule. Exact dynamics keeps it constant.
- **Bonds:** each bond's length divided by its length at the start (average, longest, shortest), and the smallest distance between any two atoms. The bonds are those found in R08 from the true trajectory.

At measured steps (every step for the first 32, then 2 steps in every 16), one exact 8 fs step from the model's own state, giving the model's mistake there: its size for hydrogens and for heavier atoms, how alike it is to the mistakes 1, 2 and 3 steps earlier, and the share of the true momentum and of the true displacement present in the model's step.

**Breaking:** a molecule stops being followed when the model returns a value that is not a number, when PET-MAD has no energy for the state, when a bond is more than twice its starting length, or when two atoms are closer than 0.5 Å. The step and the reason are recorded. The time at which a bond first exceeds 1.5 times its starting length is recorded separately (the true trajectories of R04 never exceed 1.3 times).

There is no true trajectory of 5 ps to compare with (it would take over an hour). Total energy and total momentum need none: they should not change at all. For temperature the reference is the true temperature over the first 192 fs.

## Predictions (Claude's, written before the run)

1. The cooling continues: at 1 ps the seen molecules are more than 60 K colder than at the start, and their total energy is lower too (more than 30 K per atom in units of energy per atom divided by 1.5 kB): 60%.
2. The one-step mistake for hydrogens stays within 25% of its starting size during the first 1 ps on the seen molecules: 60%.
3. Fewer than half of the 126 molecules are still followed at 5 ps: 50%.
4. Unseen molecules stop earlier than seen ones (median stopping time): 60%.
5. How alike successive mistakes are, for heavier atoms' positions over the first 32 steps: between 0.04 and 0.15 on average. 60%. (The gap between the model and control 1 in R04 corresponds to about 0.08.)

## Checks of the code
1. The model's first step equals the first step saved by R04.
2. One exact step from each start equals the saved truth at step 1.

**Cost:** about 40 minutes on node 15: one graphics card for the model, seven for the 21 processes that run PET-MAD.

## Result

Run on 1 Dec 2026, torrnode15, 29 minutes. Both checks of the code passed (first model step against R04: 2e-9 Å; one exact step against the saved truth: 2e-7 Å). Tested on 126 starts: 63 on 21 molecules the model was trained on (states not in training) and 63 on 21 molecules it never saw. Energies are per atom, divided by 1.5 kB, in kelvin.

**Each rollout either drains or runs away; there is no steady loss as in water.** Energy change at 5 ps (a stopped rollout keeps its last value):

| | 1 in 10 are below | 1 in 4 are below | Middle rollout | 1 in 4 are above | 1 in 10 are above |
|---|---|---|---|---|---|
| Seen molecules | −1,286 K | −870 K | −326 K | +12 K | +447 K |
| Unseen molecules | −779 K | −561 K | +10 K | +1,277 K | +4,043 K |

- Seen: 44 rollouts lose more than 50 K, 15 gain more than 50 K, 4 stay within 50 K. Unseen: 29 lose, 30 gain, 4 within.
- Temperature of the middle rollout: seen 780 K → 585 K; unseen 804 K → 971 K. Coldest rollout at 5 ps: 123 K. Hottest: about 5,900 K.
- The three starts of one molecule often go the same way: all three lose or all three gain in 13 of 21 seen molecules and 12 of 21 unseen ones.
- The rollouts that lose more than 500 K started hot (middle start 1,190 K). Those that gain more than 500 K started near 580 K and end near 2,400 K.
- Averages hide this: the average over all followed starts is −38 K at 0.2 ps, −125 K at 1.2 ps and +24 K at 5 ps, because a few runaway rollouts outweigh the many that drain.

**Broken molecules.** 8 of 126 rollouts were stopped because a bond reached twice its starting length: 2 on one seen molecule (9257, at 2.3 and 3.8 ps) and 6 on three unseen molecules (8824 at 0.14 and 0.63 ps; 7905 at 2.8, 3.3 and 3.4 ps; 4824 at 4.8 ps). Four had heated by 5,700 to 13,300 K per atom first (7905 and 4824). Four broke without heating (8824 early; 9257 after losing energy). No rollout was stopped for any other reason.

**The whole molecule starts to travel and its spin changes.** Speed of the molecule as a whole at 5 ps, middle rollout: 3.5 Å per ps (seen), 5.6 Å per ps (unseen); the fastest 30 Å per ps. Exact dynamics keeps it at 0. Spin of the molecule as a whole (from its angular momentum and its shape; measure of eval/breakdown_organic.py as corrected on 1 Dec after review, recomputed on 2 Dec): about 90 degrees per ps at the start for the middle start; changed by 110 (seen) and 167 (unseen) degrees per ps at 5 ps. Over the first 192 fs (R04's saved rollouts) the model changes the spin by 10 (seen) and 16 (unseen) degrees per ps and the exact dynamics by about 4. An isolated molecule keeps its spin exactly only under forces that do not depend on which way it is turned; PET-MAD is not built to be exactly so and the molecule sits in a periodic box, so a small change in the exact trajectory is possible. For 5 of the 126 starts (long thin molecules) the measure counts end-over-end turning only.

**The one-step mistake grows only in the rollouts that run away.** Hydrogens, first 0.2 ps → last 0.5 ps: rollouts that gained more than 500 K: 0.0105 → 0.0132 Å; rollouts within 500 K: 0.0049 → 0.0051 Å; rollouts that lost more than 500 K: 0.0087 → 0.0056 Å.

**Successive mistakes are much more alike than in water.** Positions, first 32 steps, one step apart (0 unrelated, 1 identical): hydrogens 0.39 (seen) and 0.49 (unseen); heavier atoms 0.41 and 0.61. Water (R07): 0.15.

**Predictions scored.**
1. Seen molecules more than 60 K colder and more than 30 K per atom lower in energy at 1 ps: held (pooled temperature 750 → 645 K; energy −202 K).
2. One-step hydrogen mistake within 25% of its start over the first 1 ps, seen: held (0.0071 → 0.0064 Å).
3. Fewer than half still followed at 5 ps: **failed** (118 of 126).
4. Unseen molecules stop earlier than seen ones: held for those that stopped (6 unseen, first at 0.14 ps; 2 seen, first at 2.3 ps). Most never stopped, so the median stopping time is not defined.
5. Heavier-atom mistakes alike by 0.04 to 0.15: **failed** (0.41 and 0.61; far more alike than I expected).

**What I got wrong.** I expected a steady cooling as in water, ending in broken molecules. Instead the direction depends on the molecule and on how hot the start is, and most rollouts survive 5 ps while being far from the right energy.

**Not answered here:** what decides whether a rollout drains or runs away; why two starts of molecule 8824 break within 0.7 ps without heating; an exact 5 ps reference for the spin.
