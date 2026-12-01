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
3. The energy of the start equals the energy computed for the same state in the energy part of R08.

**Cost:** about 40 minutes on node 15: one graphics card for the model, seven for the 21 processes that run PET-MAD.

## Result
(to be filled in)
