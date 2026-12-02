# R11: the published FlashMD models at every step length, on our organic test

Status: prepared, not yet run (2 Dec 2026). Lauren, 2 Dec 2026: "okay can we train different step sizes and also look at different published models". The code is reviewed by an independent agent before it runs. It could not be run on 2 Dec because the link to Lauren's computer was down.

**Why this exists:** R10 put the published 8 fs model through our organic test with its corrections switched off. It left the true path, lost energy and changed the spin of the molecule, all more strongly than our own model. This card asks how those behaviours depend on the length of the step. The authors publish the same kind of model for six step lengths, so no training is needed.

**Question:** with no corrections, how do the distance from the true path, the total energy, the total momentum, the spin and the bonds change when the published model's step goes from 1 fs to 64 fs?

**Models:** the files flashmd_1fs.pt, flashmd_4fs.pt, flashmd_8fs.pt, flashmd_16fs.pt, flashmd_32fs.pt and flashmd_64fs.pt from the authors' repository lab-cosmo/flashmd. This is the family that comes with version 0.1.2 of their software. It was made with PET-MAD, the force field that also made our organic data, so the exact trajectory we already have is the right reference for all six. The 8 fs file is the one R10 used. The 8 fs model was trained on all 42 of our test molecules (notes/decisions.md, 30 Oct). I expect the same for the other five (the paper describes one set of 10,000 starting structures for all step lengths) but have not checked it.

**Not in this card:** the authors' newer models (version 0.3.0 of their software, September 2026: steps of 1 to 128 fs made with a different force field, and two "symplectic" models at 2 and 16 fs). They need a second software environment and new exact reference runs with their force field. Proposed as a later card.

**Data:** the 126 starts of R04: 63 on 21 molecules our model was trained on and 63 on 21 molecules our model never saw. Single molecules of 4 to 80 atoms. The exact trajectory is saved every 8 fs for 192 fs.

**How each model is run and compared.** No correction of any kind: no energy rescaling, no thermostat, no random rotation. Each step is taken by the authors' own integrator class. A model is compared with the exact trajectory only at times that both have.

| Step of the model | Model steps in 192 fs | Compared with the truth every | Compared times after the start |
|---|---|---|---|
| 1 fs | 192 | 8 fs | 24 |
| 4 fs | 48 | 8 fs | 24 |
| 8 fs | 24 | 8 fs | 24 |
| 16 fs | 12 | 16 fs | 12 |
| 32 fs | 6 | 32 fs | 6 |
| 64 fs | 3 | 64 fs | 3 |

All six can be read at 64, 128 and 192 fs.

## What is measured

The direct measures of R10, each on its own, at every compared time: distance from the true position (Å, hydrogens and carbons), total energy per atom as a temperature (K), temperature (K), speed of the molecule as a whole (Å per ps), change in spin (degrees per ps), bond lengths against the true ones (Å).

## Predictions (Claude's, written before the run)

For reference, the 8 fs model in R10 at 192 fs: hydrogens 0.61 Å (seen) and 0.47 Å (unseen) from the true position; total energy −212 K and −284 K per atom; spin changed by 51 and 52 degrees per ps; mistake after one step 0.017 and 0.015 Å for hydrogens.

1. After 8 fs, eight steps of the 1 fs model leave hydrogens closer to the true position than one step of the 8 fs model (below 0.015 Å in both groups): 65%.
2. At 192 fs the 64 fs model's hydrogens are further from the true position than the 8 fs model's, in both groups: 70%.
3. At 192 fs the 1 fs model's hydrogens are closer to the true position than the 8 fs model's, in both groups: 60%.
4. All six models lose total energy: more than 10 K per atom below the start at 192 fs, in both groups: 55%.
5. The 1 fs model loses less total energy by 192 fs than the 8 fs model, in both groups: 65%.
6. All six keep the molecule as a whole at rest (below 0.001 Å per ps at 192 fs): 90%. They share the design that removes this motion inside the model.
7. All six change the spin by more than the exact trajectory does (above 4.4 degrees per ps for the middle start at 192 fs): 80%.
8. With the 32 fs or the 64 fs model at least one rollout has a bond at twice its starting length within 192 fs: 60%.

## Checks of the code

1. to 5. The checks of R10 (size of the first mistake, the same state stepped twice, masses, saved file read back, built-in tests), for every model. Check 1 can fail for a long step without a fault in the wiring; this is reported and does not stop the measures.
6. Each model file's own step length, read from the file, equals the step length it is run with. Each file's sha256 is recorded.
7. The 8 fs run uses the file R10 used (same sha256) and has to reproduce R10: distances from the true position within 0.01 Å at every step.
8. Built-in tests of the new bookkeeping: which saved times are compared for each step length, that the truth is taken at those times, and that several model steps between two compared times are counted correctly.
9. The exact trajectory keeps its total energy (as in R08 and R10: 0.43 K for the typical start, 3.7 K for the worst).

**Cost:** five model files of 50 MB fetched to the cache on torrnode7. Rollouts on one graphics card of torrnode7, about 15 minutes. Total energy on torrnode15 with PET-MAD in worker processes, about 20 minutes.

## Result

Not yet run.
