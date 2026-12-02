# R11: the published FlashMD models at every step length, on our organic test

Status: prepared, not yet run (2 Dec 2026). Lauren, 2 Dec 2026: "okay can we train different step sizes and also look at different published models". It could not be run on 2 Dec because the link to Lauren's computer was down; she is asked for a written yes to the run with the costs below.

Code review.
- First independent review (2 Dec): nothing blocking, four things to fix, all fixed. A rollout that returned a value that is not a number in the middle of several short steps kept being stepped; a failed check 1 was accepted for every step length instead of only for the long ones; one failing step length stopped all the later ones; the total-energy stage started its worker processes six times and recomputed our own model's energy. Its smaller suggestions are also in (the model files are fetched at one fixed version and each is compared with its expected sha256; the comparison with R10 can no longer pass without comparing anything; the longest bond of every rollout is now computed).
- Second independent review (2 Dec, of the fixes and, for the first time, of eval/direct_measures_organic.py): nothing blocks the three stages of R11, and in its dry runs the R11 code gave the right numbers. It found:
  - One wrong number in the part of eval/direct_measures_organic.py that R11 does not use: the speed of the whole molecule in the exact trajectories was 104 times too large (divided by a unit factor instead of multiplied). The scratch script of 2 Dec had the same mistake, so the "largest speed 0.0002 Å per ps" given to Lauren that day is really about 0.000002 Å per ps. The conclusion is unchanged (the true data is at rest) and neither report quotes the number. Fixed, with a test that uses a molecule of known speed.
  - After a failure of the total-energy program, a second attempt computed nothing until folders were removed by hand. Fixed: a step length is skipped only when its result exists; each attempt has its own time stamp; a result is written under a temporary name and renamed; one failing file no longer loses the files after it.
  - An 8 fs rollout with a start that was not followed to the end skipped the comparison with R10 and let the other models run. Fixed: it stops the stage (R10 had no such start).
  - In eval/direct_measures_organic.py (not used by R11): the temperature at 5 ps included the travel of the whole molecule (a few tens of kelvin), now given with and without it; one reference value for very fast hydrogens was used for sets of molecules of different sizes, now one per set and window; the last saved state was in no window; the sets of rollouts overlapped. All fixed, with tests. These touch three graphs of the report "Failure modes of our FlashMD rollouts" that are marked "not yet reviewed"; they are recomputed with this script when the link to the cluster is back.
  - Its optional suggestion is also in: the potential energy of a state that was already computed in the same call is not computed again (the exact trajectory is the same in all six files). The dry-run results are identical with and without this.
- Third independent review (2 Dec, of the second review's fixes): nothing blocks the three stages of R11 and nothing blocks the command of eval/direct_measures_organic.py that reads R04 and R09. It confirmed the second review's points as fixed, most of them by test and some by reading, with two exceptions that it listed as minor: the built-in tests of eval/direct_measures_organic.py still had gaps, and one item of no practical weight was left as it is. In its dry runs the new code gave the same numbers as before, byte for byte, with and without the reuse of energies. It found two things to fix in the total-energy stage, neither of which can give a wrong number:
  - A result that could not be copied to its final place (for example on a full disk) was not counted as missing. Fixed: it is reported and the stage ends with exit code 4.
  - Finished results that an attempt had not yet copied (the copies are made at the end) were computed again by the next attempt. Fixed: the next attempt takes them and computes only the rest.
  - Its smaller points are also in: the total-energy program ends with exit code 3, not 1, when it fails before its first file; eval/direct_measures_organic.py writes its output under a temporary name and renames it, stops with a message if a start of the exact trajectories is not at rest, and has built-in tests for the twelve gaps the review listed (43 of 45 deliberate mistakes are now noticed: 41 of 43 in eval/direct_measures_organic.py and 2 of 2 in eval/published_rollout_organic.py; the two that are not are masks that the review confirmed change nothing on files laid out like the real ones).
- Fourth independent review (2 Dec, of the third review's fixes only, commit d7e73d9): nothing blocking and nothing that should be fixed. Both fixes behaved as documented in every case it built (a failing copy in five ways; finished results not copied in twelve ways, including the whole stage stopped from outside), the dry-run numbers are unchanged, and no earlier result was changed or lost. It corrected two statements of this card (done) and listed small points. The code is left exactly as it was reviewed, so the code that runs is the code that passed. The small points that stay in the code, none of which affects the documented commands or can give a wrong number:
  - The line that looks for a finished result of an earlier attempt relies on a shell option (nullglob) being off, as it is when the script is started with "bash scripts/run_r11.sh".
  - A damaged file under the name of a finished result (possible only after a power loss or an edit by hand) would make the total-energy stage end with exit code 1 at every attempt until it is moved away.
  - To compute a step length again on purpose, its energy.json and the results in its attempt folders (energy_workers_<stamp>/energy_organic.json) both have to be moved away; otherwise the old result is taken back.
  - Two total-energy stages must not run at the same time (the fixed tmux session name prevents it).
  - If the total-energy program cannot even be loaded it ends with exit code 1, not 3; the stage still reports the results as missing.
  - In eval/direct_measures_organic.py (not used by R11): a file with only one of the two groups of molecules, or a rollout file read while it is still being written, is not handled with a clear message; the real R04 and R09 files have both groups and are finished. Three new checks have no built-in test of their own.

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

1. After 8 fs, eight steps of the 1 fs model leave hydrogens closer to the true position than one step of the 8 fs model did in R10 (below 0.0169 Å on the seen molecules and below 0.0152 Å on the unseen ones): 65%.
2. At 192 fs the 64 fs model's hydrogens are further from the true position than the 8 fs model's, in both groups: 70%.
3. At 192 fs the 1 fs model's hydrogens are closer to the true position than the 8 fs model's, in both groups: 60%.
4. All six models lose total energy: more than 10 K per atom below the start at 192 fs, in both groups: 55%.
5. The 1 fs model loses less total energy by 192 fs than the 8 fs model, in both groups: 65%.
6. All six keep the molecule as a whole at rest (below 0.001 Å per ps at 192 fs): 90%. They share the design that removes this motion inside the model.
7. All six change the spin by more than the exact trajectory does (above 4.4 degrees per ps for the middle start at 192 fs): 80%.
8. With the 32 fs or the 64 fs model at least one rollout has a bond at twice its starting length at one of the compared times: 60%. (A long step is looked at only at its own steps: 6 times for 32 fs, 3 times for 64 fs. The longest bond of every rollout is written to bonds.json by eval/direct_measures_organic.py. A rollout that returns a value that is not a number has no longest bond and is counted separately; if that happens at 32 or 64 fs it is reported next to this prediction.)

## Checks of the code

1. to 5. The checks of R10 (size of the first mistake, the same state stepped twice, masses, saved file read back, built-in tests), for every model. Check 1 compares the state at the first compared time with how far the molecule moved by then (after 8 model steps for the 1 fs model, after one step of 64 fs for the 64 fs model). For a step longer than 8 fs it can fail without a fault in the wiring; this is reported and does not stop the measures. For 1, 4 and 8 fs a failure stops the run: there it would point at a fault, for example a wrong number of model steps between two compared times.
6. Each model file's own step length, read from the file, equals the step length it is run with. Each file has to have the sha256 recorded in scripts/run_r11.sh (the authors' repository at its version of 27 May 2026).
7. The 8 fs run uses the file R10 used (same sha256) and has to reproduce R10: every start followed to the end, as in R10, and all 150 distances from the true position (2 groups, 3 classes of atom, 25 times) within 0.01 Å.
8. Built-in tests of the new bookkeeping: which saved times are compared for each step length, that the truth, its momenta and the copied chains are taken at those times, that several model steps between two compared times are counted correctly, and that no model step is taken on a state that is not a number.
9. The exact trajectory keeps its total energy (as in R08 and R10: 0.43 K for the typical start, 3.7 K for the worst). In the files of the 16, 32 and 64 fs models this is looked at on fewer times. The program's own limit for this check is 0.5 K for the worst start, which the real data did not meet in R08 and R10. So the total-energy stage is expected to end with exit code 5 ("every result written, the exact trajectory's own check above its limit"); this is not a failure of the run. Exit code 4 means a result is missing.
10. After the run: the number of bonds found by the analysis is compared across the six files. Bonds are found from the times each file holds, so a pair close to the limit could count in one file and not in another. (bonds.json finds its bonds at the first time only, so it uses the same bonds in all six files.)
11. After the run, three free checks of the new code on real data. The numbers "evaluated now" in the total-energy log have to add up to 14,868 if all six step lengths went through one attempt. The 8 fs bonds.json against R10's card (published model: start 59 at 2.2 times its starting length; our model: start 120 at 2.5 times). The 8 fs total energy of the published model against results/eval/r10/energy.json (the same states: the numbers have to agree).

**What stops what.** A failed check of the bookkeeping, a failed check 1 at 1, 4 or 8 fs, or an 8 fs result that does not reproduce R10 (different distances, or a start not followed to the end) stops the rollout stage at once. So does a failure of the measures program, or of the longest-bonds program for a step length in which every start was followed. For a step length other than 8 fs, a rollout in which a start returns a value that is not a number is reported and gets no measures and no energy; the longest bonds of its other starts are still computed and the other step lengths are still run. In the total-energy stage a step length that already has its result is left as it is, and a finished result that an earlier attempt did not copy is taken, so the stage can be run again after a failure and computes only the step lengths that are missing. (Each attempt that computes anything evaluates the exact trajectory of its files once more: 504 to 3,150 states.)

**Cost:**
- Five model files of 50 MB each fetched to the cache on torrnode7.
- Rollouts on one graphics card of torrnode7: about 15 minutes (R10's 24 steps for 126 starts took 63 seconds; the 1 fs model takes 8 times as many steps).
- Total energy on torrnode15, all 8 cards, with PET-MAD in worker processes that are started once: 14,868 evaluations of PET-MAD against R10's 9,450 (the exact trajectory once, 3,150 states; then the 93 compared times after the start of the six published rollouts, 126 starts each). My estimate is 10 to 25 minutes. R10's measured time is in its log on the cluster, which I could not read while the link was down; I will check it before the run and say so if the estimate is wrong.

## Result

Not yet run.
