# R11: the published FlashMD models at every step length, on our organic test

Status: run on 3 Dec 2026, results below. Lauren, 2 Dec 2026: "okay can we train different step sizes and also look at different published models"; 3 Dec 2026: "do the different timesteps and also do it for the sympeltic and original flashmd", which was taken as the written yes for this run. A check of single model steps (eval/one_step_published_organic.py) is written and under review; it has not run.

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

Run on 3 Dec 2026 with the code at 00ca341. Fetch: 2 minutes. Rollouts: 18 minutes on one card of torrnode7 (my estimate was 15). Total energy: under 10 minutes on the 8 cards of torrnode15, most of it the worker programs starting (my estimates of 15 to 40 and then 10 to 25 minutes were too high).

**Answer.** A shorter step did not help. Of the six published models, run with no corrections, the 16 fs model stays closest to the true path and changes the energy and the spin least. The 1 fs and 4 fs models are the furthest from the truth and gain energy. The 64 fs model breaks bonds.

All values are at 192 fs. Each cell gives the first 63 starts (molecules our own model was trained on) and the other 63 (molecules our own model never saw). For the published models both sets are expected to be training molecules.

| Step | Model steps | Hydrogens from the true position (Å) | Total energy per atom (K) | Temperature against the truth (K) | Spin change, middle start (degrees per ps) | Rollouts with a bond at twice its length (of 126) |
|---|---|---|---|---|---|---|
| 1 fs | 192 | 2.26, 2.09 | +866, +862 | +529, +589 | 205, 273 | 2 (starts 53, 55) |
| 4 fs | 48 | 1.87, 1.80 | +619, +541 | +400, +364 | 158, 176 | 1 (start 59) |
| 8 fs | 24 | 0.61, 0.47 | -212, -284 | -92, -149 | 51, 51 | 2 (starts 59, 96) |
| 16 fs | 12 | 0.36, 0.29 | -135, -131 | -72, -64 | 16, 21 | 0 |
| 32 fs | 6 | 0.52, 0.41 | -130, -125 | -93, -75 | 33, 35 | 1 (start 120) |
| 64 fs | 3 | 0.69, 0.47 | +825, +452 | -84, -68 | 30, 39 | 5 (starts 25, 29, 42, 43, 51) |

For scale: our own 8 fs model has hydrogens 0.29 and 0.30 Å from the true position and changes the spin by 10 and 16 degrees per ps. The exact trajectory changes the spin by 3.5 and 4.4 degrees per ps and its longest bond reaches 1.79 times its starting length. The total energy is an average over all atoms of a set; its uncertainty from which molecules were drawn is wide for the 64 fs model (+197 to +1,817 K and -27 to +1,205 K), because a few rollouts with broken bonds carry it.

**What stands out.**
- After the first 8 fs the hydrogens are 0.065 and 0.062 Å from the truth with the 1 fs model (8 steps), 0.034 and 0.032 Å with the 4 fs model (2 steps), and 0.017 and 0.015 Å with the 8 fs model (1 step).
- The 1 fs model's total energy rises almost in a straight line: 43 K per atom after 8 fs and 866 K after 192 fs, about 4.5 K at every step. The 8 fs model loses about 9 K per step and the 16 fs model about 11 K per step. So a step 8 times shorter makes an energy mistake about half as large, and 8 times as many steps are needed.
- With the 64 fs model the motion is colder than the truth (-84 and -68 K) while the total energy is far above it: the gain is potential energy, in stretched and broken bonds.
- All six models keep the molecule as a whole at rest (at most 0.00002 Å per ps).

**A limit of this run.** The exact trajectory is saved every 8 fs, so the 1 fs and 4 fs models were first compared after 8 and 2 of their steps. Whether a single 1 fs step is already poor, or only many of them, is what the check of single steps will show.

**The check of single steps (not yet run; waits for Lauren's written yes).** eval/one_step_published_organic.py, run through scripts/run_r11_one_step.sh: one step of each of the six published models from the same 126 starts, against exact dynamics over the same time. First review 7 Dec, nothing blocking, five points fixed the same day. Second review 11 Dec, nothing blocking: every reported number agreed with the reviewer's own recomputation, and nothing is started on any refusal path. Its points were fixed on 11 Dec: a result with a failed check now ends with exit code 3 (1 is kept for "no result"); a check that cannot be made is said so and counts as not passed; the program has no default cards; the cards are numbered as nvidia-smi numbers them. Third review 11 Dec: nothing blocking; fit to run as it is (with the unmodified program: exit code 3 with the result written when a check fails, check a said to be NOT MADE when the time is missing, no cards named gives exit code 1 and nothing written, `MAIN_GPU=05` uses card 5).

**Predictions: 4 of 8 right.**
1. Wrong. Eight steps of the 1 fs model leave hydrogens 0.065 and 0.062 Å from the truth, not below the 8 fs model's 0.017 and 0.015 Å.
2. Right, narrowly in the second set: 64 fs 0.69 and 0.470 Å against 8 fs 0.61 and 0.466 Å.
3. Wrong: the 1 fs model ends at 2.26 and 2.09 Å against 0.61 and 0.47 Å.
4. Wrong: the 1, 4 and 64 fs models gain energy.
5. Wrong in what I meant. As worded it holds (the 1 fs model loses no energy), but I expected a smaller change and the change is four times as large, upwards.
6. Right.
7. Right: 16 to 273 degrees per ps against the exact trajectory's 4.4.
8. Right: one rollout with the 32 fs model and five with the 64 fs model.

I expected the short steps to be the accurate ones and the damage to grow with the step. The run shows the opposite below 16 fs.

**Checks.**
- Model files: all six with the expected sha256; each file's own step equals the step it was run with.
- 8 fs against R10: all 150 distances identical (largest difference 0.00 Å), no start left unfollowed. Its total energy agrees with R10's to 0.001 K.
- Check 1 (first mistake against the distance moved): passed for 1, 4, 8, 16 and 32 fs. Failed for 64 fs, where it is accepted: the momentum mistake after one 64 fs step is 0.41 times the size of the momentum for hydrogens (limit 0.3); the position mistake is 0.15 Å of 0.73 Å moved, within the limit.
- The same state stepped twice, masses, saved file read back, built-in tests: passed for all six.
- No rollout returned a value that is not a number.
- The exact trajectory's own total energy: 0.43 K for the typical start and 3.68 K for the worst, as in R08 and R10 (so the total-energy stage ended with exit code 5, as expected).
- The analysis found the same bonds in all six files (1,345 and 1,572).
- The numbers of states "evaluated now" in the total-energy log add up to 14,868.
- 8 fs longest bonds against R10's card: the published model's start 59 at 2.23 times and our model's start 120 at 2.47 times, as in R10. By the rule of bonds.json (bonds found at the first time), a second rollout of the published 8 fs model, start 96, reaches 2.02 times; R10's analysis did not count that pair as a bond.

**In the report.** Section 9 of "Failure modes of our FlashMD rollouts" has four graphs of these results against the step length.

**Single-step check, run 12 and 14 Dec 2026 on torrnode7** (first half 12 Dec, second half 14 Dec; code 5c739e4).
Checks a, b and c passed; exit code 0. Total energy of the model's state against the exact state after ONE step, kelvin
per atom (126 starts): 1 fs +1.5, 4 fs +9.4, 8 fs -10.7, 16 fs -8.2, 32 fs -32, 64 fs +232 (kinetic -91, potential
+323). Hydrogen position mistake after one step: 0.003, 0.008, 0.016, 0.025, 0.075 and 0.19 A. So the 1 fs and 4 fs
models already gain energy in a single step, and the 4 fs model's single step is less accurate than the 8 fs model's
in velocity (7.7 against 3.4 A per ps for hydrogens). In the 192 fs rollouts the 1 fs model gained 4.5 K per atom and
step, three times what one step from a true state adds. The full table, with the lean, is in
`experiments/lean_and_runaways/card.md`.
