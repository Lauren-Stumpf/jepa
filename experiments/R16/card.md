# R16: do the step models keep the energy, and which bonds do they get wrong?

Status: approved by Lauren on 26 Dec 2026 ("yep run it and then we can close this finally", in answer to "Want me to write the energy and temperature measurement for the eleven models, have it reviewed, and run it on torrnode7 from the saved rollouts?"). Added by her the same day: "could we plot error again distance bond length" and "can we look at error by bond". Card, code and tests written on 26 Dec before any number of R16 existed; changed the same day after the first review, and this card once more after the second (see Review), still before any number. **Second review: fit to run as it is. Run on 26 Dec on torrnode7: see Result.**

**Why this exists.** R15 asked one narrow question (does the error add up when a model's step is as long as one swing of a bond?) and measured it on bond lengths only. The answer was "not seen". Before the thread is closed, the same eleven models are read once more for the quantities that matter in use: the energy and the temperature. Two things R15 turned up on the way are looked at as well, because they may be worth more than the question that was asked: the kind of bond matters a great deal (O-H worst, then N-H, then C-H), and the error at equal time is nearly the same for every step from 1 to 16 fs.

**Questions.**
1. Energy: does a rollout keep the total energy of the true path? If not, does it gain or lose, how fast, is it the energy of motion (the temperature) or the energy of the arrangement, and how does that depend on the step length?
2. Stretch: does the error of a bond's length depend on how far the bond is stretched or squeezed at that moment?
3. Type of bond: which types of bond are hard (finer than C-H, N-H, O-H: the neighbours count too), and are the hard ones the rare ones in the training data?
4. Breaking: when a rollout comes apart, which bond goes first?

## What is read

No model is run and nothing is trained. Everything is read from what is stored:
- R15's runs of the eleven models of `experiments/R12/card.md` (steps 1, 4, 8, 9, 11, 12, 15, 16, 32, 64 fs predicting the momentum, and a 1 fs model predicting the change of momentum): single steps from true states, and rollouts of 300 fs started from the true states 0, 3, 6 and 9 fs after each start (504 rollouts per model).
- R14's true paths: exact dynamics with PET-MAD 1.0.0 (the potential the training data was made with), stored every 1 fs.

**Tested on:** R04's 126 organic starts: 63 states of 21 molecules the models were trained on and 63 states of 21 molecules they never saw (42 molecules). The energy, the stretch and the error by type are given over all 42 molecules (the reading) and over the 21 never seen (beside it). The first bond to break and the rank correlation of prediction 12 are given over all 42 only.

**Energy** (needs graphics cards: the potential energy of every state read is computed with PET-MAD). For every model and every state read (every step; for the two 1 fs models every 4th step): energy of motion, energy of the arrangement, and their sum, each minus the same for the true state at the same time. Unit as in R08: energy per atom divided by 1.5 kB, which reads in kelvin; "energy of motion minus truth" is then the error of the temperature. Exact dynamics keeps the sum, so "total minus truth" is what the model has gained (above zero) or lost (below zero). The reading is the mean pooled over the atoms of the rollouts that are still intact at that step by R15's rule (every bond within 0.5 Å of its true length so far); all rollouts whose state is a number are given beside it. "Intact" looks at bond lengths only, so a rollout with sound bonds and wild momenta counts as intact; for that reason the median over the rollouts and the largest single rollout are given beside every pooled mean. About 65,000 true states and 200,000 states of the models.

To compare models with each other they are read at one time, 180 fs. A model with a state at 180 fs (1, 4, 9, 12, 15 fs) is read there. A model without one is read on the straight line between its two states on either side: 8 fs between 176 and 184 fs, 11 fs between 176 and 187 fs, 16 fs between 176 and 192 fs, 32 fs between 160 and 192 fs, 64 fs between 128 and 192 fs. Differences between models are given with the molecules drawn together for both models, so that the uncertainty of the difference is right. The sums per molecule behind the pooled values of the reading (rollouts intact at that step) are written into the result file, so that any other difference can be given its uncertainty later without a graphics card.

**Stretch** (processors only). Stretch of a bond at a moment = its true length at that moment minus its usual length (the mean of its true length over the whole true path). Against it, the model's error at that same moment (model length minus true length): after one step from a true state, and after 10 steps of a rollout (rollouts intact at step 10). Per kind of bond, in bins of the stretch: the mean error with its sign and its typical size, for all moments and separately for the moments at which the true bond is getting longer and getting shorter. Three numbers per kind sum it up:
- slope of error against stretch. 0: the error does not lean with the stretch. −0.1: for every 0.01 Å the true bond is stretched the model's bond is 0.001 Å too short. −1: the model's bond has nothing left to do with the true swing.
- swing: the spread of the model's stretch over the spread of the true stretch. Below 1: the model's bond swings less than the true one. This reads one way only: errors that do not follow the stretch add to the model's spread, so a swing of 1 or above does not show that the bond swings as much as the true one.
- in step: how closely the model's stretch follows the true one from moment to moment (1: exactly, 0: no relation). slope + 1 = swing × in step.

**Type of bond** (processors only). Types as in R14: the two elements, each with its number of bonded neighbours (C4-H1: a hydrogen on a carbon with four neighbours; C3-H1: on a carbon with three). Per type: typical error after one step, after 10 steps and about 180 fs into a rollout (the whole number of steps closest to 180 fs, the earlier one if two are as close), with the number of bonds and molecules; the error of C3-H1 minus that of C4-H1 with the molecules drawn together; and how often the type occurs among the bonds of the 83,996 training frames (`data/organic_steps/organic8/train.xyz`; every step length was trained on the same molecules, so one file stands for all).

**Breaking** (processors only). For every rollout that is not intact at its end: the first step at which a bond is more than 0.5 Å from its true length, and which bond is furthest off there. Rollouts whose state stopped being a number are counted apart and name no bond.

**How it is kept fair.** Same true states, start times and total time for every model. The ten models that predict the momentum are compared with each other; the 1 fs model that predicts the change of momentum only with the 1 fs model that predicts the momentum (Lauren, 8 Dec: models that do not predict the same thing are not compared).

## What is already known (so that it is not passed off as a prediction)

- R15: by kind, the error is O-H > N-H > C-H at every step length; the 23 fastest C-H bonds (17 of them on a carbon with three neighbours) are harder in every model; the bond error at about 180 fs is nearly the same from 1 to 16 fs and larger at 32 and 64 fs; in the C-H bonds the part of the one-step error that depends on the place in the swing is 0.0002 Å of 0.004 Å. With a C-H swing of about 0.05 Å that already bounds the one-step slope of C-H to a few thousandths.
- R08 (our earlier 8 fs model, same recipe, other training files): at 192 fs the total energy was 47 K per atom below the truth on trained-on molecules and 29 K below on never-seen ones; 36 of the 47 K were energy of motion.
- R08 also measured the true paths themselves: with their 0.25 fs steps the total energy of a single start wanders (typical start 0.43 K, worst 3.7 K, 61 of 126 starts above 0.5 K) but the pooled total does not drift (constant to 0.1 K).

## Predictions (Claude's, written 26 Dec before any number of R16)

"Beyond" means by more than twice the uncertainty. Energy: all 42 molecules, rollouts intact at that step, each model at 180 fs as described above.

Energy
1. The 8 fs model has lost energy: total minus truth below −10 K per atom. 80%. (Close to a repeat of R08.)
2. All seven models from 4 to 16 fs are below zero, each beyond. 65%.
3. The 32 fs and the 64 fs model have each lost more than the 8 fs model: the differences "32 minus 8" and "64 minus 8" are each below zero, beyond. 60%.
4. The seven models from 4 to 16 fs have all lost energy, and the largest loss is less than twice the smallest. 45%. Read on the values as they are; failed if any of the seven has gained.
5. In the 8 fs model more than half of the change of the total is energy of motion. 65%. Read on the values as they are; failed unless the total and the energy of motion are both below zero.
6. The model in line with C-H is no different in energy: the 12 fs model's total minus truth, minus the mean of the 9 fs and 15 fs models', is not beyond zero. 80%. (R15's question, asked of the energy. The three models all have a state at exactly 180 fs.)
7. The 1 fs model against the 8 fs model ("1 minus 8"): no expectation (50% that it is above zero, which means the 1 fs model has lost less). Its 180 small steps could add up to more or to less.

Stretch (12 fs model)
8. C-H, one step: the slope is between −0.02 and +0.02. 85%. Nearly known from R15 (above); kept as a check of the new code against the old result.
9. C-H, after 10 steps: the swing is below 1, beyond. 55%. (If the models lose energy, the bonds should swing less.) If the swing is not below 1 beyond, the prediction counts as failed; it then says nothing on whether the bonds swing less (see "swing" above).
10. O-H, one step: the slope is more negative than the C-H slope, beyond (the two uncertainties combined as if independent). 60%.

Type of bond (12 fs model, types with values from at least 8 molecules)
11. After 10 steps, the type with the largest error has its hydrogen on an oxygen or a nitrogen. 80%. (Nearly known from R15's kinds.)
12. Rare types are harder: across the types, the rank correlation between "how many of 1,000 training bonds" (a type that the training frames do not hold: 0) and the one-step error is below zero. 60%. Read on the value as it is; no reading with fewer than 4 types. It would not show that rarity is the cause: the common types are also the C-H types. The counts are rough at the edges (see the last rule below).
13. Hydrogens on a carbon with three neighbours (C3-H1) have a larger error after 10 steps than hydrogens on a carbon with four (C4-H1): the difference is above zero, beyond (molecules drawn together). 50%.

Breaking (all eleven models together; only rollouts that came apart with a bond named)
14. Bonds to hydrogen (C-H, N-H, O-H) are about 40% of all bonds (the program gives the exact share); they are a larger share than that of the first bonds to break. 70%.
15. O-H and N-H together are about 6% of all bonds; they are more than 20% of the first bonds to break. 55%.

## How the results are read (written before any result)

- A difference counts only beyond twice its uncertainty. Uncertainty: the 42 molecules are drawn again with replacement (1,000 drawings, seed 0, as R15); the spread of the number over the drawings. For a difference between two models or two types of bond, the molecules are drawn together for both.
- A stretch bin or a type of bond is read only if at least 8 molecules hold values in it (R15's limit). Below that it is listed and not interpreted.
- A model's energy at a time is read only if at least 90% of its rollouts are intact there (R15's limit); below that it is given and marked.
- Mean and median: the pooled mean is the reading. For every model, at its state nearest to 180 fs (the earlier one if two are as close: 176 fs for the 8 fs model), the mean and the median of that same state are compared (`models[<model>].by_molecules["all molecules"]["rollouts intact at that step"]`, fields `total_minus_truth_K.value[j]` and `median_over_rollouts_total_minus_truth_K.value[j]`). If they differ in sign, or the mean is more than twice the median in size, a few rollouts carry the mean; that is said, and the median is quoted beside it.
- Numbers are quoted from the fields of the result files named under "Where each prediction is read", not from the lines the program prints.
- Energy, check on the true path first, before any state of a model is sent to PET-MAD. Limits set from what R08 measured (above), not from R16's numbers: a start whose true total energy changes by 10 K or more at any time read is left out for every model and listed; if more than 5 starts are left out, or if the pooled true total moves by 0.5 K or more (up or down) at any time read, the check has failed: the program stops there with exit code 3, and there is no energy result. The wandering of single starts is reported: a change of a model's energy of that size cannot be told from none.
- A state of a model with an atom further than 50 Å from where it started is not sent to PET-MAD (the molecule has flown apart); such states are counted per model.
- Prediction 6: "held" if the statistic is within twice its uncertainty of zero. Written beforehand: this means something only if twice the uncertainty is at most 5 K (about a tenth of R08's loss). If it is larger the result is "held, but loose": a difference of that size could be there unseen.
- The step and the energy, which is what a paper would rest on. Statistic: the trend with the step, the slope of the straight line through the seven models' totals at 180 fs against the step length (4 to 16 fs), and the change along that line from 4 to 16 fs (slope × 12 fs), with the molecules drawn together for all seven.
  - "No trend seen": the slope is within twice its uncertainty of zero. I then say how large a change from 4 to 16 fs would have shown (twice its uncertainty) and call the result tight only if that is less than half of the size of the mean of the seven models' values.
  - "The loss grows with the step": the slope is below zero, beyond. "The loss shrinks with the step": above zero, beyond.
  - In every case: there is one trained model per step length. The uncertainty covers the choice of molecules, not the luck of a training run, and seven models can line up by that luck. So this can support or weaken "a longer step costs nothing up to 16 fs"; it cannot settle it. Settling it would take several training runs per step length.
- Breaking: R15 had 5 to 16 rollouts per model that were not intact at the end, so the counts per model are small. They are added over the eleven models and read as a description without an uncertainty; the same start can come apart in several models and is then counted once for each. If most of the first bonds to break are hydrogens on oxygen and nitrogen, a method aimed at those bonds has a clear target; that would be a lead to follow, not a result.
- Bond types of the training frames come from single frames, each pair of atoms at the distance of its nearest periodic copy. A bond stretched beyond the rule's distance in a frame is missed in that frame, and that also renames the other bonds of its two atoms in that frame (a carbon with four neighbours and one missed C-H shows its other hydrogens as C3-H1). The manifest of the data (`data/organic8/manifest.json`) records 5,582 of 105,000 frames with the molecule in pieces at a slightly tighter distance, so about one frame in twenty is touched. Atoms left without any bond are counted, but that check sees only atoms that lose their last bond. Prediction 12 is read with this in mind: the shares of the common types are sound, those of rare types are rough.

## Checks

- The tests of the code (no model, no PET-MAD):
  - `checks/test_steps_energy.py`, 81 checks on made-up molecules and models with known answers: energies by hand under a potential that the made-up true path obeys; the limits pinned to the values on this card; the check on the true path (five starts left out pass, six fail and nothing more is sent; a start that wanders and stays; a drift up or down fails); the median; the value at a time between two states; stretch bins, slope, swing and in step by hand; types, the first bond to break, the bond types of frames (a molecule across the edge of its box, and one longer than half its box); the real worker processes in their made-up-potential mode; the program's refusals.
  - `checks/test_steps_energy_world.py`, 84 checks on a second made-up world built like the real files (molecules of 3 to 8 atoms stored with empty places, moving heavy atoms, O-H, N-H, C-H and heavier bonds, all eleven models, rollouts that stop being numbers, come apart, fly off, or keep sound bonds with wild momenta): the energy at every time, the comparisons at 180 fs, the trend, the stretch tables, the types and the rollouts that came apart, against plain loops written from this card's words (every field a prediction is read from is among them; some uncertainties of numbers that are only shown are not); and the program from start to end with the real worker processes on a true path that keeps its energy.
- Every R15 run used must have passed its own checks; the true-path file must have passed its check against R04.
- Energy: the check on the true path above.

## Assumptions and limits

- PET-MAD's energy of a state is the energy the true dynamics keeps. This is the potential the true paths were made with, in the same environment and through the same worker program (asked to take 0 steps).
- Rollouts are 300 fs long (25 steps at 12 fs, 4 at 64 fs). Nothing here says what happens later.
- 42 molecules; O-H and N-H bonds are few (63 and 114 bond-states in 13 and 19 molecules), so their numbers are loose.
- One trained model per step length (one seed). A difference between two step lengths can be the step or the luck of one training run; the uncertainty covers the choice of molecules only.
- The stretch is measured from the bond's own mean length on the true path, not from a rest length.
- The 32 and 64 fs models are read at 180 fs on a straight line across one of their steps (32 and 64 fs long); their value there is coarser than that of the short-step models.

## Code and commands

- `eval/steps_energy_organic.py` (new): `--what bonds` and `--what energy`. Uses R15's analysis code for the bonds, the errors and the drawings (`eval/steps_analyse_organic.py`), and R04's pool of PET-MAD workers (`eval/rollout_error_organic.Exact`, `eval/petmad_worker.py`).
- `checks/test_steps_energy.py`, `checks/test_steps_energy_world.py` (new), `scripts/run_steps_energy.sh` (new).

On torrnode7, from `/storage3/lauren/code/jepa`:
```
bash scripts/run_steps_energy.sh selftest
bash scripts/run_steps_energy.sh bonds                 # processors; results/eval/r16/steps_bonds.json
bash scripts/run_steps_energy.sh energy <free cards>   # in a tmux session; results/eval/r16/steps_energy.json
```
The energy stage reads PET-MAD from the node's Hugging Face cache without downloading, and gives its workers a cache folder of their own (`results/eval/r16/pet_mad_cache/<node>`) so that the file pet_mad rewrites at every start is not the one shared by the user's other PET-MAD jobs.

Where each prediction is read. `E` = `steps_energy.json`, `B` = `steps_bonds.json`.
- 1, 2, 5: `E: compared_at_one_time.models[<model>].by_molecules["all molecules"]` (`total_minus_truth_K`, `kinetic_minus_truth_K`, each with value and uncertainty); the share of rollouts intact beside it.
- 3, 7: `E: compared_at_one_time.differences` (first minus second, `value_K`, `uncertainty_K`).
- 4 and the trend: `E: compared_at_one_time.trend_with_the_step.by_molecules["all molecules"]` (`largest_loss_K`, `smallest_loss_K`, `slope_K_per_fs`, `change_over_the_range_K`, `mean_of_the_models_K`, with uncertainties).
- 6: `E: step_in_line_against_its_neighbours.by_molecules["all molecules"]`.
- 8, 9, 10: `B: models["12 fs"].error_against_stretch["all molecules"][<set of moments>][<kind>]["all moments"]` (`slope_A_per_A`, `swing_of_model_over_true`, with uncertainties).
- 11: `B: models["12 fs"].error_by_type_of_bond.by_molecules["all molecules"][<type>].after_10_steps` (`error_A`, `molecules`).
- 12: `B: rare_types_against_hard_types["12 fs"].one_step`.
- 13: `B: models["12 fs"].error_by_type_of_bond.difference_of_two_types.by_molecules["all molecules"].after_10_steps`.
- 14, 15: `B: first_bond_to_break_all_models` (`first_bond_by_kind` over their sum; `share_of_all_bonds_by_kind`).

## Review

**First review (independent agent, 26 Dec, on commit 3b7f3df; before any run): not fit to run, 2 blocking points.** The energy code, the stretch, type and breaking code and the run script showed no fault that gives a wrong number (energy and bonds agreed with the reviewer's own plain loops on a world with padded molecules of different sizes, 26 of 26 and 17 of 17 comparisons).
- Blocking 1: the count of bond types of the training frames made a molecule whole by moving every atom to the copy nearest the first atom, which cuts a molecule longer than half its box (shown with octane in a 12 Å box) without any sign. Fixed: every pair of atoms is taken at the distance of its nearest copy; tested with octane written whole, folded and across the edge.
- Blocking 2: four places on this card could not be scored without a choice made after seeing the numbers: "the state closest to 180 fs" is a tie for the 8 fs model; prediction 3 compared models at unequal times; differences between models had no uncertainty; the rule for the paper claim named no statistic. Fixed: all comparisons at 180 fs with the straight line between two states; differences and a trend statistic computed by the program with the molecules drawn together; the rule rewritten around that statistic and without claims that one training run per step length cannot carry.
- Also changed after the review: the result file is written before anything is printed from it; the median over the rollouts and the largest single rollout beside every pooled mean ("intact" looks at bonds only); the energy stage reads PET-MAD from the node's Hugging Face cache offline and uses a cache folder of its own; after a failed check on the true path no state of a model is evaluated (exit code 3); a true state without an energy stops the run at once with a message; a type of bond that the training frames do not hold counts as the rarest; "far away" is a distance, not a coordinate; the per-molecule sums are written into the result; the training frames are counted first; the script refuses cards given as several words and marks a bonds run with a lock; smaller points of the card (share of intact rollouts, predictions 4, 5, 6, 8, 9, 14, 15).
- Tests: the reviewer planted 62 faults; 43 were caught and 19 were not (one of the 19 changes no output), because the first test world was too simple. A second test file on a world like the real files was added, and the first was extended.

**Second review (another independent agent, 26 Dec, on commit 16ee023; before any run): fit to run as it is, no blocking point.**
- Every output number it compared with its own plain loops agreed (values and uncertainties at 180 fs for the three parts and both sets of molecules, shares, differences, trend, step in line, per-time uncertainties, per-molecule sums, 384 by-type numbers), in a world where the 8, 11, 16, 32 and 64 fs models lose rollouts between their two states either side of 180 fs.
- The first review's points: all fixed, one partly (the tie at 176 and 184 fs was still in the rule on mean and median; now written out above).
- The count of bond types: right in 160 of 160 frames of a 16.5 Å chain in boxes down to 19.5 Å, whole, folded, shifted and rotated; the earlier code was wrong in all 120 frames of the small boxes.
- The run script in a sandbox: 26 refusals write nothing; the lock is gone after every kind of end and another run's lock is left alone; no process is left behind; the workers get their cards, the cache folder of their own and the offline setting.
- At real size with an instant stand-in potential: energy 24 s and 2.3 GB, bonds 20 s and 1.9 GB without the graphics cards' part; the training frames 1 to 6 minutes.
- Tests: 56 new planted faults, 40 caught and 16 not at 16ee023. The 16 were closed in commit 8b2c254 (tests only; all 56 then caught). Of a further 14 planted against 8b2c254, 3 were caught; none of the 11 others is in a field that a prediction is read from (five uncertainties or totals that are only shown, one count, five printed lines).
- Changed after it, on this card only, before any number: the rule on mean and median names its state and fields; prediction 9 says what "not below 1" counts as; the limit of the bond types of single frames is written with prediction 12; three wordings. The analysis code is unchanged since 16ee023. Not changed: the script checks only that PET-MAD's folder is in the node's cache, not the file in it (if the file were missing the first worker would stop at once, exit code 1).

## Result

**Run on 26 Dec 2026 on torrnode7, code version 045bd7b** (the version the second review passed, plus card and comment lines). All numbers below are read from the fields of the two result files named under "Where each prediction is read", not from printed lines.
- Tests on the node: 81, 84 and 72 checks pass (`run_steps_energy.sh selftest`).
- Bonds stage: processors only, 1.5 minutes, exit code 0. `results/eval/r16/steps_bonds.json` (sha256 34a511d478307075…). Training frames: 83,996 frames, 2,004,844 bonds; 388 frames hold an atom without any bond (421 atoms).
- Energy stage: cards 0 to 3, twelve PET-MAD workers, 15.5 minutes, exit code 0. `results/eval/r16/steps_energy.json` (sha256 2baf1b94c08bffe6…). 38,304 different true states and about 200,000 states of the models; no state without an energy in any model. PET-MAD loaded offline with the cache folder of its own.
- Nothing else on the node was changed; `results/eval/r15` and `r14` were only read. Copies of the two result files, the logs, four graphs and their plain scripts are on the laptop in `claude-cluster\r16_results\`.

**Tested on:** R04's 126 organic starts (63 states of 21 molecules the models were trained on, 63 states of 21 molecules they never saw); true paths from exact PET-MAD dynamics; the single steps and 300 fs rollouts R15 stored. True temperature at the start: 777 K.

### Check on the true path: passed

Pooled over the 126 starts the true total energy moves by at most 0.025 K at any time read (limit 0.5 K). A single start changes by up to 5.72 K (typical start 0.63 K; 73 of 126 starts by 0.5 K or more, 42 by 1 K or more); none reached 10 K, none was left out. So a pooled change of a model's energy is known to a few hundredths of a kelvin from the side of the truth; for a single start, a change of about 1 K could not be told from none.

### Energy 180 fs into a rollout

All 42 molecules, rollouts intact at that step, energy per atom divided by 1.5 kB (K), model minus truth, value ± uncertainty. Graphs: `r16_energy_at_180fs_by_step_length.png`, `r16_energy_against_time.png`.

| Step | Total | Energy of motion (temperature) | Energy of the arrangement | Median over rollouts (state nearest 180 fs) | Total, never-seen molecules | Rollouts intact |
|---|---|---|---|---|---|---|
| 1 fs | +25.4 ± 6.1 | +10.7 ± 3.2 | +14.7 ± 6.0 | +15.5 | +34.3 ± 11.3 | 488 of 504 |
| 4 fs | +0.2 ± 6.5 | −3.5 ± 3.0 | +3.7 ± 5.0 | −0.7 | +13.6 ± 10.7 | 497 |
| 8 fs | −27.5 ± 5.1 | −17.1 ± 3.0 | −10.4 ± 3.5 | −14.6 | −19.7 ± 8.1 | 499 |
| 9 fs | −40.9 ± 5.2 | −24.7 ± 4.0 | −16.2 ± 3.5 | −28.9 | −33.8 ± 8.7 | 501 |
| 11 fs | −41.6 ± 5.5 | −21.1 ± 3.4 | −20.6 ± 3.7 | −23.6 | −32.8 ± 7.7 | 497 |
| 12 fs | −25.8 ± 5.6 | −19.2 ± 4.2 | −6.6 ± 3.8 | −10.8 | −21.1 ± 9.7 | 501 |
| 15 fs | −41.5 ± 7.0 | −22.4 ± 5.7 | −19.0 ± 4.8 | −24.7 | −31.8 ± 9.0 | 500 |
| 16 fs | −41.8 ± 7.6 | −19.7 ± 4.3 | −22.1 ± 5.1 | −22.9 | −32.3 ± 10.9 | 502 |
| 32 fs | −73.9 ± 10.5 | −49.2 ± 6.5 | −24.7 ± 6.2 | −48.1 | −52.2 ± 12.6 | 499 |
| 64 fs | −137.1 ± 25.3 | −123.1 ± 12.4 | −14.0 ± 17.8 | −124.0 | −96.3 ± 30.2 | 496 |
| 1 fs, predicts the change of momentum | +41.6 ± 11.7 | +24.7 ± 8.8 | +16.9 ± 4.9 | +21.1 | +64.2 ± 20.9 | 500 |

Every model has at least 96.8% of its rollouts intact at 180 fs (limit 90%). At each model's state nearest to 180 fs, the mean over all rollouts that are numbers differs from the mean over the intact ones by less than 1 K, except for 32 fs (−81.6 K against −78.6 K at 192 fs) and 64 fs (−114.1 K against −147.2 K at 192 fs).

- **The energy does not behave like the bond error.** R15 found the bond-length error at about 180 fs nearly the same for every step from 1 to 16 fs. The energy is not: the 1 fs model has gained 25 K, the 4 fs model has neither gained nor lost (+0.2 ± 6.5 K), the models from 8 to 16 fs have lost 26 to 42 K, the 32 fs model 74 K and the 64 fs model 137 K.
- **The change is steady in time** (straight line through each model's total over the whole rollout): +12 K per 100 fs at 1 fs, 0 at 4 fs, −13 to −23 K per 100 fs from 8 to 16 fs, −38 at 32 fs, −73 at 64 fs. Per step of the model: +0.12 K (1 fs), 0.00 (4 fs), −1.3 (8 fs), −2.0 (9 fs), −2.3 (11 fs), −1.5 (12 fs), −3.3 (15 fs), −3.6 (16 fs), −12 (32 fs), −47 (64 fs).
- **Where the energy goes.** From 8 to 16 fs both parts are below the truth (motion −17 to −25 K, arrangement −7 to −22 K), so energy is lost and not moved from one form to the other, as in R08. At 64 fs nearly all of the loss is energy of motion (−123 of −137 K). The 1 fs model gains in both parts.
- **Mean and median** (rule written beforehand). The rule flags the 4 fs model (mean +0.2, median −0.7: both at zero, nothing to read into it) and the 12 fs model (mean −25.8 K, median −10.8 K). In every model that loses energy the median is smaller in size than the mean (8 fs −14.6 against −26.4 at 176 fs; 9 fs −28.9 against −40.9; 32 fs −48.1 against −78.6): a minority of rollouts lose much more than the typical one. A single rollout's own total differs from the truth, in size, by 64 K (1 fs) to 121 K (15 and 16 fs) at 180 fs for the steps up to 16 fs, by 204 K at 32 fs and 442 K at 64 fs. So no model keeps the energy of a single rollout, also not the 4 fs model (82 K); that model only keeps it on average.

Predictions:
1. **Held.** 8 fs: −27.5 ± 5.1 K (below −10 K).
2. **Failed.** Six of the seven models from 4 to 16 fs are below zero beyond; the 4 fs model is at +0.2 ± 6.5 K.
3. **Held.** 32 minus 8: −46.4 ± 9.3 K; 64 minus 8: −109.6 ± 23.5 K.
4. **Failed.** The 4 fs model has not lost energy (+0.2 K); among the six from 8 to 16 fs the largest loss (41.8 K) is 1.6 times the smallest (25.8 K).
5. **Held.** 8 fs: energy of motion −17.1 of −27.5 K.
6. **Failed, by the rule written beforehand: the 12 fs model differs from its neighbours, and in the direction opposite to R15's hypothesis.** 12 fs minus the mean of 9 and 15 fs: +15.4 ± 6.2 K (never-seen molecules: +11.8 ± 10.7 K, not beyond). The model whose step is in line with C-H has lost 15 K less than the two beside it. See "Looked at after the result" for why this cannot be put down to the step being in line.
7. No expectation was stated. 1 minus 8: +52.9 ± 6.6 K: the 1 fs model has not lost energy at all, it has gained.

The step and the energy (rule written beforehand): the slope of the totals at 180 fs against the step from 4 to 16 fs is −2.90 ± 0.69 K per fs of step (never-seen molecules −3.1 ± 1.1), beyond zero. **By the rule: the loss grows with the step in this range**, by 34.8 ± 8.2 K along the line from 4 to 16 fs. So "a longer step costs nothing up to 16 fs", which the bond error suggested, does not hold for the energy on these seven models. As written beforehand: one trained model per step length; this weakens the claim, it does not settle anything.

The two 1 fs models: the one that predicts the change of momentum has gained more than the one that predicts the momentum (+16.2 ± 7.6 K, beyond; never-seen +29.9 ± 13.0 K).

### Looked at after the result (not on the card beforehand; description only)

From the per-molecule sums in the result file, with the molecules drawn together (the program's own differences are reproduced exactly this way):
- The step lengths fall into two groups that the card did not foresee. 8 and 12 fs: −27.5 and −25.8 K. 9, 11, 15 and 16 fs: −40.9, −41.6, −41.5, −41.8 K. Within each group the differences are within their uncertainty (12 minus 8: +1.7 ± 6.7 K; 11 minus 9: −0.7 ± 7.0; 15 minus 9: −0.6 ± 6.9; 16 minus 15: −0.3 ± 5.9). Between the groups: +14.8 ± 3.9 K, of which +11.0 ± 2.4 K is energy of the arrangement and +3.8 ± 2.5 K energy of motion.
- 9 minus 8: −13.4 ± 5.5 K. Two models whose steps differ by 1 fs, neither in line with any bond, differ by as much as the 12 fs model differs from its neighbours. So prediction 6's failure is not evidence that being in line with C-H matters: the 8 fs model shows the same smaller loss. With one trained model per step length the plain candidate is a difference between training runs, which the uncertainty (molecules only) does not cover. Nothing here can tell that apart from a real effect of the step.
- Without the 4 fs model the trend is not beyond zero: slope over the six models from 8 to 16 fs −1.06 ± 0.81 K per fs. The trend from 4 to 16 fs rests on the 4 fs model. In plain words: about zero at 4 fs, a loss of 26 to 42 K from 8 to 16 fs without a clear order inside that range.
- A reading that fits, not shown here: two things act on the energy in opposite directions. Mistakes without a repeatable part add energy (R08's controls showed that), and a model that predicts the average of what could happen takes energy out. Many short steps would let the first win (1 fs gains), few long steps the second (8 fs and longer lose), and near 4 fs they cancel for this recipe. Testing it needs models between 1 and 8 fs and more than one training run each.

### Error against how far a bond is stretched (12 fs model, all 42 molecules)

Graph: `r16_error_against_bond_stretch.png`.

| Kind of bond | After one step: slope | After 10 steps: slope | After 10 steps: swing | After 10 steps: in step |
|---|---|---|---|---|
| C-H | −0.0037 ± 0.0008 | −0.066 ± 0.010 | 1.003 ± 0.006 | 0.931 ± 0.008 |
| N-H | −0.012 ± 0.006 | −0.139 ± 0.031 | 0.994 ± 0.015 | 0.866 ± 0.027 |
| O-H | +0.005 ± 0.035 | −0.282 ± 0.054 | 1.38 ± 0.28 | 0.519 ± 0.134 |
| between heavier atoms | −0.0028 ± 0.0007 | −0.072 ± 0.011 | 0.995 ± 0.007 | 0.934 ± 0.009 |

- After one step the error does not depend on where the bond is in its swing (slopes of a few thousandths), which agrees with R15.
- After 10 steps the mean error leans against the stretch: when the true bond is stretched the model's bond is on average too short, when it is squeezed too long, and the size of the error is about twice as large at the ends of the swing as in the middle (C-H: 0.015 Å near the usual length, 0.028 Å at ±0.11 Å).
- The bonds do not swing less (swing 1.00 for C-H, N-H and the heavier bonds). What has dropped is how far the model's swing is in step with the true one (C-H 0.93, N-H 0.87, O-H 0.52). The simplest reading is that the model's bonds keep the size of their swing and drift out of time with the true bonds; the lean and the larger error at the ends follow from that by themselves. A mix of a slightly smaller swing and unrelated error of exactly the size that makes up for it would give the same three numbers, so this is the simplest reading and not a proof.
- Across the models, after 10 steps the C-H slope grows from −0.001 (1 fs) and −0.006 (4 fs) to −0.030 (8 fs), −0.066 (12 fs) and −0.111 (16 fs), with the swing between 0.99 and 1.01 in every model. Ten steps are a different length of time in each model, so this is the same drift seen at 10, 40, 80, 120 and 160 fs.

Predictions: 8 **held** (−0.0037, inside ±0.02; a check, nearly known). 9 **failed**: the C-H swing is 1.003 ± 0.006, not below 1; as written, this says nothing on whether the bonds swing less, though here the value itself is at 1. 10 **failed**: O-H slope minus C-H slope after one step +0.009 ± 0.035.

### Error by type of bond (12 fs model, all 42 molecules)

Graph: `r16_error_by_type_of_bond.png`. The 14 types with values from at least 8 molecules, after 10 steps (Å): O2-H1 0.0561 ± 0.0171; N3-H1 0.0285; O2-C4 0.0235; N3-C4 0.0230; C3-H1 0.0217; N3-N2 0.0209; C4-C4 0.0207; O2-C3 0.0205; C4-H1 0.0196; C4-C3 0.0193; C3-C3 0.0192; N3-C3 0.0178; N2-C3 0.0167; O1-C3 0.0167.

- The hydrogen on an oxygen (O2-H1) is the hardest type: 0.056 Å after 10 steps against 0.029 Å for the next type, and 0.0175 Å after one step against 0.004 to 0.009 Å for the others. Next come the bonds at an oxygen with two neighbours and at a nitrogen with three (O2-C4, N3-C4, N3-H1); after one step the easiest are C=O (O1-C3, 0.0040 Å) and C-H on a carbon with four neighbours (C4-H1, 0.0039 Å); after 10 steps C=O is still among the easiest (0.0167 Å) and C4-H1 is in the middle (0.0196 Å).
- Predictions: 11 **held** (O2-H1). 12 **held**: rank correlation between how common a type is in training and its one-step error −0.75 over 14 types (after 10 steps −0.48; at 180 fs −0.26). For the models from 8 to 32 fs it is −0.57 to −0.75; for the two 1 fs models it is 0.0 and for 4 fs −0.14, so it is not a property of the data alone. As written beforehand it does not show that rarity is the cause, and the counts of rare types are rough. 13 **failed**: C3-H1 minus C4-H1 after 10 steps +0.0021 ± 0.0035 Å; no difference seen between the two kinds of C-H.

### The first bond to break (all eleven models together)

95 of 5,544 rollouts were not intact at their end; none stopped being a number. The first bond to go: O-H 83, bonds between heavier atoms 8 (each to an oxygen with two neighbours: O2-C3 4, O2-C4 4), N-H 3, C-H 1. O-H bonds are 63 of the 2,916 bonds.
- Predictions: 14 **held** (bonds to hydrogen: 87 of 95, against 39.7% of all bonds). 15 **held** (O-H and N-H: 86 of 95, against 6.1% of all bonds).
- **What limits this:** 78 of the 95 rollouts belong to two molecules, both never seen in training: molecule 4643 (42 rollouts, in all eleven models, from all three of its starts, typically within 35 fs) and molecule 8824 (36 rollouts, in ten models, from one of its starts). 88 of the 95 are in never-seen molecules. 13 molecules hold an O-H bond; in 9 of them it never was the first bond to go, and in two more 5 times in all. So the finding is "when a rollout comes apart it is the O-H bond of one of two unseen molecules", in every model, and not yet "O-H bonds in general break first".

### Score

Held: 1, 3, 5, 8, 11, 12, 14, 15. Failed: 2, 4, 6, 9, 10, 13. No expectation: 7. The failures of 2 and 4 are one fact (the 4 fs model keeps its energy on average); the failure of 6 is the two groups of step lengths; 9 is the finding that the bonds do not swing less.

### What this means for the thread

- R15's hypothesis (errors add up when the step is as long as one swing) finds no support in the energy either: the model in line with C-H is not worse than its neighbours, it has lost less, and so has the 8 fs model that is in line with nothing.
- Three things came out that were not asked for and are leads, not results: the energy change at equal time passes through zero near a step of 4 fs while the bond error does not care about the step up to 16 fs; the bond error after many steps is a drift out of time and not a loss of swing; the O-H bond is by far the hardest bond and the one that breaks, with the evidence for breaking resting on two unseen molecules.
- Limits that apply to all of it: one trained model per step length, 42 molecules, 300 fs.

## Next

Lauren asked for this thread to be closed with this run. Not started and waiting for her word: models between 1 and 8 fs with more than one training run each (where does gain turn into loss, and is the difference between the two groups of step lengths a difference between training runs?); more molecules with O-H bonds (does the O-H bond break in general, or in these two molecules?).

Every number of this Result was read once more from the two result files on 26 Dec, after the card was written (the table of energies, the differences, the trend, the after-the-result differences recomputed from the per-molecule sums, the stretch table, the types, the rank correlations and the rollouts that came apart); two entries were corrected (an uncertainty of 8.1 K that read 8.2 K; which bond types are the easiest, and after how many steps).
