# R16: do the step models keep the energy, and which bonds do they get wrong?

Status: approved by Lauren on 26 Dec 2026 ("yep run it and then we can close this finally", in answer to "Want me to write the energy and temperature measurement for the eleven models, have it reviewed, and run it on torrnode7 from the saved rollouts?"). Added by her the same day: "could we plot error again distance bond length" and "can we look at error by bond". Card, code and tests written on 26 Dec before any number of R16 existed. **Not yet reviewed, not yet run.**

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

**Tested on:** R04's 126 organic starts: 63 states of 21 molecules the models were trained on and 63 states of 21 molecules they never saw (42 molecules). Every number is given over all 42 molecules (the reading) and over the 21 never seen (beside it).

**Energy** (needs graphics cards: the potential energy of every state read is computed with PET-MAD). For every model and every state read (every step; for the two 1 fs models every 4th step): energy of motion, energy of the arrangement, and their sum, each minus the same for the true state at the same time. Unit as in R08: energy per atom divided by 1.5 kB, which reads in kelvin; "energy of motion minus truth" is then the error of the temperature. Exact dynamics keeps the sum, so "total minus truth" is what the model has gained (above zero) or lost (below zero). The reading is over the rollouts that are still intact at that step by R15's rule (every bond within 0.5 Å of its true length so far); all rollouts whose state is a number are given beside it. About 65,000 true states and 200,000 states of the models.

**Stretch** (processors only). Stretch of a bond at a moment = its true length at that moment minus its usual length (the mean of its true length over the whole true path). Against it, the model's error at that same moment (model length minus true length): after one step from a true state, and after 10 steps of a rollout. Per kind of bond, in bins of the stretch: the mean error with its sign and its typical size. Three numbers per kind sum it up:
- slope of error against stretch. 0: the error does not lean with the stretch. −0.1: for every 0.01 Å the true bond is stretched the model's bond is 0.001 Å too short. −1: the model's bond has nothing left to do with the true swing.
- swing: the spread of the model's stretch over the spread of the true stretch. Below 1: the model's bond swings less than the true one.
- in step: how closely the model's stretch follows the true one from moment to moment (1: exactly, 0: no relation). slope + 1 = swing × in step, so the two say which of "swings less" and "swings out of step" the slope comes from.

**Type of bond** (processors only). Types as in R14: the two elements, each with its number of bonded neighbours (C4-H1: a hydrogen on a carbon with four neighbours; C3-H1: on a carbon with three). Per type: typical error after one step, after 10 steps and about 180 fs into a rollout, with the number of bonds and molecules; and how often the type occurs among the bonds of the 83,996 training frames (`data/organic_steps/organic8/train.xyz`; every step length was trained on the same molecules, so one file stands for all).

**Breaking** (processors only). For every rollout that is not intact at its end: the first step at which a bond is more than 0.5 Å from its true length, and which bond is furthest off there.

**How it is kept fair.** Same true states, start times and total time for every model. The ten models that predict the momentum are compared with each other; the 1 fs model that predicts the change of momentum only with the 1 fs model that predicts the momentum (Lauren, 8 Dec: models that do not predict the same thing are not compared).

## What is already known (so that it is not passed off as a prediction)

- R15: by kind, the error is O-H > N-H > C-H at every step length; the 23 fastest C-H bonds (17 of them on a carbon with three neighbours) are harder in every model; the bond error at about 180 fs is nearly the same from 1 to 16 fs and larger at 32 and 64 fs; in the C-H bonds the part of the one-step error that depends on the place in the swing is 0.0002 Å of 0.004 Å.
- R08 (our earlier 8 fs model, same recipe, other training files): at 192 fs the total energy was 47 K per atom below the truth on trained-on molecules and 29 K below on never-seen ones; 36 of the 47 K were energy of motion.
- R08 also measured the true paths themselves: with their 0.25 fs steps the total energy of a single start wanders (typical start 0.43 K, worst 3.7 K, 61 of 126 starts above 0.5 K) but the pooled total does not drift (constant to 0.1 K).

## Predictions (Claude's, written 26 Dec before any number of R16)

"Beyond" means by more than twice the uncertainty. All on all 42 molecules, rollouts intact at that step, at the state closest to 180 fs, unless said otherwise.

Energy
1. The 8 fs model has lost energy: total minus truth below −10 K per atom. 80%. (Close to a repeat of R08.)
2. All seven models from 4 to 16 fs are below zero, each beyond. 65%.
3. The 32 fs and the 64 fs model have each lost more than the 8 fs model. 60%.
4. Among the seven models from 4 to 16 fs the largest loss is less than twice the smallest. 45%.
5. In the 8 fs model more than half of the change of the total is energy of motion. 65%.
6. The model in line with C-H is no different in energy: the 12 fs model's total minus truth at 180 fs, minus the mean of the 9 fs and 15 fs models', is not beyond zero. 80%. (R15's question, asked of the energy. The three models all have a state at exactly 180 fs.)
7. The 1 fs model against the 8 fs model: no expectation (50% that its loss at 180 fs is the smaller one). Its 180 small steps could add up to more or to less.

Stretch (12 fs model)
8. C-H, one step: the slope is between −0.02 and +0.02. 70%. (R15 found almost no dependence on the place in the swing for C-H.)
9. C-H, after 10 steps: the swing is below 1, beyond. 65%. (If the models lose energy, the bonds should swing less.)
10. O-H, one step: the slope is more negative than the C-H slope, beyond (uncertainties combined as if independent). 60%.

Type of bond (12 fs model, types held by at least 8 molecules)
11. After 10 steps, the type with the largest error has its hydrogen on an oxygen or a nitrogen. 80%. (Nearly known from R15's kinds.)
12. Rare types are harder: across the types, the rank correlation between "how many of 1,000 training bonds" and the one-step error is below zero. 60%. It would not show that rarity is the cause: the common types are also the C-H types.
13. Hydrogens on a carbon with three neighbours (C3-H1) have a larger error after 10 steps than hydrogens on a carbon with four (C4-H1), beyond. 50%.

Breaking (all eleven models together)
14. Bonds to hydrogen are 40% of the bonds; they are more than 40% of the first bonds to break. 70%.
15. O-H and N-H are 6% of the bonds; they are more than 20% of the first bonds to break. 55%.

## How the results are read (written before any result)

- A difference counts only beyond twice its uncertainty. Uncertainty: the 42 molecules are drawn again with replacement (1,000 drawings, seed 0, as R15); the spread of the number over the drawings.
- A stretch bin or a type of bond is read only if at least 8 molecules hold values in it (R15's limit). Below that it is listed and not interpreted.
- Energy, check on the true path first, before any model is read. Limits set from what R08 measured (above), not from R16's numbers: a start whose true total energy changes by 10 K or more at any time read is left out for every model and listed; if more than 5 starts are left out, or if the pooled true total moves by 0.5 K or more at any time read, the energy result is not to be read (the program ends with exit code 1 and writes "FAIL"). The wandering of single starts is reported: a change of a model's energy of that size cannot be told from none.
- A state of a model with an atom further than 50 Å from where it started is not sent to PET-MAD (the molecule has flown apart); such states are counted per model.
- Prediction 6: "held" if the statistic is within twice its uncertainty of zero; it is then also said how large a difference would have shown (twice the uncertainty), because "not seen" only means "smaller than that".
- Breaking: R15 had 5 to 16 rollouts per model that were not intact at the end, so the counts per model are small. They are added over the eleven models and read as a description; the same start can come apart in several models and is then counted several times.
- Bond types of the training frames come from single frames (a bond stretched beyond the rule's distance in a frame is missed in that frame). Atoms left without any bond are counted as a check on this.
- What would change the plan for a paper: if the energy lost at equal time is as flat from 4 to 16 fs as the bond error was, "a longer step costs nothing up to 16 fs" holds for a quantity that matters, and the step-length study stands on two legs. If the loss grows with the step inside that range, the flat bond error was hiding it and the claim has to be dropped. If the first bonds to break are mostly hydrogens on oxygen and nitrogen, a method aimed at those bonds has a clear target.

## Checks

- The tests of the code (`checks/test_steps_energy.py`, 66 checks on made-up molecules and models with known answers; no model, no PET-MAD): energies by hand under a potential that the made-up true path obeys; the 1 fs model read at the right steps; rollouts that came apart, stopped being numbers or flew off; the check on the true path (a start that is left out, a start that wanders and stays, a drift that fails); stretch bins, slope, swing and in step by hand; types, the first bond to break, the bond types of frames (also a molecule written across the edge of its box); the real worker processes in their made-up-potential mode; the program itself on files in the real layout, and its refusals.
- Every R15 run used must have passed its own checks; the true-path file must have passed its check against R04.
- Energy: the check on the true path above.

## Assumptions and limits

- PET-MAD's energy of a state is the energy the true dynamics keeps. This is the potential the true paths were made with, in the same environment and through the same worker program (asked to take 0 steps).
- Rollouts are 300 fs long (25 steps at 12 fs, 4 at 64 fs). Nothing here says what happens later.
- 42 molecules; O-H and N-H bonds are few (63 and 114 bond-states in 13 and 19 molecules), so their numbers are loose.
- One trained model per step length (one seed). A difference between two step lengths can be the step or the luck of one training run; the uncertainty covers the choice of molecules only.
- The stretch is measured from the bond's own mean length on the true path, not from a rest length.

## Code and commands

- `eval/steps_energy_organic.py` (new): `--what bonds` and `--what energy`. Uses R15's analysis code for the bonds, the errors and the drawings (`eval/steps_analyse_organic.py`), and R04's pool of PET-MAD workers (`eval/rollout_error_organic.Exact`, `eval/petmad_worker.py`).
- `checks/test_steps_energy.py` (new), `scripts/run_steps_energy.sh` (new).

On torrnode7, from `/storage3/lauren/code/jepa`:
```
bash scripts/run_steps_energy.sh selftest
bash scripts/run_steps_energy.sh bonds                 # processors; results/eval/r16/steps_bonds.json
bash scripts/run_steps_energy.sh energy <free cards>   # in a tmux session; results/eval/r16/steps_energy.json
```

## Review

(to be filled in)

## Result

(to be filled in)
