# Undo test: which displacements does the true liquid undo, and does the model undo them as fast?

Status: agreed (26 Dec 2026, "okay run that", in reply to the question "Shall I write the card and the code for this undo test, have the code independently reviewed, and then run it on torrnode7 (about an hour on its processors, one GPU for about half of that)?"). Every prediction below was written and committed before any run of this card.

**Why this exists.** The 16 fs water model, rolled out for 100 ps with the energy correction, makes two errors that behave differently (card `experiments/pump_lifetime`, run of 26 Dec). The temperature of molecular turning goes about 5 K too cold in the first 2.5 ps and then stays 4 to 6 K too cold. The energy inside molecules (bond vibration) is 31 K too high after 2.5 ps, 62 K around 20 ps, 83 K around 60 ps and 96 K around 80 ps, and is still rising when the run ends. An error that stops growing is being undone as fast as it is made. An error that keeps growing is not. Nobody has measured the undoing itself. This card does, for exact dynamics and for the model. It decides where a fix should aim: at errors nothing undoes, or at a model that fails to undo what physics undoes. No model is trained.

**Question:** when a true water state is displaced in a known way, how fast does the displacement go away under exact dynamics, and does the model make it go away as fast?

**Design.** Take a true state (a state of exact dynamics). Make a copy and displace the copy: kinetic energy is moved from one kind of motion to another. Positions, total kinetic energy, total energy and total momentum are unchanged. Run the untouched state and the displaced copy forward with the same rule: exact dynamics, or the model with its energy correction. The **gap** is a property of the displaced run minus the same property of the untouched run, averaged over the starts. Both runs have the same total energy, so in the long run the gap of every property is zero. How fast the gap closes is the answer. Because the two runs share their start, the model's own drift is in both and cancels in the gap.

| Set | What is done to the true state | Property followed | Gap at the start |
|---|---|---|---|
| vib_hot | bond vibration 20 K hotter; whole-molecule movement and turning pay (about 10 K colder each) | energy inside molecules (`intra_energy_K`) | +30 K per molecule |
| rot_cold | turning 10 K colder; whole-molecule movement pays (about 10 K hotter); vibration untouched | temperature of turning (`rot_K`) | -10 K |
| zero_copy (control) | the same code with 0 K | all | 0 |
| rollout_end | nothing: the state of the saved model rollout after 100 ps, continued with exact dynamics only | energy inside molecules minus its long-run mean in exact dynamics of the same run | about +96 K |

Two points differ from the one-line description agreed in conversation, both decided before any run:

- For vib_hot the property followed is the energy inside molecules, not the temperature of vibration. Inside a molecule, kinetic energy and bond energy swap within one vibration (about 10 fs). The temperature of vibration alone would therefore halve within a single 16 fs step without any energy leaving the molecule. The energy inside the molecule (kinetic energy of vibration plus bond and angle energy, per molecule, in kelvin) only falls when energy leaves the molecule. Making vibration 20 K hotter adds 30 K of it per molecule (1.5 x 20, because vibration has three degrees of freedom per molecule).
- For rot_cold only whole-molecule movement pays, so that the slow vibration is not disturbed and the set tests turning alone.

**Starts.** 84 true states: for each of the 28 water test runs, the states 40, 100 and 160 ps into the exact run of 26 Dec (steps 2,500, 6,250 and 10,000 of `results/pump_lifetime/exact_features_states_*.npy`). Each is followed for 625 steps (10 ps) in each set, by exact dynamics and by the model. The 28 rollout end states are followed for 1,875 steps (30 ps) by exact dynamics.

**Model:** flashmd_water16_scratch (E00): 16 fs per step, trained on all 8,960 water training frames, one seed. Run exactly as in the saved rollout: energy correction only (after each step all momenta of a system are rescaled so that the total energy, with the exact q-TIP4P/f potential, is unchanged), no thermostat, 28 systems stepped together.

**Tested on:** true states of the 28 water test runs (the same liquid at 300 K as training; runs never seen in training). The displaced states are not states the model was trained on: no training frame has vibration 20 K hotter than the other motions.

Varied: who steps the state forward (exact dynamics or the model). Matched: the same 84 starts, the same displaced copies, the same number of steps, the same total energy for both. Fixed: the displacements, the properties, the windows, the rule below. All fixed here before the runs. The table of the 18 Nov rule (frames, labels and optimiser steps per arm) does not apply: no model is trained and there is one model.

**Controls.**
- Works, displacement: at step 0 the gap of the followed property is the size asked for (to 1e-6 K), and kinetic energy, total energy and total momentum are those of the untouched state.
- Works, exact runs: each untouched exact run retraces the saved exact run it was cut from (every property within 1e-6 over the first 62 steps).
- Works, model runs: the model loop of this card, started where the saved rollout started, lands on the saved rollout's state after one step (positions and momenta within 1e-5, the limit of the repository's own one-step check), and keeps the total energy.
- Must show nothing: a copy displaced by 0 K through the same code stays on the untouched run. Exact dynamics: every property within 1e-6 K for 62 steps. Model: within 0.01 K for the first 16 steps (the graphics card rounds differently from call to call and chaos makes that grow, so the model's gap is not exactly zero; the limit is 1,000 times below the displacements).
- If any control fails, the set-up is broken and nothing else is read.

**Predictions (confidence):**

- P1, controls: all pass (90%).
- P2, turning: the gap of the turning temperature falls to half within 0.5 ps, under exact dynamics and under the model (80%).
- P3, bond vibration: (a) exact dynamics has not brought the gap of the energy inside molecules down to half within 10 ps (60%); (b) the model is no faster than exact dynamics (70%). "Faster" means the model reaches half and exact dynamics either does not, or takes more than twice as long.
- P4, rollout end states: under exact dynamics, the excess energy inside molecules of the rollout's 100 ps states is still above half of its starting value 10 ps later (60%).

**Measure and rule (decided in advance).**

- Unit: the run. Gaps are averaged over the three starts of a run, then mean and standard error over the 28 runs.
- Time to halve: the time at the centre of the first block whose mean gap is at or below half of the gap at step 0. Blocks are single steps (16 fs) for turning and 16 steps (0.26 ps) for the energy inside molecules, which is noisier. A 95% interval comes from resampling the 28 runs 1,000 times. "Not within the run" if no block reaches half.
- Also reported, in kelvin with standard errors: the mean gap from 0 to 0.25, 0.25 to 0.5, 0.5 to 1, 1 to 2, 2 to 5 and 5 to 10 ps (and 10 to 20, 20 to 30 ps for the rollout end states), for every property.
- "As fast": the model's time to halve is within a factor of 2 of exact dynamics'. "Slower": more than twice as long, or the model does not reach half when exact dynamics does.

How the bond-vibration result will be read (written before the run):

| Reading | Exact dynamics | Model | What it means | What follows |
|---|---|---|---|---|
| A | has not halved the gap within 10 ps | no faster | physics itself is slow to take this energy back, so even a small steady leak piles up | the slow-feedback idea stays alive; next is one rollout with it |
| B | halves the gap within 2 ps | slower, or never | physics has a return path that the model lacks | slow feedback is dropped; the fix is training on displaced states |
| C | halves the gap within 2 ps | as fast | slow return does not explain the pile-up; the model must be feeding it at a high rate | neither idea is supported as stated; look at the energy correction next |
| D | anything else (for example between 2 and 10 ps) | | not one of the three pictures | say so, show the curves, no claim |

**Assumptions** (and how we would notice each is wrong):

- 20 K and 10 K are small enough that the return looks like that of small natural disturbances. Not tested here (one size per set); a second size is the first extension if the reading depends on it.
- The gap between twins isolates the displacement even though the model's untouched run drifts. Noticed if properties that were not displaced show a gap at late times that is far outside their standard error.
- A displacement of kinetic energy only is a fair stand-in for the rollout's own error, which also holds bond energy. The rollout_end set checks this with the real thing: if exact dynamics treats the rollout's states very differently from the vib_hot states, the stand-in is poor.
- The rollout end states have the total energy of the exact run they are compared with (checked: within 0.01 meV per molecule).
- Three starts of a run, 60 ps apart, are averaged and the run is the unit, so the standard errors do not assume the starts are independent.

**Runs and cost.** About 3,400 ps of exact dynamics on 22 processes (about 40 minutes) and about 160,000 model steps on one GPU (about 35 to 40 minutes), side by side. About 30 MB of files in `results/undo_test/`. Run from `/storage3/lauren/code/jepa_pump` (the separate clone); Lauren's working tree is read (model, config) and not written.

```
bash experiments/undo_test/run_all.sh <idle GPU>
```

which runs, in order (a failed step stops the chain):

```
python eval/undo_test_water.py --selftest
python eval/undo_test_water.py make --states OLD/exact_features --exact_feat OLD/exact_features.npz --rollout OLD/rollout_energy_every_step.npz --out OUT/starts.npz
python eval/undo_test_water.py exact --starts OUT/starts.npz --exact_feat OLD/exact_features.npz --trial --workers 6 --out OUT/trial_exact.npz
python eval/undo_test_water.py model --starts OUT/starts.npz --model MODEL --config CONFIG --check_rollout OLD/rollout_energy_every_step.npz --trial --out OUT/trial_model.npz
python eval/undo_test_water.py exact --starts OUT/starts.npz --exact_feat OLD/exact_features.npz --workers 22 --out OUT/exact.npz
python eval/undo_test_water.py model --starts OUT/starts.npz --model MODEL --config CONFIG --check_rollout OLD/rollout_energy_every_step.npz --out OUT/model.npz
python eval/undo_test_water.py analyse --starts OUT/starts.npz --exact OUT/exact.npz --model_file OUT/model.npz --out OUT/result.json
```

(OLD = `results/pump_lifetime`, OUT = `results/undo_test`, MODEL and CONFIG = flashmd_water16_scratch in `/storage3/lauren/code/jepa`.)

**Review.** New code: `eval/undo_test_water.py`, `experiments/undo_test/run_all.sh`. Independent review before the run: see below.

## Review record

(filled in after the review)

## Result

(filled in after the run)

## Assumptions check

(filled in after the run)

## Next

(filled in after the run)
