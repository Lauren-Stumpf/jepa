# Undo test: which displacements does the true liquid undo, and does the model undo them as fast?

Status: agreed (26 Dec 2026, "okay run that", in reply to the question "Shall I write the card and the code for this undo test, have the code independently reviewed, and then run it on torrnode7 (about an hour on its processors, one GPU for about half of that)?"). Every prediction below was written and committed before any run of this card.

**Why this exists.** The 16 fs water model, rolled out for 100 ps with the energy correction, makes two errors that behave differently (card `experiments/pump_lifetime`, run of 26 Dec). The temperature of molecular turning goes about 5 K too cold in the first 2.5 ps and then stays 4 to 6 K too cold. The energy inside molecules (bond vibration) is 31 K too high over the first 2.5 ps, 62 K around 20 ps, 83 K around 60 ps and 96 K around 80 ps; over the last 10 ps it is 70 K (single 2.5 ps blocks there: 62 to 80 K, standard error about 13 K each). The first version of this card said it was "still rising when the run ends"; that was wrong, it rises for 60 to 80 ps and the last 10 ps are lower again. An error that stops growing is being undone as fast as it is made. An error that keeps growing is not. Nobody has measured the undoing itself. This card does, for exact dynamics and for the model. It decides where a fix should aim: at errors nothing undoes, or at a model that fails to undo what physics undoes. No model is trained.

**Question:** when a true water state is displaced in a known way, how fast does the displacement go away under exact dynamics, and does the model make it go away as fast?

**Design.** Take a true state (a state of exact dynamics). Make a copy and displace the copy: kinetic energy is moved from one kind of motion to another. Positions, total kinetic energy, total energy and total momentum are unchanged. Run the untouched state and the displaced copy forward with the same rule: exact dynamics, or the model with its energy correction. The **gap** is a property of the displaced run minus the same property of the untouched run, averaged over the starts. Both runs have the same total energy, so in the long run the gap of every property is zero. How fast the gap closes is the answer. Because the two runs share their start, the model's own drift is in both and cancels in the gap.

| Set | What is done to the true state | Property followed | Gap at the start |
|---|---|---|---|
| vib_hot | bond vibration 60 K hotter; whole-molecule movement and turning pay (about 30 K colder each) | energy inside molecules (`intra_energy_K`) | +90 K per molecule |
| rot_cold | turning 30 K colder; whole-molecule movement pays (about 30 K hotter); vibration untouched | temperature of turning (`rot_K`) | -30 K |
| zero_copy (control) | the same code with 0 K | all | 0 |
| rollout_end | nothing: the state of the saved model rollout after 100 ps, continued with exact dynamics only | energy inside molecules minus its long-run mean in exact dynamics of the same run | about +60 to +80 K |

Two points differ from the one-line description agreed in conversation, both decided before any run:

- For vib_hot the property followed is the energy inside molecules, not the temperature of vibration. Inside a molecule, kinetic energy and bond energy swap within one vibration (about 10 fs). The temperature of vibration alone would therefore halve within a single 16 fs step without any energy leaving the molecule. The energy inside the molecule (kinetic energy of vibration plus bond and angle energy, per molecule, in kelvin) only falls when energy leaves the molecule. Making vibration 60 K hotter adds 90 K of it per molecule (1.5 x 60, because vibration has three degrees of freedom per molecule).
- For rot_cold only whole-molecule movement pays, so that the slow vibration is not disturbed and the set tests turning alone.

**Starts.** 84 true states: for each of the 28 water test runs, the states 40, 100 and 160 ps into the exact run of 26 Dec (steps 2,500, 6,250 and 10,000 of `results/pump_lifetime/exact_features_states_*.npy`). Each is followed for 625 steps (10 ps) in each set, by exact dynamics and by the model. The 28 rollout end states are followed for 1,875 steps (30 ps) by exact dynamics.

**Model:** flashmd_water16_scratch (E00): 16 fs per step, trained on all 8,960 water training frames, one seed. Run exactly as in the saved rollout: energy correction only (after each step all momenta of a system are rescaled so that the total energy, with the exact q-TIP4P/f potential, is unchanged), no thermostat, 28 systems stepped together.

**Tested on:** true states of the 28 water test runs (the same liquid at 300 K as training; runs never seen in training). The displaced states are not states the model was trained on: no training frame has vibration 60 K hotter than the other motions.

Varied: who steps the state forward (exact dynamics or the model). Matched: the same 84 starts, the same displaced copies, the same number of steps, the same total energy for both. Fixed: the displacements, the properties, the windows, the rule below. All fixed here before the runs. The table of the 18 Nov rule (frames, labels and optimiser steps per arm) does not apply: no model is trained and there is one model.

**Controls.**
- Works, displacement: at step 0 the gap of the followed property is the size asked for (to 1e-6 K), and kinetic energy, total energy and total momentum are those of the untouched state.
- Works, exact runs: each untouched exact run retraces the saved exact run it was cut from (every property within 1e-6 over the first 62 steps).
- Works, model runs: the model loop of this card, started where the saved rollout started, lands on the saved rollout's state after one step (positions and momenta within 1e-5, the limit of the repository's own one-step check, or 10 times the difference between two runs of that same step if that is larger), and keeps the total energy.
- Must show nothing: a copy displaced by 0 K through the same code stays on the untouched run. Exact dynamics: every property within 1e-6 K over the first 16 steps and within 1e-3 K over all 62 steps (as first written: within 1e-6 K for 62 steps; changed on 27 Dec after the first run stopped on it, see "First run stopped" below). Model (28 systems, before the long runs): every property measured in kelvin within a limit over the first 2 steps and over 16 steps, each limit being 0.05 K or 10 times the gap between two runs of the same untouched batch over the same steps, whichever is larger (the graphics card may round differently from call to call and chaos makes that grow; the count of near neighbours moves in steps and is left out).
- Works, arms: step 0 of every run has the properties of the start of its own arm, in both runners, and the analysis stops if a gap at step 0 is not the displacement of its arm.
- The yardsticks themselves have ceilings: two runs of the same first step must agree within 1e-4 (positions, and momenta as a share of the momentum spread), and two runs of the same untouched batch within 0.5 K over 2 steps and 5 K over 16 steps. A model or force driver that answers differently from call to call by more than rounding fails these.
- If any control fails, the set-up is broken and nothing else is read. One case is settled in advance: the saved rollout was made by another process, and rounding can differ between processes. If the step-1 check fails by a small factor (difference below 1e-4) while every other check passes, the difference is reported, the limit is not changed, and the run does not start until Lauren has been told.

**Predictions (confidence):**

- P1, controls: all pass (90%).
- P2, turning: the gap of the turning temperature falls to half within 0.5 ps, under exact dynamics and under the model (80%).
- P3, bond vibration: (a) exact dynamics has not brought the gap of the energy inside molecules down to half within 10 ps (60%); (b) the model is no faster than exact dynamics (70%). "Faster" means the model reaches half and exact dynamics either does not, or takes more than twice as long.
- P4, rollout end states: under exact dynamics, the excess energy inside molecules of the rollout's 100 ps states is still above half of its starting value 10 ps later (60%).

**Measure and rule (decided before the run; rewritten after the first review, see "Changes after the first review").**

- Unit: the run. Gaps are averaged over the three starts of a run, then mean and standard error over the 28 runs.
- Every statement below is made from a window mean with a margin of two standard errors: "below a line" means mean + 2 standard errors is below it, "above" means mean - 2 standard errors is above it, anything else is "unclear".
- Windows: 0 to 0.25, 0.25 to 0.5, 0.5 to 1, 1 to 2, 2 to 5 and 5 to 10 ps (and 10 to 20, 20 to 30 ps for the rollout end states), reported in kelvin for every property.
- Late gap: the mean gap from 1 to 10 ps for bond vibration, and from 0.25 to 1 ps for turning (after the fast swaps, before the gap is gone). Model minus exact is taken run by run.
- How each prediction is read:
  - P2 as written: the first single step at which the mean turning gap is at or below half. See the note on P2 below; the reading of the turning set is the late gap.
  - P3a: true if the exact gap from 5 to 10 ps is above half of the start (45 K), false if it is below, otherwise unclear.
  - P3b: false if the model's late gap is clearly smaller than exact dynamics' (by more than two standard errors of the difference); otherwise true.
  - P4: the excess from 9.5 to 10.5 ps minus half of the excess over the first 0.25 ps, run by run: true if above zero, false if below, otherwise unclear (also unclear if the excess over the first 0.25 ps is not itself clearly above zero).
  - The sentence under P3 that defines "faster" by times to halve is replaced by the late-gap comparison of P3b above.
- Exact dynamics is "fast" for bond vibration if its gap from 2 to 5 ps is below half of the start, and "slow" if its gap from 5 to 10 ps is above half.
- The model "keeps much more of the gap" than exact dynamics if its late gap is above exact's by more than a quarter of the start (22.5 K) for bond vibration, or an eighth (3.75 K) for turning. It "keeps about as much, or less" if it is below that line. Otherwise unclear.

How the bond-vibration result will be read:

| Reading | Exact dynamics | Model | What it means | What follows |
|---|---|---|---|---|
| A | slow (not halved from 5 to 10 ps) | not clearly faster (P3b not false) | physics itself is slow to take this energy back, so even a small steady leak piles up | the slow-feedback idea stays alive; next is one rollout with it |
| B | fast (halved from 2 to 5 ps) | keeps much more of the gap | physics has a return path that the model lacks | slow feedback is dropped; the fix is training on displaced states |
| C | fast | keeps about as much, or less | slow return does not explain the pile-up; the model must be feeding it at a high rate | neither idea is supported as stated; look at how the model's own resting state is set (the energy correction first) |
| D | anything else, or unclear | | not established | say so, show the curves, no claim |

**Changes after the first and second reviews (26 Dec, before any run).** The independent review found no error in the code that would give a wrong number, and one blocker in this card:

- *Noise.* The energy inside the molecules of one box fluctuates by 87 K in exact dynamics. Two twins that have drifted apart differ by about 124 K, so over 84 starts the gap has a standard error of about 13 K at each time. A gap of 30 K (vibration 20 K hotter) could not be read: in the reviewer's simulation of the first rule, a gap that never returns was read correctly in fewer than 3 of 10 experiments. Changes: vibration 60 K hotter (gap 90 K, about the size of the rollout's own excess), turning 30 K colder, and every reading from window means with their standard errors and an explicit "unclear". The first rule's "within 2 ps" cannot be resolved at this noise and became "from 2 to 5 ps".
- *P2 is expected to be met for a trivial reason.* Turning in liquid water is hindered: it swings back and forth every 40 to 80 fs. Kinetic energy taken out at fixed positions is shared with the potential energy of that swing within one step, so the turning gap falls below half at the first step whatever happens next. P2 is kept as written, but the turning set is read from the late gap (0.25 to 1 ps), which the swap cannot satisfy.
- *An advance check from data already on disk* (made after the predictions above were committed in 5c8d217, before any run). For small displacements, what exact dynamics does can be read off its own natural fluctuations (200 ps of 28 runs). That gives, for vibration 60 K hotter: gap of the energy inside molecules 90 K at the start, 52 K after 1 ps, 36 K after 2 ps, 17 K after 4 ps, 3 K after 7.5 ps, 0 after 10 ps (standard errors about 2 K). So exact dynamics is expected to halve the gap in about 1.4 ps, and **P3a is expected to fail**. For turning 30 K colder: -5 K after one step, about -10 K from 50 to 100 fs, -4 K after 0.5 ps, -1.4 K after 1 ps. The predictions are left as they were written. The run still decides two things this check cannot: whether exact dynamics does the same for a displacement of this size and for the rollout's own states, and what the model does.
- The new code also saves these small-displacement curves so they can be drawn next to the measured ones.
- *What to expect from the new rule* (second review, simulation with the measured noise): it gave no wrong decided reading when exact dynamics and the model both return in 2 ps, when exact returns in 2 ps and the model in 40 ps, or when both take 40 ps (0 of 100 simulated experiments each). The price is that "unclear" is common: when both return in 2 ps, reading C is reached in only 11 to 48 of 100; P4 is unclear in about half of them or more; the turning verdict is unclear in about 7 of 10. An unclear result is a result of this card, not a failure of it. (These numbers were simulated with the rule before its last two changes, which can only turn a decided reading into "unclear".)
- Second review: reading A now also requires that the model is not clearly faster; the early limits of the model checks are tied to a measured repeat.

**Assumptions** (and how we would notice each is wrong):

- 60 K and 30 K are small enough that the return looks like that of small natural disturbances. Checked here against the small-displacement curves read off natural fluctuations (drawn next to the measured exact curves).
- The gap between twins isolates the displacement even though the model's untouched run drifts. Noticed if properties that were not displaced show a gap at late times that is far outside their standard error.
- A displacement of kinetic energy only is a fair stand-in for the rollout's own error, which also holds bond energy. The rollout_end set checks this with the real thing: if exact dynamics treats the rollout's states very differently from the vib_hot states, the stand-in is poor.
- The rollout end states have the total energy of the exact run they are compared with (checked: within 0.01 meV per molecule). About 0.6% of the rollout's kinetic energy is the box moving as a whole, which the properties leave out; this lowers the long-run target of the excess by about 2 K, small against 60 to 80 K.
- Three starts of a run, 60 ps apart, are averaged and the run is the unit, so the standard errors do not assume the starts are independent.

**Runs and cost.** About 3,400 ps of exact dynamics on 18 processes (about 45 minutes; fewer processes than planned because another job of Lauren's is running on the node) and about 160,000 model steps on one GPU (about 42 minutes), side by side. About 30 MB of files in `results/undo_test/`. Run from `/storage3/lauren/code/jepa_pump` (the separate clone); Lauren's working tree is read (model, config) and not written.

```
bash experiments/undo_test/run_all.sh <idle GPU>
```

which runs, in order (a failed step stops the chain):

```
python eval/undo_test_water.py --selftest
python eval/undo_test_water.py make --states OLD/exact_features --exact_feat OLD/exact_features.npz --rollout OLD/rollout_energy_every_step.npz --out OUT/starts.npz
python eval/undo_test_water.py exact --starts OUT/starts.npz --exact_feat OLD/exact_features.npz --trial --workers 6 --out OUT/trial_exact.npz
python eval/undo_test_water.py model --starts OUT/starts.npz --model MODEL --config CONFIG --check_rollout OLD/rollout_energy_every_step.npz --trial --out OUT/trial_model.npz
python eval/undo_test_water.py analyse --starts OUT/starts.npz --exact OUT/trial_exact.npz --model_file OUT/trial_model.npz --allow_trial --out OUT/trial_result.json
python eval/undo_test_water.py exact --starts OUT/starts.npz --exact_feat OLD/exact_features.npz --workers 18 --out OUT/exact.npz
python eval/undo_test_water.py model --starts OUT/starts.npz --model MODEL --config CONFIG --check_rollout OLD/rollout_energy_every_step.npz --out OUT/model.npz
python eval/undo_test_water.py analyse --starts OUT/starts.npz --exact OUT/exact.npz --model_file OUT/model.npz --out OUT/result.json
```

(OLD = `results/pump_lifetime`, OUT = `results/undo_test`, MODEL and CONFIG = flashmd_water16_scratch in `/storage3/lauren/code/jepa`.)

**Review.** New code: `eval/undo_test_water.py`, `experiments/undo_test/run_all.sh`. Independent review before the run: see below.

## First run stopped (26 to 27 Dec 2026)

**What happened.** The run of commit dceb4c4 started on torrnode7 on 26 Dec at 23:16. The self-test, the starting states and both trials passed. Exact dynamics finished all 286 runs at 23:50 and every check on it passed except one control: "a copy displaced by 0 K stays on the untouched run for 62 steps", limit 1e-6 K, measured 6.64e-6 K. The launcher stops everything when a step fails, so it also stopped the model runs, which had finished 6 of their 9 batches and had saved nothing. No analysis ran. Nothing was rerun. The results could only be read on 27 Dec at 18:27 because the university login gateway refused connections in between.

**Why the control failed.** The copy and the untouched state are not bit-for-bit equal: displacing by 0 K takes the momenta through the same arithmetic as the real displacements, which leaves rounding differences (largest gap of a property at step 0: 1e-13 K). Liquid water multiplies any difference between two runs with time. Largest gap of any property over the 6 control copies, read from `results/undo_test/exact.npz` on 27 Dec: 3e-12 K after 1 step, 6e-11 after 4, 3e-10 after 16 (0.26 ps), 1e-9 after 32, 3e-8 after 48, 6.6e-6 after 62 (0.99 ps). From step 8 on, the median copy grows by a factor e every 136 fs. Five of the six copies were still below 3e-7 K at step 62; one reached 6.6e-6 K (in the temperature of turning). So the limit was set too tight for 62 steps: the control failed on rounding that had grown, and it does not show that the displacement code changes a state. This was a mistake in how the limit was written, made before the run, and not foreseen by the author or the four reviews (the first review had flagged the same issue for the model's control, which was changed then; the control of exact dynamics kept its fixed limit, and the reviewers' stand-in rig ran that control for 10 steps, not 62, so it never failed there).

**What the card says, and what was done.** The card says: if any control fails, the set-up is broken and nothing else is read. That rule stands: none of the numbers below count as the result of this card. On 27 Dec, after finding the cause above and before rereading this rule, Claude looked at the finished exact half once (read-only, with the functions of `eval/undo_test_water.py`) and showed it to Lauren as a first look, labelled as such: exact dynamics takes the +90 K of the vibration displacement down to 29 K at 1 to 2 ps and 9 K at 2 to 5 ps (standard errors about 7 K); the turning gap is gone within about 1 ps; the excess of the rollout's end states (71 K over the first 0.25 ps, standard error 12 K) is 40 K at 2 to 5 ps, 17 K at 5 to 10 ps and 2 K at 10 to 20 ps. The predictions are not scored from this look.

**Prediction P1 (controls: all pass, 90%) failed in the first run.** That stands whatever the rerun shows: the rerun cannot score P1 as met.

**Changes before the rerun (to be reviewed independently before anything runs).**
- The control of exact dynamics tests the first 16 steps (0.26 ps) against the same limit of 1e-6 K, and all 62 steps against a ceiling of 1e-3 K. Sixteen steps is the horizon the model's control already uses. In the stopped run the largest gap over the first 16 steps was 4e-10 K, 2,500 times below the limit. A displacement code that changed the state by a real amount would show within the 16 steps (the fifth review's stand-in fluid: a relative change of the momenta of 1e-9 exceeds the limit within 16 steps, and one of 1e-13 exceeds the ceiling by step 62). The ceiling is four and a half orders of magnitude below the smallest displacement (30 K) and three below the standard errors of the readings. In the stopped run the largest gap over all 62 steps was 151 times below the ceiling, which is only five factors of e: with other starts the ceiling could fail for the same harmless reason, and that is accepted for this rerun because the starts are the same. Both numbers were chosen after seeing the first run; that is the reason this section exists. The new rule is a function (`zero_control`) with made-up cases in the self-test: rounding that grows as measured passes; a copy that differs from step 1, a difference above the limit within 16 steps, a gap above the ceiling late, and a gap that is not finite all fail.
- The launcher no longer stops the other side-by-side job when one fails. Each runs to its end and saves its file; the chain still stops before the analysis if either failed.
- Nothing else changes: displacements, starts, lengths, properties, the rule, the predictions and the reading table are as written before the first run.

**Rerun.** Everything is run again from the start with the launcher (self-test, starting states, trials, exact dynamics, model, analysis), into an empty `results/undo_test`; the files of the stopped run are kept beside it as `results/undo_test_stopped_26dec`. Exact dynamics repeated the saved exact runs bit for bit in the first run, so its numbers are expected to be the same. **What is already known and what is not:** the exact-dynamics half of the rerun is therefore already known from the first look above; only the model half is unseen, and no rule that touches the model half has changed. **Written before the rerun starts:** the control line of exact dynamics is expected to read 4.0e-10 over the first 16 steps and 6.64e-06 over all 62. After the rerun the arrays of the new `exact.npz` (feat, feat_zero, feat_end, e0 and e1 of the arms and the end states, last_q, last_p) are compared with those of the kept file with `np.array_equal(..., equal_nan=True)`, and q0 and p0 of the two `starts.npz`. If any of them is not identical, nothing is read and Lauren is told before anything else is done. Before starting, read-only: no process of the stopped run is left on the node, the graphics card is idle, and the first log line names the new commit. The launcher's log reports a failed model job only once exact dynamics has ended, so `model.log` is read after two minutes. Cost: about 50 minutes on torrnode7, one graphics card and 26 processor cores. Not started until Lauren has said yes.

## Review record

All four reviews were by independent agents that did not write the code, on 26 Dec 2026, before any run. None could run the real model or force driver; they used a stand-in rig (a toy fluid and a made-up model with the real file layouts) and mutation tests.

1. First review, of 5c8d217. Code: no error found that would give a wrong number; the model loop matches `eval/rollout_water.py` line for line. One blocker in the card: the reading rule was dominated by noise at 20 K and 84 starts. Should-fix: P2 met trivially; the model's 0 K control could fail for a harmless reason; four arm mix-ups passed every check; a not-finite energy passed. Verdict: safe to run after the fixes. Fixed in 7b068b8.
2. Second review, of 7b068b8. No blocker. The blocker of the first review is fixed (no wrong decided reading in its simulations). Should-fix: reading A could appear together with "the model is clearly faster"; one early limit still fixed; check the bash version on the node. Verdict: safe to run after the fixes. Fixed in 9c31580.
3. Third review, of the diff to 9c31580. No blocker. Should-fix: the limits taken from a measured repeat had no ceiling; one self-test case did not test what it claimed. Fixed in bc2da21.
4. Fourth, short look at the diff to bc2da21. No blocker, no should-fix. Verdict: safe to run.
5. Fifth review, 27 Dec 2026, of the diff dceb4c4 to bf4e412 (the changed 0 K control and launcher, after the first run stopped), by an independent agent before any rerun. It reproduced the failure on a stand-in fluid with no force driver (the code of dceb4c4 fails the 62-step control there too, with the same growth: 1e-13 K at step 0, 3e-12 at step 1, 2e-10 by step 16), found the arm runs and the 0 K runs on the same code path, and found the first run's step-0 gaps to be 0, 1 or 2 rounding steps of a number near 300 K. Ten changed versions of `zero_control` all fail the self-test; 0 K copies broken by a relative 1e-13 to 1e-5 all fail the control; the launcher behaves correctly in the four outcomes (both succeed, either fails, both fail) under bash 5.2 and 4.4. No blocker, no code change. Three should-fix items, all text on this card (record that P1 failed; say what of the rerun is already known; write beforehand what is compared after the rerun), added in the commit after bf4e412. It could not check the first-look numbers. Verdict: safe to run.

## Result

Rerun of 27 Dec 2026 (commit 5eba69c, torrnode7, started 19:20, done 20:07). Every check of the rerun passed. The control line of exact dynamics read 4.00e-10 over the first 16 steps and 6.64e-06 over all 62, as written beforehand. Every array of the new `exact.npz` and `starts.npz` is identical to the kept one of the stopped run.

**Reading C: exact dynamics and the model both take the energy back within a few ps. Slow return does not explain the pile-up.**

Tested on: true states of the 28 water test runs (same liquid as training, runs never seen), 40, 100 and 160 ps into exact dynamics; the displaced states are not states the model was trained on; `flashmd_water16_scratch`, one seed, energy correction, no thermostat.

Gap of the followed property, mean over 28 runs (standard error):

| window (ps) | vibration +60 K: energy inside molecules, exact | model | turning -30 K: temperature of turning, exact | model | rollout end states under exact dynamics: excess energy inside molecules |
|---|---|---|---|---|---|
| start | +90.0 | +90.0 | -30.0 | -30.0 | |
| 0 to 0.25 | +81.8 (0.5) | +81.1 (0.4) | -10.2 (0.2) | -10.1 (0.2) | +70.8 (11.9) |
| 0.25 to 0.5 | +64.8 (3.6) | +68.6 (3.6) | -6.8 (1.2) | -5.4 (1.1) | +59.6 (12.1) |
| 0.5 to 1 | +48.5 (5.7) | +56.2 (6.8) | -2.8 (2.1) | -3.1 (1.6) | +54.4 (12.9) |
| 1 to 2 | +29.1 (7.2) | +35.5 (8.2) | -1.8 (2.4) | -2.9 (1.9) | +53.6 (11.9) |
| 2 to 5 | +9.3 (6.9) | +12.3 (7.6) | +1.8 (1.5) | -0.5 (1.6) | +40.3 (10.7) |
| 5 to 10 | +7.2 (8.5) | +6.5 (6.7) | -0.3 (1.0) | +2.8 (1.3) | +16.8 (8.1) |
| 10 to 20 | | | | | +1.8 (8.0) |
| 20 to 30 | | | | | -1.3 (7.3) |

- Vibration: first block at or below half of the start after 1.14 ps in exact dynamics (95% range 0.63 to 1.66) and 1.40 ps in the model (0.63 to 1.91). Late gap (1 to 10 ps): exact 10.3 (6.1), model 11.6 (5.1), model minus exact +1.3 (7.2) K against the line of 22.5 K: the model keeps about as much of the gap as exact dynamics, or less.
- Turning: both fall from -30 to -5 K within one step and are back within about 1 ps. Late gap (0.25 to 1 ps): exact -4.2 (1.6), model -3.9 (1.2), model minus exact +0.3 (2.1) K. By the rule this is "unclear" (a difference of 3.75 K is not excluded with two standard errors); no sign of a difference.
- The rollout's end states under exact dynamics: the excess of 71 K falls to 17 K at 5 to 10 ps and to 2 K at 10 to 20 ps. First block at or below half after 4.2 ps (95% range 0.6 to 7.0).

Predictions:
- P1, controls all pass (90%): not met. The 0 K control of exact dynamics failed in the first run because its limit was too tight (see "First run stopped"); all pass in the rerun.
- P2, turning gap halves within 0.5 ps for both (80%): true, within one step for both, which the first review had already called trivial.
- P3a, exact dynamics has not halved the vibration gap within 10 ps (60%): false. Exact dynamics is "fast" by the rule (2 to 5 ps: 9.3 K, below the 45 K line by more than two standard errors). The advance check had forecast this.
- P3b, the model is no faster than exact dynamics for vibration (70%): true.
- P4, the rollout's excess is still above half after 10 ps of exact dynamics (60%): false. Excess at 9.5 to 10.5 ps minus half of the start: -36.0 (10.3) K.
- The two predictions about physics that failed (P3a, P4) failed the same way: exact dynamics was expected to be slow to take energy out of the molecules, and it is fast.

What it means:
- The model's excess of energy inside molecules is not there because nothing removes it. From true states the model removes an added 90 K about as fast as exact dynamics does, and exact dynamics removes the model's own accumulated excess within about 10 ps.
- So over its long run the model must keep putting energy into the molecules. If its removal in its long-run state is as fast as measured here from true states (a time to fall to a third of 1.6 to 2 ps), holding 70 to 90 K needs an input of roughly 0.6 to 0.8 K per 16 fs step. Whether the removal is that fast in the model's long-run state was not tested here.
- Not explained: the excess takes 60 to 80 ps to build up, much longer than the 1 to 2 ps over which it is removed. With a constant input and this removal it would level off within a few ps. So either the input grows slowly as the model's state drifts away from true states, or the model's removal slows down there.

## Assumptions check

- *60 K and 30 K are small enough to behave like small natural disturbances.* Turning: the direct exact curve and the curve read off natural fluctuations agree closely (-5.2 against -5.2 K after one step, -6.3 against -5.9 K at 0.3 ps). Vibration: both have half gone at about 1 ps (1.14 measured, 1.4 read off), but between 1.5 and 4 ps the direct curve is lower (17 against 39 K at 1.8 ps, standard error 8). Either a displacement of this size returns somewhat faster than small ones, or this is noise that moves together across neighbouring times. The reading (fast) does not depend on it.
- *The rollout end states have the total energy of the exact run they are compared with:* checked, within 1.2e-11 meV per molecule.
- *The untouched exact runs sit at their long-run mean.* Their energy inside molecules is 8 to 15 K above the long-run mean of their runs in the windows up to 5 ps (standard errors 5 to 7) and 0.4 K at 5 to 10 ps: the starts happened to be slightly high. The gaps of the two displacements are differences between twins and are not affected; the rollout end states are other states.
- *One model, one seed.* Not checked.
- *Size of the readings against the noise.* The rule could decide the vibration reading (late gap difference 1.3 K with standard error 7.2 against a line of 22.5). It could not decide the turning reading (standard error 2.1 against a line of 3.75).

## Next

1. `experiments/return_rates`: the same two questions for every saved property, and for the model in its own long-run state (50 to 100 ps), read off chance fluctuations with no new simulation. It tests the assumption the reading above leans on: that the model's removal is as fast in its long-run state as from true states.
2. Find the input. The first test (`experiments/pump_lifetime`) saved, for 175,000 states along the rollout, one model step and one exact step from the same state. From those: how much energy the model puts into the molecules per step, as a function of time along the rollout, and with and without the energy correction's rescaling. A flat input says the removal must slow down; a growing input says the model's error grows as its state drifts.
