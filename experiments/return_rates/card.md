# Return rates: how fast each property is pulled back, in exact dynamics and in the model

**Status:** agreed with Lauren on 27 Dec 2026 ("lets do this first", then "make sure this is done"). Predictions below were written and committed before the model half of the undo test rerun was read.

**Why this exists.** Lauren's first stage for the rollout-error work is a map: which properties does real physics pull back when they are off, how fast, and does the model pull them back as fast. The undo test (`experiments/undo_test`) answers this directly for two properties by displacing true states and running new simulations. This card answers it for every property already saved, with no new simulation, from moments when a property is off by chance.

**Question.** For each of nine properties of the 64-molecule water box: (1) after a chance deviation from its usual level, how fast does the deviation fade in exact dynamics? (2) Does it fade as fast in the model's own long run?

**Method in one paragraph.** In any long run each property wanders above and below its usual level. Take every moment of a run, note how far the property is from its usual level then, and how far it is a time t later. The fading curve F(t) is the average of (deviation now times deviation t later) divided by the average of (deviation now squared). It starts at 1 and falls to 0. It reads: of a chance deviation now, the part that is on average still there after t. It is computed once from exact dynamics and once from the model's own run, in exactly the same way.

**Properties (all per box, from the saved files).** Temperature of whole-molecule movement, of turning and of bond vibration (`trans_K`, `rot_K`, `vib_K`); temperature of hydrogens minus oxygens (`H_minus_O_K`); energy stored in bond stretching and in angle bending, in kelvin (`stretch_K`, `bend_K`); number of close oxygen neighbours (`near_O`); and two combinations: temperature of all atoms (`all_atoms_K`) and energy inside molecules (`intra_energy_K` = kinetic energy of vibration plus bond and angle energy).

**Data.**
- Exact dynamics: the 28 exact runs of 200 ps saved on 26 Dec (`results/pump_lifetime/exact_features.npz`, every 16 fs).
- Model: the saved 100 ps rollout of `flashmd_water16_scratch` (16 fs step, one seed, energy correction, no thermostat) from the starts of the same 28 runs (`results/pump_lifetime/rollout_energy_every_step.npz`); its properties are computed with the same function as for exact dynamics.
- Windows of 50 ps. Model: 50 to 100 ps of each run (its first 50 ps are left out because its averages are still moving then). Exact: 50 to 100, 100 to 150 and 150 to 200 ps of each run. A deviation is what is left of a property after a fit, per window and over all 28 runs together, of four numbers: one level, a curve of second order in the total energy of the run (two numbers; the runs differ in total energy and with it in their usual levels), and a straight line in time (a slow drift common to the runs, so that it is not counted as a deviation that does not fade). The same is done to both. (As first written, each run's own straight line was removed from each window. That was changed before any data were read: see "Changes before the run".)
- Curves to 10 ps. Uncertainty: the 28 runs are resampled 1,000 times (a run is the unit; its windows stay together).

**Tested on:** the 28 water test runs (the same liquid at 300 K as training; runs never seen in training). Exact curves come from exact dynamics of those runs; model curves from the model's own states 50 to 100 ps into its rollout, which are states the model reached by itself, not true states.

**What is reported for each property and each of the two.**
- The fading curve with its standard error.
- Half gone after: the first time the curve is at or below 0.5.
- Fading time: the area under the curve from 0 to 5 ps (312 steps), in ps. For a curve that fades at one steady rate this is the time for the deviation to fall to about a third. It is the number the rule uses, because "half gone after" is reached within one 16 fs step for properties whose kinetic and stored energy swap within a step (already seen for turning and vibration), although part of the deviation stays longer.
- Size of the chance deviations (standard deviation per box), for context.

**Rule (written before the run).** For each property, D = fading time of the model minus fading time of exact dynamics, with its standard error s from resampling the runs of each independently.
- "model slower" if D - 2 s > 0; "model faster" if D + 2 s < 0.
- otherwise "about the same" if |D| + 2 s is below a third of the exact fading time; otherwise "unclear".
- Guard (added after the first review, before any data were read): the whole comparison is repeated twice with a different definition of a deviation, for both: each run's own mean removed, and each run's own straight line removed. A "model slower" stands only if both repeats also read "model slower". If they do not, the reading is "runs sit at different levels": the model's runs differ from one another in level or drift by more than the runs of exact dynamics do, which is a finding of its own (something is not pulled back to a common level within 50 ps) but is not slower fading of the fluctuations around each run's level.

**Controls.**
- Works (made-up data with a known answer): series that fade at a known steady rate, at two rates (0.2 ps and 2 ps), give fading curves and fading times within 5% of the known ones; levels that depend on the run's energy and a common drift do not change them; with 28 runs and one window, a series twice as slow reads "slower" and one twice as fast "faster".
- Must show nothing: exact against exact. The exact runs' window 50 to 100 ps against the same runs' window 150 to 200 ps, one window per run each, as for the model. The rule may say "slower" or "faster" for at most two of the nine properties. (As first written: at most one. On made-up data with nothing to find the rule calls a difference in about 1 case in 10, see "Changes before the run"; with one allowed this control would fail by chance about 1 time in 5, with two allowed about 1 time in 20.)
- Must show a difference: exact dynamics with every second step left out fades twice as fast per step. Against exact dynamics the rule must say "faster" for the energy inside molecules.
- The energies belong to the runs (added after the first review; a mix-up would pass the two controls above and make fast properties read several times too slow): across the 28 exact runs, the run's temperature and its total energy are correlated above 0.8; and after the fit, the spread of the exact runs' window means of the temperature of all atoms is below 3 times the spread expected if all runs fluctuate around one level. The same ratio is reported for every property and for the model, where a value well above 1 means runs at levels of their own.
- If a control fails, nothing else is read.

**Cross-check against the direct measurement (the undo test).** The undo test measures directly what exact dynamics and the model do after bond vibration is made 60 K hotter and after turning is made 30 K colder. The same responses can be predicted from chance fluctuations (the algebra of `linear_response` of `eval/undo_test_water.py`, already used for exact dynamics). Here it is applied to exact dynamics and to the model's run (50 to 100 ps), on the deviations of this card (the fit over all runs together). As first written it would have used `linear_response` itself, which removes each run's own mean; on the model's 50 ps that makes the prediction 2 to 7 K too low on a 90 K response (first review) and would lean towards "not confirmed". With the joint fit the prediction is expected about 1 K low. For each of the two displacements and each of exact and model, prediction and direct measurement are compared in the windows 0.25 to 0.5, 0.5 to 1, 1 to 2 and 2 to 5 ps. If they differ by more than two standard errors in two or more of the four windows, the method is marked "not confirmed" for that runner and displacement, and the model verdicts of this card are then reported as "not confirmed by the direct test". This needs the result file of the undo test rerun.

**Predictions (confidence).**
- P1, controls: all pass (85%).
- P2, exact dynamics: fading time below 0.5 ps for the temperatures of movement and of turning; between 1 and 3 ps for the energy inside molecules (80%). The second part is close to known: the advance check of the undo card gave half gone after 1.4 ps.
- P3, model, movement and turning temperatures: neither "slower" nor "faster" for both (60%). (As first written: "about the same" for both. Restated after the first review, before any data were read: with identical made-up dynamics "about the same" was reached in only about a third of cases for properties this fast, so the first wording could not be scored fairly.)
- P4, model, energy inside molecules: "model slower" (55%). Reason for leaning this way: the model's excess of this energy builds up over 60 to 80 ps, far longer than the 1 to 2 ps over which exact dynamics removes a deviation. Reason for doubt: a slow build-up could also come from the model's per-step error growing slowly as the liquid's structure changes.
- P5, cross-check: confirmed for exact dynamics for both displacements (85%; the first look at the stopped undo run already pointed this way); confirmed for the model for both displacements (50%).

**Assumptions.**
- A chance deviation and an imposed one fade in the same way. For exact dynamics and small deviations this is a known result of statistical physics. For the model there is no such guarantee; the cross-check tests it for two displacements.
- The model's state 50 to 100 ps into its rollout is steady enough that removing a straight line per window leaves fluctuations around a fixed level. Checked by four repeats (reported; a change into or out of "slower" or "faster" is flagged): each run's own mean removed instead of the joint fit; each run's own straight line removed; no common drift removed; the model's last 25 ps only, with windows of 25 ps for both. The first two are also the guard of the rule.
- The model returns a deviation near its own long-run state as it would near true states. The cross-check compares the two (the undo test starts from true states).
- 5 ps is long enough to hold most of the fading of every property. Checked from the exact curves: reported is how much of each curve is left at 5 ps.

**Runs and cost.** No simulation. One process on torrnode7 reads the two saved files (the rollout file holds 1.6 GB of states), computes the model's properties, and writes one small result file. A few minutes on processors, no graphics card. Nothing is written outside `results/return_rates` in the clone `/storage3/lauren/code/jepa_pump`.

**Commands.**
```
python eval/return_rates_water.py --selftest
python eval/return_rates_water.py run --exact_feat OLD/exact_features.npz --rollout OLD/rollout_energy_every_step.npz --undo_result results/undo_test/result.json --out results/return_rates/result.json
```
(OLD = `results/pump_lifetime`.)

**Review.** New code: `eval/return_rates_water.py`. Independent review before it runs: see below.

## Changes before the run

- *How a deviation is defined* (27 Dec, while writing the self-test, before any data were read). The first version of this card removed each run's own straight line from each 50 ps window. On made-up series with a known answer this reads fading times too low: removing only each run's own mean already makes fading times of 0.2 ps and of 2 ps come out 15 to 20% low, because it lowers the curve a little at every lag and the fading time sums the curve over 5 ps; a straight line per run does more. The fit over all runs together recovers the known fading times within 2%. The self-test keeps the biased variant as a case that must read low.
- *How often the rule calls a difference that is not there* (27 Dec, made-up data, before any data were read). Forty pairs of made-up "exact" and "model" series with identical fading times (0.08 to 3.2 ps), in the real layout (28 runs; three windows against one): the rule said "slower" or "faster" in 18 of 240 cases, 7.5%, where a margin of two standard errors aims for about 5% (the standard errors from 28 resampled runs are about a tenth too small). The rule is left as written. With nine properties, about one false "slower" or "faster" is to be expected by chance, so a single such verdict needs the curves to back it.
- *After the first independent review* (27 Dec, before any data were read; details in the review record). (1) The guard was added to the rule: on made-up pairs with identical fading, model runs that sit at levels of their own (0.1 of the fluctuation size) read "slower" in 59 of 62 cases for a property that fades in 0.05 ps. (2) The cross-check's prediction uses the joint fit. (3) The false-call rate of the rule, pooled over the author's and the reviewer's made-up pairs, is 46 of 488, about 1 in 10, not 7.5%; the exact-against-exact control now allows two calls. (4) P3 was restated. (5) Two checks that the energies belong to the runs were added. (6) The fit in the energy has a second-order term, because levels that curve with energy would make the fastest properties read too slow in both. (7) The result file is written before the cross-check is tried.
- *What "unclear" will mean.* In the same made-up pairs, properties that fade within 0.3 ps were read "unclear" in 25 of 40 cases although nothing differed: their fading time is small, and the noise of the curve between 0.3 and 5 ps is summed into it, so "about the same" (within a third of the exact fading time) is hard to reach. A fading time twice as long or half as long was still detected for them. So for the fast properties "unclear" will mostly mean: no difference found, and a difference of about a factor of two would have been seen. The difference and its standard error are reported for every property.

## Review record

1. First review, 27 Dec 2026, of 3247393, by an independent agent that did not write the code, before any run. It could not reach the real files. Arithmetic right: fading curve, area to 312 steps, the rule, the windows of the cross-check against those of the undo test, bias of the joint fit under 2% (4% at 0.2 ps in the model's layout). Two things that could give a wrong verdict: model runs at levels of their own, or drifting at their own rates, read as "model slower" for fast properties; and the cross-check's prediction for the model was biased low by 2 to 7 K on a 90 K response. Should-fix: false-call rate nearer 10% than 7.5%, so the exact-against-exact control would fail by chance 1 time in 5; P3 could not be scored fairly; both controls still passed with the energies given to the wrong runs; the result was written only after the cross-check. Verdict: safe to run after the fixes. Fixed in the commit after 3247393.

## Result

(filled in after the run)

## Assumptions check

(filled in after the run)

## Next

(filled in after the run)
