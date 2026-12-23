# Pump times lifetime: can the long-run errors of the rolled-out water model be predicted from its one-step mistakes?

Status: agreed in conversation on 23 Dec 2026 ("okayrun all that", in reply to the plan: first test the rule on the water rollouts; only if it holds, try a training fix on one water model; then decide). Every prediction below was written and committed before any run of this card.

**Why this exists.** A model that takes long steps (16 fs here) makes a small mistake at every step. Rolled out for 100 ps, some properties end up wrong by a lot and others hardly at all. In E28, with the energy correction, the hydrogens settle about 10 K hotter than they should be relative to the oxygens (+11.9 K, standard error 0.9, against +1.6 K, standard error 1.0, in exact dynamics from the same starts), and the excess builds up over several picoseconds. Nothing we have today says in advance which property will go wrong, or by how much. If a simple rule does, the rule can be turned into a training loss that places the unavoidable one-step error where it does least damage. This card tests the rule only. No model is trained.

**Question:** is the long-run error of a property of the rolled-out liquid equal to what the model's mistake adds to that property at each step, added up over the time the true liquid takes to forget such an addition?

**The rule in words.** Call the "pump" of a property the average amount that one model step changes the property by, compared with one exact step from the same state. Call the "memory" of a property the number of steps for which the true liquid still shows a disturbance of it. A property that the true liquid forgets after 3 steps can only ever hold about 3 steps' worth of pump. A property that it remembers for 500 steps holds about 500 steps' worth. So: long-run error = pump times memory. With several properties that feed each other (hot vibrations warm up rotations, and so on) the single memory number becomes a small table, called G below, and the rule reads: long-run error of every property = G applied to the pumps.

The rule is exact, not a guess, when the memory is the full "total future excess" of a property (for step rules that each settle into a long-run state; Schweitzer 1968). What this card tests is the cheap version: the memory read off the natural fluctuations of exact dynamics, using seven properties only. That version can fail even though the exact statement is true.

**Three things are measured, each from different data:**

1. *Measured long-run error.* The mean of each property over 50 to 100 ps of the rollout, minus its long-run mean in exact dynamics from the same start (so at the same total energy), run by run.
2. *Pump.* For every step k of the rollout: take the rollout's own state at step k, run 16 fs of exact dynamics from it, and compare the properties of that state with the properties of the rollout's own state at step k+1. Average over all steps from 10 ps on and all runs.
3. *Memory table G.* From exact dynamics alone (no model): how strongly each property n steps later is still correlated with each property now, added up over n = 0 to N steps. Headline N = 1,250 steps (20 ps); 62, 125, 310 and 625 are reported too.

Prediction of the rule = G applied to the pumps (2 and 3). It is compared with 1. Nothing in 2 or 3 uses the long-run means of the rollout, so the comparison is not circular.

**The seven properties** (of one box of 64 molecules, after removing the motion of the box as a whole):

| Name | What it is |
|---|---|
| trans_K, rot_K, vib_K | temperature of the molecules moving as a whole, of their turning, and of their internal vibration |
| H_minus_O_K | temperature of the hydrogens minus temperature of the oxygens (the main property) |
| stretch_K, bend_K | energy stored in the O-H bonds and in the H-O-H angle, per molecule, in kelvin (the intramolecular terms of q-TIP4P/f) |
| near_O | number of other oxygens between 2.65 and 2.90 A of an oxygen (the first peak of the oxygen-oxygen distances) |

Two combinations are reported as well: the temperature of all atoms, and the total intramolecular energy.

**Model:** flashmd_water16_scratch (E00): 16 fs per step, trained on all 8,960 water training frames, one seed. Rolled out with the energy correction only (after each step all momenta are rescaled so that the total energy, with the exact q-TIP4P/f potential, is unchanged), no thermostat: the "Energy correction" arm of E28.

**Tested on:** the 28 water test runs (the same liquid at 300 K as training; runs never seen in training). Each rollout starts from the first frame of a test run: 6,250 steps, 100 ps.

Varied: nothing (one model, one rollout set-up). This card compares a prediction with a measurement, not arms.
Matched: prediction and measurement use the same 28 starts and the same total energy run by run.
Fixed: the seven properties, the lags, the windows (rollout 50 to 100 ps; pump from 10 ps on), the model, the rule below. All fixed here before the runs.

**Predictions (confidence):**

- P1, control: the pump of exact dynamics against itself (the earlier exact reference file of E28 put through the same code) is zero for every property, to within rounding (95%). If not, the code is wrong and nothing else is read.
- P2: the longest memory in the table (largest eigenvalue of G at 1,250 steps) is between 100 and 900 steps, that is 1.6 to 14 ps (60%). Below 100 would mean the liquid forgets these properties too fast for a 10 K error to build up from a small pump. Above 900 would mean 20 ps of lags is too short to see the whole memory.
- P3, main: for the hydrogen-minus-oxygen temperature, the prediction has the same sign as the measured error and lies within a factor of 1.5 of it (for a measured +10.3 K: between +6.9 and +15.5 K), with a 95% interval that excludes zero (45%).
- P4: every property whose measured error is more than 3 standard errors from zero gets a predicted error of the same sign (40%).
- P5: over the first 0.5 ps, the direct estimate (below) and the estimate from fluctuations agree within 2 standard errors for the main property (50%). This is a weak test: the direct estimate is expected to be noisy.

**Measure and rule (decided in advance).** Primary measure: predicted against measured long-run error of H_minus_O_K, headline lag 1,250 steps. Uncertainty from resampling the 28 runs (1,000 times).
- *Holds:* the prediction is within a factor of 1.5 of the measured value and its 95% interval excludes zero.
- *Fails:* the 95% interval of the prediction lies wholly outside a factor of 2 of the measured value (this includes a prediction of the wrong sign).
- *Undecided:* anything else. Then the card says so and stops. Any extension gets a new card.
- If it fails: the idea is dropped as a basis for a training loss (the agreed plan). The write-up then says only that this seven-property version of the rule does not predict the error here.
- If it holds: one to two weeks on the training fix on one water model, under a new card.

**Controls.**
- Works: (a) in the self-test, a toy of light and heavy particles where the answer is known: the code's prediction must match the measured error; (b) on the cluster, P1.
- Fails: (a) in the self-test, the same toy with the memory taken from a system that forgets three times faster must give a wrong prediction; (b) on the real data, the prediction with no memory at all (lag 0, the pump alone) must be far too small. If it is not, the "lifetime" part of the rule is doing nothing.

**Second, direct estimate (for P5).** For 3,136 of the pairs: run exact dynamics for 31 more steps from the rollout's state k+1 and from the exact state after step k, and add up the difference of each property along the two paths. This uses no approximation, but the two paths drift apart through chaos, so its noise grows quickly with time.

**Assumptions, and how we would notice each is wrong:**

1. *Seven properties are enough to carry the memory.* If the true "total future excess" depends on something not in the list, the prediction is off even though the exact rule holds. Noticed by: P3 failing while P5 (which needs no such assumption) disagrees with the fluctuation estimate; and by the prediction changing a lot when lags are added.
2. *20 ps of lags is enough.* Noticed by: the prediction still rising between 625 and 1,250 steps (reported), and P2.
3. *The rollout has settled by 50 ps, and its one-step mistakes from 10 ps on are those of the settled state.* Noticed by: the measured error against time (reported in blocks of 2.5 ps), and the pump of the first 2 ps against the pump after 10 ps (both reported).
4. *The long-run mean of a property in exact dynamics depends on the run only through its total energy.* Used to estimate the means that the correlations are taken around (a straight line in the energy through the 28 run means, instead of each run's own mean, which is known to make the memory come out too short: 7% too short in the self-test at 300 lags, more at longer lags). Noticed by: the same prediction with each run's own mean (reported); the two should differ by about the known amount, not more.
5. *The rollout stays on the same energy as the exact run.* Total energy: yes, by the energy correction. Total momentum: no. In E28, 0.7% of the kinetic energy of the rollout was the box moving as a whole, which the exact runs do not have. Expected effect: about 1 K less in the all-atoms temperature, almost nothing in H_minus_O_K. Noticed by: the share of kinetic energy in whole-box motion (reported).
6. *One-step comparisons at different times and runs are independent enough for the standard errors.* Handled by resampling whole runs, not single steps.
7. *The exact code here is the dynamics that made the data.* Checked in the run itself: the stored frame at 16 fs is reproduced and the total energy drifts by less than 1 meV per molecule per 100 ps (the checks of eval/exact_reference_water.py).

**Runs and cost.** All on torrnode7, in a separate copy of the repository (/storage3/lauren/code/jepa_pump), so that nothing is written into the main working tree. No training.

| Step | What | Where | About |
|---|---|---|---|
| A | exact dynamics from the 28 starts for 200 ps, properties at every 16 fs step | 28 processor cores | 50 min |
| B | the E28 energy-corrected rollout again, with every step saved (eval/rollout_water.py, unchanged, with --conserve_energy --save_every 1) | one GPU | 40 min |
| C | pump on all 175,000 pairs of B, and the direct estimate for 3,136 of them | 56 processor cores | 25 min |
| D | P1: pump on the pairs of the E28 exact reference file | 56 processor cores | 2 min |
| E | comparison and figure | one core | 5 min |

Cost: about 45 processor-core hours and under 1 GPU hour.

Code: eval/pump_lifetime_water.py (new; self-test with `python eval/pump_lifetime_water.py --selftest`). B uses eval/rollout_water.py as reviewed for E28. The saved rollout of E28 itself cannot be used for the pump: it holds consecutive states for only about 6,900 pairs, and about 100,000 are needed to see a pump of a few hundredths of a kelvin per step.

## Result
(not run yet)

## Assumptions check
(not run yet)

## Next
(not run yet)
