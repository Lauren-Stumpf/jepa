# Pump times lifetime: can the long-run errors of the rolled-out water model be predicted from its one-step mistakes?

Status: done (run and read 26 Dec 2026). Verdict by the rule below: fails. Agreed in conversation on 23 Dec 2026 ("okayrun all that", in reply to the plan: first test the rule on the water rollouts; only if it holds, try a training fix on one water model; then decide). Every prediction below was written and committed before any run of this card (first version 1ecbd56 on 23 Dec; the version that was run, after two independent reviews, c4126d0 on 24 Dec).

**Why this exists.** A model that takes long steps (16 fs here) makes a small mistake at every step. Rolled out for 100 ps, some properties end up wrong by a lot and others hardly at all. In E28, with the energy correction, the hydrogens settle about 10 K hotter than they should be relative to the oxygens (+11.9 K, standard error 0.9, against +1.6 K, standard error 1.0, in exact dynamics from the same starts), and the excess builds up over several picoseconds. Nothing we have today says in advance which property will go wrong, or by how much. If a simple rule does, the rule can be turned into a training loss that places the unavoidable one-step error where it does least damage. This card tests the rule only. No model is trained.

**Question:** is the long-run error of a property of the rolled-out liquid equal to what the model's mistake adds to that property at each step, added up over the time the true liquid takes to forget such an addition?

**The rule in words.** Call the "pump" of a property the average amount that one model step changes the property by, compared with one exact step from the same state. Call the "memory" of a property the number of steps for which the true liquid still shows a disturbance of it. A property that the true liquid forgets after 3 steps can only ever hold about 3 steps' worth of pump. A property that it remembers for 500 steps holds about 500 steps' worth. So: long-run error = pump times memory. With several properties that feed each other (hot vibrations warm up rotations, and so on) the single memory number becomes a small table, called G below, and the rule reads: long-run error of every property = G applied to the pumps.

The rule is exact, not a guess, when the memory is the full "total future excess" of a property (for step rules that each settle into one long-run state; Schweitzer 1968). What this card tests is the cheap version: the memory read off the natural fluctuations of exact dynamics, using seven properties only. That version can fail even though the exact statement is true.

**Three quantities are measured:**

1. *Measured long-run error.* The mean of each property over steps 3,126 to 6,250 of the rollout (50 to 100 ps), minus its long-run mean in exact dynamics from the same start (so at the same total energy; mean from 50 ps to the end of the 200 ps exact run), run by run.
2. *Pump.* For every step k of the rollout: take the rollout's own state at step k, run 16 fs of exact dynamics from it, and compare the properties of that state with the properties of the rollout's own state at step k+1. Average over all steps from step 650 (10.4 ps) on and all runs.
3. *Memory table G.* From exact dynamics alone (no model): how strongly each property n steps later is still correlated with each property now, added up over n = 0 to N steps. Headline N = 1,250 steps (20 ps); 62, 125, 310 and 625 are reported too.

Prediction of the rule = G applied to the pumps (2 and 3). It is compared with 1. Quantities 1 and 2 come from the same rollout, but 1 uses only its long-run means and 2 only differences over single steps; 3 uses no model at all. So the comparison is not circular.

**What a "holds" would show, and what it would not (added after the review).** In a rollout that has settled, the average of a property no longer changes. So what the model adds per step must equal what exact dynamics takes back per step at those same states: the pump measured on the rollout's own states is, exactly, how fast exact dynamics pulls each property back there. The comparison on this card therefore tests the *memory* half of the rule: whether these seven properties, with the table G read off natural fluctuations, describe how the true liquid relaxes when it is displaced the way this model displaces it. If they do, prediction equals measurement, whatever the model.
- A "holds" shows that G is good enough to turn per-step pumps into long-run errors for this liquid.
- A "holds" does not yet show that the pump measured on *true* states (which is all a training loss can use) is the same as the pump on the rollout's own states. The only evidence here is the pump of the first 2 ps of the rollout against the pump after 10 ps (both reported, no rule: about 3,500 pairs in the first 2 ps are too few for one). The proper check needs the model stepped once from many true states, and is the first thing to do if this card holds (see Next). The exact run of this card saves every state so that this check needs no further exact dynamics.

**The seven properties** (of one box of 64 molecules, after removing the motion of the box as a whole):

| Name | What it is |
|---|---|
| trans_K, rot_K, vib_K | temperature of the molecules moving as a whole, of their turning, and of their internal vibration |
| H_minus_O_K | temperature of the hydrogens minus temperature of the oxygens (the main property) |
| stretch_K, bend_K | energy stored in the O-H bonds and in the H-O-H angle, per molecule, in kelvin (the intramolecular terms of q-TIP4P/f) |
| near_O | number of other oxygens between 2.65 and 2.90 A of an oxygen (the first peak of the oxygen-oxygen distances) |

Two combinations are reported as well: the temperature of all atoms, and the total intramolecular energy.

**The measured error here will not be E28's +10.3 K (added after the review).** E28's table counted the motion of the box as a whole as part of each atom's temperature. The rollout's box drifts (0.7% of its kinetic energy in E28), exact dynamics' box does not, and the heavy oxygens carry most of that drift. With the drift removed, as here, the oxygens of the rollout come out about 5 K colder than in E28's table. If E28 repeats, the measured error of H_minus_O_K on this card is about +14 to +16 K. E28's own definition is reported next to it for comparison. The rule below is relative to whatever is measured.

**Model:** flashmd_water16_scratch (E00): 16 fs per step, trained on all 8,960 water training frames, one seed. Rolled out with the energy correction only (after each step all momenta are rescaled so that the total energy, with the exact q-TIP4P/f potential, is unchanged), no thermostat: the "Energy correction" arm of E28.

**Tested on:** the 28 water test runs (the same liquid at 300 K as training; runs never seen in training). Each rollout starts from the first frame of a test run: 6,250 steps, 100 ps.

Varied: nothing (one model, one rollout set-up). This card compares a prediction with a measurement, not arms.
Matched: prediction and measurement use the same 28 starts and the same total energy run by run.
Fixed: the seven properties, the lags, the windows, the model, the rule below. All fixed here before the runs.

**Predictions (confidence):**

- P1, control: the pump of exact dynamics against itself (the earlier exact reference file of E28 put through the same code, direct estimate included) is zero for every property: largest size below 1e-6 (95%). If not, the code is wrong and nothing else is read.
- P2: the longest memory in the table (largest eigenvalue of G at 1,250 steps) is between 100 and 900 steps, that is 1.6 to 14 ps (60%). Below 100 would mean the liquid forgets these properties too fast for a large error to build up from a small pump. Above 900 would mean 20 ps of lags is too short to see the whole memory.
- P3, main: for the hydrogen-minus-oxygen temperature, the prediction has the same sign as the measured error and lies within a factor of 1.5 of it (for a measured +15 K: between +10 and +22.5 K), with a 95% interval that excludes zero (45%).
- P4: every property (the seven and the two combinations) whose measured error is more than 3 standard errors from zero gets a predicted error of the same sign (40%).
- P5: for the main property, summed over the first 0.5 ps (32 terms), the direct estimate (below) and the estimate from fluctuations for the same pairs differ by less than 2 standard errors of their run-by-run difference (50%). This is a weak test: the direct estimate is expected to be noisy.

**Measure and rule (decided in advance).** Primary measure: predicted against measured long-run error of H_minus_O_K, headline lag 1,250 steps. Uncertainty from resampling the 28 runs (1,000 times); measured error, pump and memory table are resampled together.
- *No verdict:* the measured error is less than 3 standard errors from zero, or a number is not finite.
- *Holds:* the prediction is within a factor of 1.5 of the measured value and its 95% interval excludes zero.
- *Fails:* the 95% interval of the prediction lies wholly outside a factor of 2 of the measured value (this includes a prediction of the wrong sign).
- *Undecided:* anything else. Then the card says so and stops. Any extension gets a new card. The review's estimate is that the memory table alone has a spread of about 11% of its value at 1,250 lags, and that pumps of fast properties add to the interval through the off-diagonal entries, so "undecided because the interval is wide" is a plausible outcome and would not count against the rule.
- If it fails: the idea is dropped as a basis for a training loss (the agreed plan). The write-up then says only that this seven-property version of the rule does not predict the error here.
- If it holds: see Next.

**Controls.**
- Works: (a) in the self-test, a toy of light and heavy particles where the answer is known: the code's prediction must match the measured error; (b) on the cluster, P1.
- Fails: (a) in the self-test, the same toy with the memory taken from a system that forgets three times faster must give a wrong prediction; (b) on the real data, the prediction with no memory at all (lag 0, the pump alone) must be far too small. If it is not, the "lifetime" part of the rule is doing nothing.

**Second, direct estimate (for P5).** For 3,136 of the pairs (every 50th step from step 650, all runs): run exact dynamics for 31 more steps from the rollout's state k+1 and from the exact state after step k, and add up the difference of each property along the two paths. This uses no approximation other than stopping at 0.5 ps, but the two paths drift apart through chaos, so its noise grows quickly with time.

**Assumptions, and how we would notice each is wrong:**

1. *Seven properties are enough to carry the memory.* If the true "total future excess" depends on something not in the list, the prediction is off even though the exact rule holds. Noticed by: P3 failing; P5; the prediction changing a lot when lags are added; and a "closure check" from exact dynamics alone (G times one minus the one-step table would be the identity if the seven properties carried all the memory between them; reported, noisy, no rule).
2. *20 ps of lags is enough.* Noticed by: the prediction still rising between 625 and 1,250 steps (reported), and P2.
3. *The rollout has settled by 50 ps, and its one-step mistakes from 10 ps on are those of the settled state.* Noticed by: the measured error against time (reported in blocks of 2.5 ps), and the pump of the first 2 ps against the pump after 10 ps (both reported).
4. *The long-run mean of a property in exact dynamics depends on the run only through its total energy.* Used to estimate the means that the correlations are taken around (a straight line in the energy through the 28 run means, instead of each run's own mean, which is known to make the memory come out too short: 7% too short in the self-test at 300 lags; the review's estimate for this run is 20% with own means and 1.4% with the line). Noticed by: the same prediction with each run's own mean (reported); the two should differ by about the known amount, not more.
5. *The rollout stays on the same energy as the exact run.* Total energy: yes, by the energy correction. Total momentum: no (see above). Expected effect: about 1 K less in the all-atoms temperature, almost nothing in H_minus_O_K once the box motion is removed. Noticed by: the share of kinetic energy in whole-box motion (reported).
6. *One-step comparisons at different times and runs are independent enough for the standard errors.* Handled by resampling whole runs, not single steps.
7. *The exact code here is the dynamics that made the data.* Checked in the run itself: the stored frame at 16 fs is reproduced and the total energy drifts by less than 1 meV per molecule per 100 ps (the checks of eval/exact_reference_water.py). The long-run mean of H_minus_O_K in exact dynamics should come out near +3.9 K (the offset that zero total momentum gives for 64 molecules, worked out in E28).

**Runs and cost.** All on torrnode7 (36 processor cores, 8 GPUs), in a separate copy of the repository (/storage3/lauren/code/jepa_pump), so that nothing is written into the main working tree. No training.

| Step | What | Where | About |
|---|---|---|---|
| A | exact dynamics from the 28 starts for 200 ps, properties at every 16 fs step, every state saved | 28 processes | 50 min |
| B | the E28 energy-corrected rollout again, with every step saved (eval/rollout_water.py, unchanged) | one GPU | 40 min |
| C | pump on all 175,000 pairs of B, and the direct estimate for 3,136 of them | 36 processes | 40 min |
| D | P1: pump and direct estimate on the pairs of the E28 exact reference file (while A and B run) | 6 processes | 15 min |
| E | comparison and figure | one process | 5 min |

Cost: about 45 processor-core hours and under 1 GPU hour. Disk: about 6 GB.

Commands, in the order run (OUT=/storage3/lauren/code/jepa_pump/results/pump_lifetime, E28=/storage3/lauren/code/jepa/results/eval/e28; 1, 3, 4 and 5 from /storage3/lauren/code/jepa_pump after `source /storage3/lauren/code/jepa/env_train.sh` and with OMP_NUM_THREADS=1; 2 from /storage3/lauren/code/jepa):

1. `python eval/pump_lifetime_water.py exact --like $E28/rollout_energy.npz --compare $E28/exact_reference.npz --n_steps 12500 --save_states --workers 28 --out $OUT/exact_features.npz`
2. `CUDA_VISIBLE_DEVICES=0 python eval/rollout_water.py results/runs/flashmd_water16_scratch/model.pt configs/flashmd_water16_scratch.yaml --conserve_energy --save_every 1 --out $OUT/rollout_energy_every_step.npz`
3. `python eval/pump_lifetime_water.py pump --rollout $E28/exact_reference.npz --zero_control --kick_steps 31 --kick_from 0 --kick_every 1000 --workers 6 --out $OUT/pump_control_exact.npz`
4. `python eval/pump_lifetime_water.py pump --rollout $OUT/rollout_energy_every_step.npz --kick_steps 31 --kick_from 650 --kick_every 50 --workers 36 --out $OUT/pump.npz`
5. `python eval/pump_lifetime_water.py analyse --exact $OUT/exact_features.npz --rollout $OUT/rollout_energy_every_step.npz --pump $OUT/pump.npz --out $OUT/result.json --tested_on "28 water test runs (same liquid as training, runs never seen); flashmd_water16_scratch, one seed; energy correction, no thermostat"`

Code: eval/pump_lifetime_water.py (new; self-test with `python eval/pump_lifetime_water.py --selftest`). B uses eval/rollout_water.py as reviewed for E28. The saved rollout of E28 itself cannot be used for the pump: it holds consecutive states for only 248 steps per run (6,944 pairs), and about 100,000 are needed to see a pump of a few hundredths of a kelvin per step.

**Review.** The code and this card were reviewed by an independent agent before any run (23 to 24 Dec): the estimator, the properties, the pairing of states and the rule were checked against independent recomputation and no error was found; 45 deliberate faults were put into a copy and the self-test caught 25. Fixes made after it: this card's wording on what a "holds" shows and on the measured value; arguments checked before the long computations start; a stated limit for P1; a rollout that stops early now stops the analysis; "no verdict" when the measured error is unclear; P4, P5 and the closure check computed by the code; the self-test extended to the faults it had missed (constants against the published force field, lags, windows, percentiles, block alignment). A second review of the changes found no fault in them (five minor points: one more self-test gap, closed; process counts brought down to the 36 cores; P4 made explicit). experiments/pump_lifetime/run_all.sh runs the five commands below in order, with 1, 2 and 3 side by side, so that the run does not depend on a connection staying open.

## Result

Run on 26 Dec 2026 on torrnode7 (GPU 0 for the rollout only, up to 36 processor cores, 1 hour 38 minutes), from commit c4126d0. The numbers and the logs are in results/pump_lifetime/ (result.json, per_run.json and the logs of each step). The large files stay on the cluster, in /storage3/lauren/code/jepa_pump/results/pump_lifetime/. The figure is pump_lifetime_result.png (sent in the conversation; the repository does not keep .png files).

Tested on: the 28 water test runs (the same liquid at 300 K as training; runs never seen in training). Model flashmd_water16_scratch, one seed, 16 fs per step, energy correction, no thermostat. Numbers in brackets are standard errors over the 28 runs.

**Verdict by the rule written above: fails.** Over 50 to 100 ps, the hydrogen-minus-oxygen temperature of the rollout is 13.8 K (0.9) above that of exact dynamics. The rule predicts 2.2 K (0.8) below, with a 95% interval from 3.7 to 0.6 K below: the wrong sign. The measured error is above zero in 27 of the 28 runs.

| | Predicted before the run | Found | |
|---|---|---|---|
| P1 | zero | exactly 0 for every property, over 6,944 pairs and 196 pairs followed for 0.5 ps | held |
| P2 | longest memory between 100 and 900 steps | 114 steps (1.8 ps) | held |
| P3 (main) | within a factor of 1.5 of the measured error | -2.2 K against +13.8 K | failed |
| P4 | same sign for every clear error | same sign for 2 of 9 (molecules turning; energy in O-H bonds) | failed |
| P5 | direct and fluctuation estimates agree within 2 standard errors | they differ by 0.5 K (2.8) | held, but says nothing: the direct estimate is -2.0 K with a standard error of 2.9 |

All nine properties. "Measured error" is the rollout minus exact dynamics over 50 to 100 ps. "Pump" is what one model step changes compared with one exact step from the same state, averaged over 156,800 steps from 10.4 ps on. "Predicted error" is the memory table (summed over 20 ps) applied to the pumps.

| Property | Exact dynamics | Measured error | Pump per 16 fs step | Predicted error |
|---|---|---|---|---|
| Whole molecules moving (trans_K) | 301.8 K | -7.9 (0.7) | +0.070 (0.005) | +0.8 (0.5) |
| Molecules turning (rot_K) | 301.1 K | -4.3 (0.6) | -0.286 (0.006) | -3.5 (0.4) |
| Bond vibration (vib_K) | 299.8 K | +22.5 (1.1) | +0.054 (0.005) | -0.0 (1.2) |
| Hydrogens minus oxygens (H_minus_O_K) | 2.8 K | +13.8 (0.9) | -0.115 (0.004) | -2.2 (0.8) |
| All atoms | 300.9 K | +3.5 (0.3) | -0.054 (0.004) | -0.9 (0.3) |
| Energy in O-H bonds (stretch_K) | 597.5 K | +42.5 (2.2) | -0.102 (0.030) | +1.0 (2.3) |
| Energy in H-O-H angles (bend_K) | 205.0 K | +3.0 (0.4) | -0.036 (0.011) | -1.6 (0.3) |
| All energy inside molecules | 1252.2 K | +79.3 (3.9) | -0.057 (0.031) | -0.6 (4.1) |
| Near oxygens (near_O) | 2.276 | +0.054 (0.004) | +0.0001 | -0.007 (0.003) |

What these numbers show:

1. **The rule works for the one property the liquid forgets quickly.** Molecules turning: predicted 3.5 K too cold, measured 4.3 K too cold. That error is there from the first 2.5 ps (5.9 K too cold) and stays.
2. **It misses the properties that hold most of the error, which are the bond vibrations.** The energy inside the molecules of the rollout is 79 K per molecule above exact dynamics; the rule predicts 0.6 K below (4.1). The hydrogen-minus-oxygen error goes with it.
3. **That energy is still growing at the end of the rollout.** Energy inside molecules, rollout minus exact: +31 K in the first 2.5 ps, +62 K at 10 to 30 ps, +83 K at 50 to 70 ps, +96 K at 70 to 90 ps. Over the same times whole molecules moving goes from +1 K to -9 K. So the rollout had not settled by 50 ps.
4. **Exact dynamics does not take that energy back at a rate that can be measured.** Started from the rollout's own states, one exact step changes the energy inside molecules by +0.06 K (0.03). To drain 79 K with the longest memory in the table (1.8 ps), it would have to be -0.70 K per step. So in this liquid extra bond-vibration energy lasts far longer than the memory table says.
5. **Where the energy sits.** Per molecule, in kelvin: kinetic energy +15.7, energy stored in bonds and angles +45.5. The energy correction holds the total fixed, so the energy between molecules is 61 K lower. In temperatures: bond vibration 22.5 K hot, whole molecules moving 7.9 K cold, turning 4.3 K cold.

One reading that is not tested here: a bond vibration is mostly hydrogen motion, so hot bond vibrations would show up as hydrogens hotter than oxygens.

## Assumptions check

1. *Seven properties are enough to carry the memory:* did not hold. The closure check should give 1 for each property and gives 1.3, 10.8, 38.5, 1.4, 27.3 and 4.0 for the six properties in kelvin. Finding 4 says the same from the rollout's side.
2. *20 ps of lags is enough:* the prediction for the main property is -1.9 K with 1 ps of lags and -2.2 K with 20 ps, so more lags of this table would not change it. The table itself is what is wrong (1).
3. *The rollout has settled by 50 ps:* did not hold for the vibration properties (finding 3). It held for molecules turning. The pump of the first 2 ps against the pump from 10.4 ps on: hydrogens minus oxygens -0.100 (0.016) against -0.115 (0.004); turning -0.333 (0.022) against -0.286 (0.006); energy inside molecules +0.15 (0.11) against -0.06 (0.03).
4. *Long-run means from the line in the energy:* with each run's own mean the prediction is -1.8 K instead of -2.2 K. Not the cause.
5. *Same energy as the exact run:* 0.59% of the rollout's kinetic energy is the box moving as a whole (E28: 0.7%). With that motion left in, as in E28's table, the hydrogen-minus-oxygen gap of this rollout is +12.2 K (0.9), against +11.9 K (0.9) in E28: this rollout repeats E28.
6. *Independence for the standard errors:* handled by resampling runs; not tested further.
7. *The exact code is the dynamics that made the data:* held. The stored frame at 16 fs is reproduced, the total energy drifts by at most 0.098 meV per molecule over 200 ps, and the first 100 ps are identical to E28's exact reference. The long-run hydrogen-minus-oxygen gap of exact dynamics is +2.8 K (expected near +3.9 K).

Controls: the toy in the self-test worked and its wrong-memory version failed, on the cluster as well. P1 held. The prediction with no memory (the pump alone) is -0.1 K, far too small, as it must be.

## Next

By the plan agreed before the run, the idea is dropped as a basis for a training loss in this form: no training fix, and no check on true states. The first version of this section, written before the run, covered only the case where the card holds.

What the run leaves for the work on how these rollouts fail (one model, one seed, the energy-correction set-up only):
- a split of the rollout's error by kind of motion: bond vibrations hot, whole-molecule motion cold, and still moving apart at 100 ps;
- a property whose error is predicted from one-step mistakes (turning), and one that is not (bond vibration);
- every state of a 100 ps rollout and of 200 ps of exact dynamics from the same 28 starts, saved on the cluster.

Not started, each would need a new card and a go-ahead:
- how long exact dynamics really takes to give back extra bond-vibration energy (exact dynamics started from the rollout's states at 100 ps, which are saved). This would say whether "pump times lifetime" with the true lifetime explains the +79 K;
- whether the thermostat arms of E28 show the same build-up of bond-vibration energy.
