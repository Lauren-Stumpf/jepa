# How experiments are run here

One folder per experiment, `experiments/E<nn>/`, holding:

- `card.md`: written and agreed **before** anything runs. The result and assumption check are filled in afterwards.
- `runs.txt`: the runs, read by `scripts/launch_runs.sh`.

Agreeing a card is the go-ahead to run its runs on the cluster.

## Principles

1. **Three kinds of setting.** Each setting is either the one thing **varied** between arms, something **matched** so every arm gets a fair chance (training steps, compute, tuning), or **fixed**.
2. **Predict before running.** Write the result expected if the hypothesis is true, the result that would show it is false, and how confident we are.
3. **Rival hypotheses, one deciding test.** Prefer the experiment whose outcome separates the explanations over one that fits all of them.
4. **Controls both ways.** One run that must work and one that must fail. If either misbehaves, the set-up is broken, not the hypothesis.
5. **Know the noise first.** The spread between seeds is measured before a difference is read.
6. **Decision rule in advance.** The primary measure and the difference that counts are written down before the result is seen.
7. **Look at the raw thing.** Individual molecules, atoms and curves, not only averages.
8. **Try to break our own result.** For each finding, run the cheapest check that could overturn it.
9. **Most information per hour first.** If no result would change what we do next, the run is not worth making.

## Where results are

In the Weights and Biases project **jepa-flashmd-experiments**:

- **Group** = experiment (E00, E01, ...). **Job type** = arm (baseline, plain, ...).
- Each experiment has one run with job type **summary**. Its page shows the card, the bar charts by arm (mean, seeds, spread, percentage against the reference arm), the learning curves, and a table.
- Only valid runs are kept. A run that fails, or is restarted from scratch, is deleted automatically.
- The old project, jepa-flashmd, is left as it was.

## Card template

```
# E<nn>: <short title>

Status: proposed | agreed | running | done
Question: <one sentence>
Hypothesis: <what we believe and why>
Prediction (confidence): <number expected if true>; <what we would see if false>; <how sure, in %>
Varied: <the one setting that differs between arms>
Matched: <what is made fair for each arm>
Fixed: <everything else>
Controls: works: <run that must succeed>; fails: <run that must fail>
Assumptions: <each, with how we would notice it is wrong>
Measure and rule: <primary measure, seeds, difference that counts>
Runs: <list, or see runs.txt>; cost: <GPU hours>

## Result
<figure in the summary run; numbers; supported or not>

## Assumptions check
<which held, which did not>

## Next
<what this result makes us do>
```

## Rule added 17 Nov 2026: say what it was tested on

Every card and every results table states which frames a number was measured on and whether the model had seen that system: for water, validation and test frames are the same liquid as training (other runs); for organic, they are molecules never seen in training. A comparison between water and organic runs organic both ways (seen molecules and unseen molecules). A probe that finds nothing shows only that a linear read-out failed, not that the information is absent.

## Rule added 18 Nov 2026: what each arm gets

Every card that compares arms has this table before anything is launched:

| Arm | Frames seen | Labels seen | Total optimiser steps | Compared with | Tested on |
|---|---|---|---|---|---|

Under it, one line: what does each compared arm get that the other does not? If the answer is more than the one varied thing, the comparison is not launched. Pretraining brought two hidden extras with it in E01 to E17 (more frames, then more steps); this table would have shown both.

Also: before comparing against a baseline, check that more training no longer improves the baseline. The 100-epoch water baseline was far from finished (E16).

## Index

| Id | Experiment | Status |
|---|---|---|
| E00 | FlashMD baselines on all the labels (organic 8 fs; water 1, 4 and 16 fs) | done (card written afterwards) |
| E01 | Organic, 10% of the labels: five pretraining variants against the baseline | done (card written afterwards) |
| E02 | Organic, all the labels: normalised-target pretraining against the baseline | done (card written afterwards) |
| E03 | Organic, 10% of the labels: freezing the encoder at the start of fine-tuning | done |
| E04 | Water 16 fs, 10% of the labels: five pretraining variants against the baseline | done (card written afterwards) |
| E05 | Hypothesis A: does the water gain last with ten times more training? | done |
| E06 | Hypothesis B: does the water gain come from the regulariser rather than prediction? | done |
| E07 | Organic models on unused frames of the training molecules (seen against new molecules) | done |
| E08 | Where encoder features get their spread, and how much they change over the gap | done |
| E09 | Organic errors split by kind of frame | done |
| E10 | Are the organic runs deterministic and energy-conserving? | done |
| E11 | Water pretraining with no predictor | done |
| E12 | Organic pretraining with pairs 100 fs apart | done |
| E13 | Water pretraining on only the frames the baseline sees | done |
| E14 | Control that must work: full-data organic encoder through the checkpoint route | done |
| E15 | Organic pretraining on only the frames the baseline sees (plain and no predictor) | done |
| E16 | Water: baseline with as many training steps as the pretrained arms | done |
| E17 | Water, all the labels: baseline against pretraining | done |
| E18 | Linear probes: what the encoders hold, organic and water | done |
| E19 | Direction in the features: rotation sensitivity and direction probes | done |
| E20 | Organic, 10% of the labels: is the baseline still improving? (500 epochs) | done (0.0186 against 0.0226: yes, 18% better) |
| E21 | Water, all the labels: baseline with the same total steps as the E17 pretrained arms | done (level: 0.0060 against 0.0061) |
| E22 | Rolling out the water baseline: error growth, error on its own outputs, drift, failure, feature drift | done (cools by 164 K in 100 ps; no worse on its own outputs) |
| E23 | Does pretraining learn slow features, what are they, and does the task need the fast part? | proposed |
| E24 | Organic, labels on 17 molecules, pretraining on all 168: does pretraining help when the unlabelled frames hold more molecules than the labels? | proposed |
| E25 | Three checks on existing models, no training: momentum by intervention, what is constant along an organic run, error by element | proposed |
| E26 | Learning rate of both arms, and a random start with the pretrained weights' sizes: where do the water lead and the organic loss come from? | organic part done (at 0.001 the arms overlap: 0.0207 against 0.0212); rest not run |
| E27 | Water, 10% of the labels, long runs at equal total steps: baseline 2,400 epochs against plain pretrained + 2,000 epochs | done: pretrained 0.0046 (all frames) and 0.0047 (labelled frames only) against 0.0065; control with two learning-rate cycles next |
| E28 | Rolling out the water baseline the way the FlashMD paper does: energy correction and thermostat | done (303 K held for 100 ps with the energy correction alone) |
| E29 | Small molecules with fixed neighbours: does stepping in feature space accumulate less error than stepping in real space? | proposed |

## New series from 30 Nov 2026 (R cards)

On 30 Nov 2026 Lauren set aside every experiment result above. The code, the data and the trained checkpoints are kept; the cards and result files above stay as an archive. Cards R01 onwards do not use any earlier number as known. The rules of this file still apply. Chunks are kept small: one question per card, one chart and one small table per result.

| Id | Experiment | Status |
|---|---|---|
| R01 | Water, 16 fs model, short rollouts with no correction: does error build up as fast as one-step mistakes with unrelated directions would? | done: errors stay proportional for 160 fs; the model's error is 5 to 15% larger than the same mistakes with random direction |
| R02 | Water, same model: a second control with every atom's mistake turned to a random direction. Does the pattern of the mistakes matter? | done: a little (ratios 0.86 to 1.07) |
| R03 | Water: the R01 numbers for three training seeds of the 100-epoch recipe | done: seeds agree to 0.04; twice the one-step error, same build-up ratio |
| R04 | Organic molecules, 8 fs model: error build-up from new states of training molecules and from molecules never trained on | done: mistakes 30 to 90% larger on unseen molecules; build-up ratio 1.1 to 1.4; two open points |
| R05 | Water, saved rollouts of R02: what is the error made of, and are the model's states ordinary? | done: hydrogen error is mostly molecules turned the wrong way, carried by a minority of atoms; states are ordinary over 512 fs except that turning is about 3 K colder |
| R06 | Water: the model's first mistake at seven sizes, then exact steps (Lauren's control) | done: each halving of the first mistake delays reaching 0.1 Å by about 55 fs; an 8 times smaller mistake buys about 140 fs |
| R07 | Water: the four models rolled out for 20 ps with no corrections | done: nothing breaks; energy, the balance between kinds of motion and total momentum drift steadily |
| R08 | Saved rollouts of R02 and R04: three simple signals (hotter or colder, total momentum, which atoms) for water and organic molecules | done: the model loses total energy steadily (water 3 K per atom in 512 fs, organic 47 K in 192 fs) while mistakes with no repeatable part add energy; the organic molecules also gain net speed |
| R09 | Organic molecules: the model rolled out for 5 ps with no corrections | done: each rollout drains or runs away; 8 of 126 break a bond; the whole molecule starts to travel |
| R10 | The published FlashMD model (8 fs) through the organic test of R04, with no corrections | done: it leaves the true path and loses energy faster than ours (212 to 284 K per atom in 192 fs against 29 to 47 K) and keeps total momentum, which ours does not |
| R11 | The published FlashMD models at 1, 4, 8, 16, 32 and 64 fs through the organic test of R04, with no corrections | run on 3 Dec: the 16 fs model is the most accurate; the 1 and 4 fs models are the worst and gain energy; predictions 4 of 8 right |
| R12 | Our own models at other step lengths (water 8, 32, 64 fs; organic 4, 16, 32, 64 fs), same recipe | agreed on 3 Dec; data scripts, configs and starting script written, three rounds of review (the third, 11 Dec: fit to run as they are); nothing run, waits for Lauren's word and free cards; since 15 Dec the organic part is one set of ten step lengths with the vibration chat's six, whose single data run was started on 19 Dec (Lauren: "do data first and then models"); the run ended 20 Dec, two lone flagged training pairs left out on Lauren's decision of 22 Dec, the ten sets written and equal to the pairs of 11 Dec, the eleven trainings started 22 Dec and all finished on 23 Dec (100 epochs, no error); first use of the eleven: R15 |
| R13 | The symplectic FlashMD (a model of our own, and the authors' published ones) and the authors' newer published family, through the same tests | proposed 7 Dec, nothing written or run |
| R14 | Fast vibrations: the error of one step against where a bond or angle is in its cycle, and single bonds and angles through a rollout against the truth and a perfect spring (water 1, 4, 16 fs); the cycle times of the bonds of the organic molecules | water run 10 Dec: the three water models follow the O-H and H-O-H vibrations almost exactly and their one-step error does not depend on the place in the cycle; organic cycle times 11 Dec: C-H 12.1 to 12.3 fs, N-H 10.9 fs, O-H 10.0 fs; the organic graphs with the published models were not run |
| R15 | Does the error add up when the step is as long as one swing of a bond? Models that differ in the step only (12 fs matches C-H, 11 fs N-H; 9 and 15 fs match nothing), part of the set of eleven of R12 | measured 23 Dec on the 126 organic starts (504 rollouts of 300 fs per model): the failure did not show. C-H: the 12 fs model's extra error on the bonds in line with it is −0.0002 ± 0.0018 Å after 10 steps (prediction 1 undecided, not confirmed); N-H and the 11 fs model: +0.0034 ± 0.0051 Å, too few bonds to say (prediction 2 undecided); one-step error grows smoothly with the step, no jump at 11 or 12 fs (prediction 3 held); the 12 fs model is not worse than the 15 fs model over 180 fs (prediction 4 held). A look decided afterwards (reviewed twice, run 23 Dec): the 23 fast C-H bonds that stood out in the 11 fs model are harder in every model (after 10 steps 0.018 against 0.011 Å at 9 fs, 0.031 against 0.013 at 11 fs, 0.037 against 0.018 Å at 15 fs); they lie in 5 molecules, so no reading on an extra of the 11 fs model's own |
| R16 | Do the step models keep the energy, and which bonds do they get wrong? The eleven models of R12 read once more from R15's stored rollouts: total energy and temperature against the truth, error against how far a bond is stretched, error by type of bond against how common the type is in training, and the first bond to break | run 26 Dec on the 126 organic starts after two reviews (the second: fit to run as it is). Energy at 180 fs, model minus truth, per atom: +25 K at 1 fs, 0 at 4 fs, −26 to −42 K from 8 to 16 fs, −74 K at 32 fs, −137 K at 64 fs; the bond error does not show this (flat to 16 fs). The 12 fs model (in line with C-H) lost 15 K less than its neighbours, and so did the 8 fs model (in line with nothing): no support for R15's hypothesis; one trained model per step length. After 10 steps the bonds still swing as far as the true ones but are out of time with them. O-H is the hardest bond type and the first to break (83 of 95 rollouts that came apart; 78 of them in two unseen molecules). Held 8 of 14 scored predictions |
| lean_and_runaways | Which way a one-step mistake points (does it add or remove kinetic energy), the energy one step adds, and what happens when a rollout starts to run away; from saved files, plus one step of our own organic and water models | run 14 Dec. Models lose kinetic energy equal to the energy of their mistake (water, long published steps); short published steps gain it; our full organic model cools only once fed its own output; runaways heat steadily and have larger mistakes from the first step |
| paper_water | The FlashMD paper's water box: the six published models with the paper's two corrections (energy fix, thermostat) and its two smaller steps (random rotation, removal of whole-box motion) on and off, potential, kinetic and total energy recorded at every step, and matching ordinary simulations | written 19 Dec; first review 19 Dec found three faults, repaired; rotation and whole-box-motion switches added on Lauren's word (98 runs); second review found one more, repaired; third look 19 Dec: fit to run (commit b1fa893); Lauren's written yes 19 Dec; first trial 19 Dec failed in all seven runs before any step (i-PI's built-in interface to the potential does not run in the cluster's environment); PET-MAD now reaches i-PI through pet_mad's own calculator; fourth look found one fault (a shared cache folder), repaired; fifth look 19 Dec: fit to run as it is (commit 7e5c48b); second trial 19 Dec: all seven runs as planned, our potential equals the authors' (-951.1802 against -951.1800 eV); the set of 98 runs started 19 Dec 15:25 on torrnode7 card 1; graph script `eval/paper_water_graphs.py` reviewed in four rounds, fit to be used on the results (commit 1e364ff); all 98 runs ended 22 Dec; RESULT: the paper's thermostat-only offsets are NOT reproduced (ours +101, +198, +1 K against +34, +11, -23 K at 1, 4, 16 fs), cause open; without corrections every model leaves 450 K (1, 4 fs heat; 8, 32, 64 fs freeze; 16 fs cools); random rotation changes the outcome; with both corrections the total temperature is right and oxygen and hydrogen are not; rotation tests 23 Dec (nine 5 ps runs, reviewed): the extra heat appears whenever the direction the model sees changes between steps (new rotation, mirror image, or both) and not with one fixed rotation; FOUND 23 Dec: the published files of the 1, 4, 16 and 32 fs models were replaced by different weights on 1 June 2025, a week after the paper's first version, so our runs did not use the files first uploaded with the paper; rerun with the first-upload files not yet done |

Note (16 Nov 2026): in E01, E04, E05, E06, E11 and E12 the pretrained arm was pretrained on all training frames and the baseline saw 10% of them, so those comparisons are confounded with extra data. See notes/decisions.md and experiments/INSTRUCTIONS_E13_E15.md.
