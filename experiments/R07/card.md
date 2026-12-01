# R07: push the water models until they break

Status: approved to run by Lauren, 1 Dec 2026 ("yes run those"). Code reviewed by an independent agent before it runs.

**Why this exists:** R01 to R08 looked at the first 512 fs. Over that time the model's one-step mistake keeps its size and its states are ordinary states of the liquid, apart from a small repeatable loss in the turning motion. Lauren: "i think we need to push the model to see where it breaks down". A repeatable mistake, however small, could over a long time move the model into states it was not trained on. This card rolls the models out for 20 ps (1,250 steps of 16 fs) with no corrections and records when, and in what way, they stop behaving like the liquid.

**Models and data:** the main water model (flashmd_water16_scratch, 300 epochs) and the three models of the same recipe trained for 100 epochs (e17_baseline_water16_all_s0, s1, s2; their one-step mistake is about twice as large). 28 starts, one in each test run (same liquid as training; runs never used in training). No correction of any kind: no momentum fix, no energy rescaling, no thermostat, no rotation.

## What is recorded

At long times the model's path cannot be compared with the true path, because any two paths of the liquid separate. Everything here stays meaningful however long the rollout is.

At every step, for the model's state:
- **Total energy** (energy of motion plus the q-TIP4P/f energy of the arrangement). Exact dynamics keeps it constant, so any change is the model's doing.
- **Temperature:** of all atoms, of hydrogens, of oxygens, and of the three kinds of motion (whole-molecule travel, turning, bond vibration).
- **Shape of the liquid:** bond lengths and the angle between the bonds (average, spread, longest and shortest bond), distances to the nearest neighbours, total momentum.

At measured steps (every step for the first 64, then 4 steps in every 16), one exact step from the model's own state, giving the model's mistake at that state:
- **Its size**, for hydrogens and oxygens, positions and momenta. This is Lauren's idea from 1 Dec: "at each step compute the ground truth for one step so we can see how the model error changes for one step across the rollout".
- **How alike it is to the mistakes 1, 2 and 3 steps earlier:** 0 means unrelated, 1 means identical. This is Lauren's check from 1 Dec ("can we check this for the one step error how comparable they are").
- **Two named candidates for the repeatable part:** the share of the true momentum present in the model's step, and the share of the true displacement. 1 means the candidate is absent; below 1 means the model returns too little.

**Breaking:** a start stops being followed when the model returns a value that is not a number, when the force field has no energy for the model's state, or when exact dynamics fails from it. The step and the reason are recorded.

For the first 512 fs the same quantities are computed for the saved exact trajectory from the same starts, as the reference.

## Predictions (Claude's, written before the run)

1. Main model: at least 20 of the 28 rollouts are still followed at 2 ps: 70%. At 20 ps fewer than half are: 55%.
2. The three weaker models stop earlier than the main model (their median stopping time is shorter): 75%. (In R03 their 32-step runs hit a state the force field rejected between 400 and 500 fs, in one of the chains.)
3. Total energy falls: at 1 ps the main model's total energy per atom is more than 2 K below its start (in units of energy per atom divided by 1.5 kB): 55%.
4. The one-step mistake stays within 20% of its starting size for as long as the temperature of all atoms stays within 30 K of its start, and is more than 20% larger at the last measured step before a start stops: 60%. This is the test of "the mistake grows when the model leaves the states it was trained on".
5. How alike successive mistakes are, for hydrogen positions over the first 64 steps: between 0.01 and 0.05 on average. 60%. (The gap between the model and control 1 in R01 corresponds to about 0.02.)
6. The share of the true momentum present is below 1 for hydrogens (average over the first 64 steps below 0.9995): 65%. (R05 found 0.9993 for the first step.)

## Checks of the code
1. The model's first step equals the first step saved by R02 (main model only).
2. One exact step from each start equals the saved truth.
3. The saved truth keeps its total energy over 512 fs (largest change below 0.5 K per atom).

**Cost:** four runs side by side, one graphics card and 16 processors each, about 30 minutes.

## Result

Run on 1 Dec 2026, torrnode7, 12 minutes. All three checks of the code passed (first model step against R02: 5e-10 Å; one exact step against the saved truth: identical; saved truth keeps its total energy to within 0.25 K per atom). Tested on: 28 starts, one in each test run, the same liquid as training, runs never used in training.

**Nothing broke.** All 28 rollouts of all four models were still followed at 20 ps. No model returned a value that is not a number, and the force field and the exact dynamics accepted every state. The longest bond in any rollout of any model was 1.18 Å and the shortest 0.83 Å (the average bond is 0.96 Å).

**What changes instead: four things, all steady.**

1. *The liquid loses energy.* Total energy per atom (÷ 1.5 kB, with the energy of the whole box's drift removed, see point 3):

   | Model | 5 ps | 10 ps | 15 ps | 20 ps |
   |---|---|---|---|---|
   | Main (300 epochs) | −32 K | −68 K | −98 K | −132 K |
   | Weaker, seed 0 | −60 K | −110 K | −140 K | −158 K |
   | Weaker, seed 1 | −67 K | −136 K | −163 K | −186 K |
   | Weaker, seed 2 | −78 K | −120 K | −149 K | −170 K |

   Main model: about 0.1 K per atom at every step for the whole run (0.08 over the first 64 steps, 0.12, 0.10 and 0.10 over the following thirds). Weaker models: about 0.2 K per step until 8 ps, then slowing to about 0.07.

2. *The kinds of motion go out of balance.* All three start near 300 K. At 20 ps (average over the last 1 ps):

   | Model | Travelling | Turning | Bond vibration |
   |---|---|---|---|
   | Main | 255 K | 251 K | 267 K |
   | Weaker, seed 0 | 223 K | 232 K | 322 K |
   | Weaker, seed 1 | 211 K | 225 K | 293 K |
   | Weaker, seed 2 | 216 K | 249 K | 294 K |

   Travelling and turning cool. Bond vibration heats in the weaker models (up to about 350 K within the first 5 ps) and cools least in the main model. Travelling is measured with the drift of the whole box removed.

3. *The whole box starts to travel.* The true box has zero total momentum. In the rollouts the speed of the whole box (total momentum ÷ total mass, average over starts) is, at 5, 10, 15 and 20 ps: main 0.35, 0.50, 0.67, 0.70 Å per ps; seed 0: 0.65, 1.17, 1.66, 2.21; seed 1: 0.74, 1.52, 2.54, 4.10; seed 2: 0.80, 1.27, 1.61, 2.16. For scale, one water molecule at 300 K moves at about 6 Å per ps. The largest value in a single start was 14 Å per ps (seed 1). In each weaker model the 28 starts drift the same way in space: the average of their 28 unit directions has length 0.47, 0.65 and 0.42 (unrelated directions would give about 0.19), along a different axis for each model. For the main model the length is 0.21, no different from unrelated directions. This points to a small fixed push in one direction of space in each weaker model. It has not been tested directly.

4. *The liquid packs slightly tighter,* as a colder liquid does: the average distance from a hydrogen to the nearest oxygen of another molecule goes from 1.98 Å to 1.92 Å (main) and 1.89 Å (weaker).

**The one-step mistake does not grow.** Size of the mistake in hydrogen positions over the first 64 steps and over the last 1 ps: main 0.0044 → 0.0040 Å; weaker 0.0085 to 0.0088 → 0.0073 to 0.0076 Å. It shrinks slightly, as the liquid cools.

**How alike successive mistakes are** (hydrogen positions, first 64 steps; 0 unrelated, 1 identical): main 0.15 one step apart, 0.06 two steps apart, 0.11 three steps apart; weaker 0.19 to 0.21, 0.08 to 0.10, 0.14 to 0.17. For momenta: about 0.06 one step apart in every model.

**The model returns too little momentum, by the square of its mistake.** "Shortfall" = 1 minus the share of the true momentum present in the model's step. "Predicted" = the square of (size of the one-step momentum mistake ÷ size of the momentum). First 64 steps:

   | Model | Hydrogen: predicted | measured | Oxygen: predicted | measured |
   |---|---|---|---|---|
   | Main | 0.00067 | 0.00069 | 0.00028 | 0.00029 |
   | Weaker, seed 0 | 0.00229 | 0.00229 | 0.00100 | 0.00098 |
   | Weaker, seed 1 | 0.00232 | 0.00228 | not computed | 0.00083 |
   | Weaker, seed 2 | 0.00222 | 0.00209 | not computed | 0.00098 |

   Reading: a model trained on squared error returns the average of the futures it cannot tell apart, and an average of momenta is shorter than each of them by this amount. It fits these numbers with nothing adjusted. It has not been tested by changing the model.

**Predictions scored.**
1. Main model, at least 20 of 28 followed at 2 ps: held (28). Fewer than half followed at 20 ps: **failed** (28 of 28).
2. The weaker models stop earlier: **failed** (none stopped).
3. Main model more than 2 K below its starting energy at 1 ps: held (−4.8 K).
4. The mistake keeps its size while the temperature is within 30 K of the start: held. The mistake is larger just before a start stops: could not be tested, nothing stopped. The mistake did not grow even after the temperature had fallen by 45 K.
5. Successive hydrogen mistakes alike by 0.01 to 0.05: **failed** (0.15; they are more alike than I expected).
6. Share of the true momentum below 0.9995 for hydrogens: held (0.9993).

**What I got wrong and what it means.** I expected the models to leave the states they were trained on and then fail. They do not fail within 20 ps: every state is still an ordinary arrangement of water molecules, and the one-step mistake is no larger. What degenerates are the quantities that exact dynamics keeps constant: total energy, the balance between kinds of motion, and total momentum.

**A fault in my measure, found after the run.** The "whole-molecule travel" temperature in `eval/breakdown_water.py` included the drift of the whole box. The numbers above have the drift removed (computed from the saved speed of the box). The saved `summary.json` files hold the uncorrected value. The function was corrected afterwards; R05 and R08 are not affected at the precision they report (the box's drift over 512 fs changes that temperature by less than 0.1 K).

**Not answered here:** why bond vibration heats while travelling and turning cool; why the weaker models slow their energy loss after 8 ps; whether the drift of the box is a fixed push in space (direct test: turn a state, step it, turn it back, compare).
