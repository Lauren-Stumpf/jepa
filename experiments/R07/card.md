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
(to be filled in)
