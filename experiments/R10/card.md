# R10: the published FlashMD model on our organic test

Status: approved to run by Lauren, 1 Dec 2026 ("can you do this: run their published model through our test"). Code reviewed by an independent agent; the first review found two problems (exit codes logged wrongly by the run scripts; the spin measure could be dominated by one nearly straight molecule), both corrected, and a second review follows before it runs.

**Why this exists:** R04, R08 and R09 describe how our own organic model deteriorates when it is fed its own output: it leaves the true path, its total energy drains or runs away, the whole molecule starts to travel, and some molecules break. Lauren: "how can we be sure what we're finding out about these models are what they found out in flashmd". This card puts the model published by the FlashMD authors through the same test, to see which of these behaviours belong to FlashMD and which to the way we trained ours.

**Model:** the published "universal" FlashMD model for steps of 8 fs (file flashmd_8fs.pt from the authors' repository lab-cosmo/flashmd; already in the cache on torrnode7). Its authors trained it on dynamics made with PET-MAD 1.0, the force field that also made our organic data, so the exact trajectory is the right reference for it too. Our organic data are the single-molecule part of the authors' own released training file, so the published model was trained on all 42 of our test molecules (notes/decisions.md, 30 Oct: "The released checkpoint was trained on these same structures"). "Seen" and "unseen" below refer to our model's training only; for the published model both groups are molecules it was trained on. The 126 starts are states 50 fs along those trajectories from stored frames.

**Data:** the 126 starts of R04: 63 on 21 molecules our model was trained on (states not in its training) and 63 on 21 molecules our model never saw. Single molecules of 3 to 80 atoms at about 770 K.

**How the model is run:** 24 steps of 8 fs (192 fs), each step taken by the authors' own integrator class with its energy rescaling switched off. No correction of any kind: no energy rescaling, no momentum fix, no thermostat, no random rotation. This is not how the authors run it (they rescale the momenta after every step to restore the energy); the point here is to see what the model does on its own, as we did for ours. The molecule is given to the model exactly as it was given to ours (same box, same masses).

## What is measured

The same direct measures as for our model, each on its own, at every step, for the published model and for our model side by side:
- **Distance from the true position** (Å), for hydrogens and for carbons.
- **Total energy** per atom, as a temperature (K). Exact dynamics keeps it constant.
- **Temperature** (K).
- **Bond lengths** against the true ones (Å).
- **Speed of the molecule as a whole** (Å per ps). Exact dynamics keeps it at 0.
- **Change in the spin of the molecule as a whole** (degrees per ps): the change in angular momentum since the start, turned into a rate of turning with the molecule's moment of inertia. For a nearly straight molecule the turning about its own long axis is left out (an axis with less than 5% of the largest moment of inertia), because a tiny angular momentum there would read as a huge spin. Given as the mean and the median over starts, also for the exact trajectory itself. The exact trajectory need not stay exactly at 0: PET-MAD is not built to be exactly unchanged when a molecule is turned, and the molecule sits in a periodic box.

## Predictions (Claude's, written before the run)

Revised once before the run: the first version assumed the published model might not have seen our molecules. It was trained on all of them, which moves predictions 1, 2 and 5.

Our model's values at 192 fs, for reference: carbons 0.105 Å (seen) and 0.122 Å (unseen) from the true position; total energy −47 K (seen) and −29 K (unseen) per atom; one-step mistake for hydrogens 0.0074 Å (seen) and 0.0095 Å (unseen).

1. On the molecules our model was trained on, the published model's one-step mistake for hydrogens is larger than ours (above 0.0074 Å): 60%. Both models were trained on these molecules; ours on these alone, theirs as a small part of a much larger and more varied set.
2. On the molecules our model never saw (which the published model was trained on), the published model's one-step mistake for hydrogens is smaller than ours (below 0.0095 Å): 65%.
3. The published model also loses total energy: more than 10 K per atom lower than at the start at 192 fs, in both groups of starts (pooled over the atoms of the group): 55%.
4. The published model also sets the whole molecule travelling: more than 0.1 Å per ps at 192 fs (average over starts): 85%. Nothing in its design keeps total momentum.
5. Carbons are further from the true position at 192 fs than with our model on the seen molecules (above 0.105 Å): 55%.
6. No rollout returns a value that is not a number, and no bond reaches twice its true length within 192 fs: 80%.

## Checks of the code
1. Wiring: after one step from a true state the published model is much closer to the true next state than the molecule moved in that step. For hydrogens and for heavier atoms separately: typical position mistake below 0.3 × typical movement, and typical momentum mistake below 0.3 × the typical size of the true momentum.
2. The same state stepped twice gives the same positions and momenta.
3. The masses ASE gives the atoms are the masses the analysis uses.
4. The saved file, read back, holds R04's truth and R04's chains unchanged. The model file's sha256 is recorded.
5. Built-in tests of the bookkeeping and of the spin measure on made-up molecules.
6. The exact trajectory keeps its total energy (the check of eval/energy_saved_organic.py; in R08 the largest change was 3.7 K per atom for one start and 0.43 K for the typical start, against a limit I had set at 0.5 K).

**Cost:** rollout on one graphics card of torrnode7, a few minutes. Total energy on torrnode15 with PET-MAD in worker processes, about 10 minutes.

## Result
(to be filled in)
