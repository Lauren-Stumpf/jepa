# R10: the published FlashMD model on our organic test

Status: done. Approved to run by Lauren, 1 Dec 2026 ("can you do this: run their published model through our test"). Code reviewed twice by an independent agent before it ran: the first review found two problems (exit codes logged wrongly by the run scripts; the spin measure could be dominated by one nearly straight molecule), both corrected; the second review found nothing blocking.

**Why this exists:** R04, R08 and R09 describe how our own organic model deteriorates when it is fed its own output: it leaves the true path, its total energy drains or runs away, the whole molecule starts to travel, and some molecules break. Lauren: "how can we be sure what we're finding out about these models are what they found out in flashmd". This card puts the model published by the FlashMD authors through the same test, to see which of these behaviours belong to FlashMD and which to the way we trained ours.

**Model:** the published "universal" FlashMD model for steps of 8 fs (file flashmd_8fs.pt from the authors' repository lab-cosmo/flashmd; already in the cache on torrnode7). Its authors trained it on dynamics made with PET-MAD 1.0, the force field that also made our organic data, so the exact trajectory is the right reference for it too. Our organic data are the single-molecule part of the authors' own released training file, so the published model was trained on all 42 of our test molecules (notes/decisions.md, 30 Oct: "The released checkpoint was trained on these same structures"). "Seen" and "unseen" below refer to our model's training only; for the published model both groups are molecules it was trained on. The 126 starts are states 50 fs along those trajectories from stored frames.

**Data:** the 126 starts of R04: 63 on 21 molecules our model was trained on (states not in its training) and 63 on 21 molecules our model never saw. Single molecules of 4 to 80 atoms at about 770 K.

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

Run on 2 Dec 2026. Rollout on torrnode7 (one graphics card, 63 seconds for the 126 rollouts), total energy on torrnode15. Model file sha256 1eacc9e0573ce12bd9b49f3e10d0085161452535294fd901cfa886d3d241ec26; it steps 32 × 0.25 fs. Checks 1 to 5 passed (one-step mistake against movement: hydrogens 0.016 Å against 0.287 Å, heavier atoms 0.003 Å against 0.085 Å; the same state twice: 3e-10 Å; masses equal; saved file unchanged). Check 6, the exact trajectory's own energy: 0.43 K per atom for the typical start and 3.7 K for the worst, above the 0.5 K limit I had set, exactly as in R08; the effects below are 10 to 80 times larger than the worst case.

No correction of any kind was applied. "Seen" and "unseen" refer to our model's training; the published model was trained on all of these molecules.

| At 192 fs | Published, seen | Ours, seen | Published, unseen | Ours, unseen |
|---|---|---|---|---|
| One-step mistake, hydrogens | 0.0169 Å | 0.0072 Å | 0.0152 Å | 0.0092 Å |
| Hydrogens from the true position | 0.61 Å | 0.29 Å | 0.47 Å | 0.30 Å |
| Carbons from the true position | 0.31 Å | 0.105 Å | 0.21 Å | 0.122 Å |
| Total energy per atom (÷ 1.5 kB) | −212 K (−321 to −57) | −47 K (−63 to −36) | −284 K (−366 to −214) | −29 K (−48 to −11) |
| Temperature against the truth | −92 K | −36 K | −150 K | −10 K |
| Speed of the whole molecule | 0.000004 Å per ps | 0.43 Å per ps | 0.000004 Å per ps | 0.65 Å per ps |
| Change of spin, middle start | 51 degrees per ps | 10 | 52 | 16 |
| Bonds to a hydrogen against the truth | −0.008 Å | −0.002 Å | −0.003 Å | +0.001 Å |

The exact trajectory's own change of spin over 192 fs is 3.5 (seen) and 4.4 (unseen) degrees per ps for the middle start. One start in 126 has an axis left out of the spin measure at 192 fs.

**What the published model does on its own.** It leaves the true path about twice as fast as ours on these molecules, and it loses energy about five to ten times as fast: 9 to 12 K per atom at every 8 fs step, roughly half from the energy of motion and half from the energy of the arrangement. It keeps total momentum to rounding error, which ours does not. Its change of spin is larger than ours.

**Bonds.** With the published model one rollout (start 59, molecule 9257, seen) has a bond reach 2.2 times its starting length within 192 fs, and three rollouts pass 1.5 times. With our model one rollout (start 120, molecule 8824, unseen) reaches 2.5 times. No rollout returned a value that is not a number.

**Predictions scored.**
1. Published one-step hydrogen mistake larger than ours on the seen molecules: held (0.0169 against 0.0072 Å).
2. Smaller than ours on the unseen molecules: **failed** (0.0152 against 0.0092 Å).
3. Loses more than 10 K per atom in both groups: held (−212 K and −284 K).
4. Sets the whole molecule travelling by more than 0.1 Å per ps: **failed**. It keeps total momentum to 0.000004 Å per ps.
5. Carbons further from the true position than ours on the seen molecules: held (0.31 against 0.105 Å).
6. No value that is not a number and no bond at twice its length: **failed** on the bond (one rollout, 2.2 times).

**What I got wrong.** I wrote that nothing in the published model's design keeps total momentum. Something does: the total momentum is kept to rounding error. Checked on 2 Dec by reading the code stored inside the model file (flashmd_8fs.pt, module metatrain/experimental/nanopet/model.py): after the network's prediction, the model subtracts the new velocity of the centre of mass and adds back the old one, and does the same for the displacement of the centre of mass (it moves at the old velocity times the time step). It is an explicit correction inside the model, not something learned. Our model (metatrain experimental.flashmd) has no such step. The file also shows that the published model is built on the NanoPET architecture.

**What this means for the question.** Leaving the true path, losing energy and changing the spin are not products of our training: the authors' own model does all three, more strongly, when their corrections are switched off. Gaining total momentum is specific to our model.

**Limits.** 192 fs only. The published model is a general model, ours is trained on organic molecules alone, so "faster" compares a general with a specialised model. Not run: the published model over 5 ps, and the published model with its authors' energy rescaling.
