# R13: the symplectic FlashMD, and the authors' newer published models

Status: proposed, not agreed in detail (7 Dec 2026). Lauren, 3 Dec 2026: "lets make sure we run these, can we also train this version" and "do the different timesteps and also do it for the sympeltic and original flashmd". The original published family is R11 (done). This card is the plan for the rest. Nothing here has been written as code or run.

**Why this exists.** R07 to R11 showed how FlashMD rollouts go wrong when nothing corrects them: they do not keep the total energy, the spin or (in our own models) the total momentum. The FlashMD authors' own later answer is a different kind of model ("Learning the action for long-time-step simulations of molecular dynamics", Bigi and Ceriotti, August 2025). This card puts that model through the same tests.

**What the symplectic model does differently, in words.**
- The model we have studied so far predicts the next positions and momenta directly. Nothing in its construction ties the two predictions together.
- The symplectic model predicts ONE number for a state. The step is then read off from how that number changes when a position or a momentum is nudged (its slopes). Exact dynamics has this same structure: there, the one number is the energy.
- A step built this way keeps a property of exact dynamics that a direct prediction does not have (it is "symplectic"). In practice that is the property which stops a steady drift of the energy.
- The price: the step is defined through the state halfway between the start and the end, and the end is not known yet. So each step is found by repeating the model call until the answer stops changing. The paper uses 4 to 16 repeats per step.

**Question:** does the symplectic construction remove the failures we measured (energy drift, spin drift, the dependence on step length of R11), on our data, with no other corrections?

## What is already there (read on the cluster on 7 Dec, nothing changed)

- Our training environment (metatrain 2026.4.1) already contains the symplectic architecture (experimental.flashmd_symplectic). It learns the one number and takes the step from its slopes. So a model of our own can be trained with the software we have.
- The authors publish two trained symplectic models (steps of 2 fs and 16 fs) and a newer family of direct models (1 to 128 fs). All of these imitate a different force field (PET-OMATPES) from the one that made our organic data (PET-MAD), and need a newer version of the authors' software (flashmd 0.3 or later; we have 0.1.2).

## Part A: a symplectic model of our own

- **Data.** The same pairs as our direct models (water from the stored runs, organic from R12's data), rewritten into the form this model is trained on: the input is the state halfway between the start and the end of a pair, the target is the change of positions and momenta over the pair. A small script, no new simulation.
- **Training.** The same number of optimiser steps as the direct model of the same system. The cost per step is not known (the slopes need a second pass through the network); it is measured on a short pilot run before anything long is started.
- **Running a rollout.** A new piece of code: the repeat-until-settled step, with the number of repeats and the remaining mismatch recorded at every step.
- **Pilot first:** organic 8 fs and water 16 fs, the two cases where we have a direct model, the data and every test already. If the pilot trains and runs, the other step lengths of R12 follow.
- **Tests.** The tests we have: the short tests against exact dynamics (192 fs organic, 512 fs water), the long rollouts (5 ps organic, 20 ps water), and the single-step check.

## Part B: the authors' published symplectic and newer models

- A second software environment next to the two we have (a few GB of disk; nothing existing is changed).
- Downloads: about 0.3 GB per model and 0.8 GB for the force field.
- New exact reference trajectories for our 126 organic starts with the newer force field, because a model has to be judged against the force field it imitates. About 100,000 force evaluations: minutes on the 8 cards of torrnode15.
- Then the R11 test on these models: the newer direct family at 1 to 128 fs, the symplectic models at 2 and 16 fs.
- A caution to keep in mind: our starting states were made with PET-MAD. For another force field they are valid states but not typical ones, so the first few femtoseconds may show the molecule adjusting.

## What each arm is given

| Arm | Trained by | Data it saw | Force field it imitates | Tested on |
|---|---|---|---|---|
| Direct model, ours (R12) | us | our pairs | PET-MAD (organic), q-TIP4P/f (water) | our tests |
| Symplectic model, ours (Part A) | us | the same pairs, rewritten | the same | the same tests |
| Direct models, published original family (R11) | authors | their universal set | PET-MAD | 126 organic starts, 192 fs |
| Direct models, published newer family (Part B) | authors | their universal set | PET-OMATPES | the same starts, new exact reference |
| Symplectic models, published (Part B) | authors | their universal set | PET-OMATPES | the same starts, new exact reference |

The clean comparison is ours against ours (rows 1 and 2): the same data, the same number of optimiser steps, only the construction differs.

## Predictions

Written before each part runs, in this card.

## For Lauren to decide

1. **Order.** My suggestion: Part B's published symplectic 16 fs model first. It needs no training, and within a day it shows whether the symplectic step removes the energy drift on our own test. Then Part A's pilot.
2. **Part A, how many models.** After the pilot: every step length of R12 (seven more trainings, on top of the pilot's two), or only the step lengths where the direct model does best and worst.
