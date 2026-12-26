# Undoing unphysical errors in learned molecular dynamics

26 December 2026

## Purpose

A learned model that replaces many small simulation steps with one large step (here FlashMD, 16 femtoseconds per step on liquid water) makes a small error at every step. Some of these errors disappear by themselves in later steps. Others pile up. This note asks two things: how other fields pull a drifting simulation back to physically sensible states, and which of those ideas fits our model.

## Evidence from our own run

In the 100 picosecond water rollout of 26 December (28 runs, total energy held exact by FlashMD's energy correction), two errors behave differently.

The temperature of molecular turning is about 6 K too cold on average over the first 2.5 picoseconds and then stays between 4 and 6 K too cold for the remaining time. An error that stops growing is being undone as fast as it is made, so the model does pull turning back, towards a resting value that is slightly wrong.

The temperature of bond vibration is 9 K too hot on average over the first 2.5 picoseconds, 18 K around 20 picoseconds, 24 K around 60 and 27 K around 80. Over the last 10 picoseconds it is 20 K, so it rises for 60 to 80 picoseconds and may then level off (an earlier version of this note said it was still rising at the end, which the last 10 picoseconds do not support). Nothing visibly undoes it within the run. When exact physics was given the rollout's own states for one step each (175,000 states), the energy inside molecules changed by +0.06 K per step (standard error 0.03). Removing the excess within 2 picoseconds would have needed about -0.70 K per step. So exact physics does not quickly take this energy back either.

## Five families of method from other fields

**Put the state back on a known law after every step.** Ordinary molecular simulations reset bond lengths to their fixed values after each step ([Ryckaert 1977](https://doi.org/10.1016/0021-9991%2877%2990098-5)) (not read in full). FlashMD's energy correction belongs here: after each model step it multiplies all momenta by one number so that total energy is unchanged ([Bigi 2025](https://doi.org/10.48550/arXiv.2505.19350)). This only works for a quantity whose correct value is known exactly, and the way of putting it back matters. Rescaling every velocity by one number towards a fixed target is known to move kinetic energy out of vibrations and into whole-molecule movement and turning, the "flying ice cube" ([Harvey 1998](https://doi.org/10.1002/%28SICI%291096-987X%28199805%2919:7%3C726::AID-JCC4%3E3.0.CO;2-S)) (not read in full); ([Braun 2018](https://doi.org/10.1021/acs.jctc.8b00446)). A version that draws its target at random from the correct distribution does not ([Bussi 2007](https://doi.org/10.1063/1.2408420)) (not read in full). The direction in those studies is the opposite of ours (our vibrations gain energy), so this is not a ready explanation, but it shows that a single-number rescale is not neutral.

**Add a term that makes violations fade.** Instead of removing a violation at once, the equations get an extra term that shrinks it over a chosen time. This is used for constraints in mechanics ([Baumgarte 1972](https://doi.org/10.1016/0045-7825%2872%2990018-7)) (not read in full), in simulations of general relativity ([Gundlach 2005](https://doi.org/10.1088/0264-9381/22/17/025)) (not read in full) and for magnetic fields in fluid codes ([Dedner 2002](https://doi.org/10.1006/jcph.2001.6961)) (not read in full).

**Measure the model's own average error and subtract it.** Climate modellers run a coarse model while tying it to a fine-grid run, record the size of the tie at each state, and train a network to reproduce it in free runs ([Watt-Meyer 2021](https://doi.org/10.1029/2021GL092555)) (not read in full); ([Kwa 2023](https://doi.org/10.1029/2022MS003400)). In Kwa 2023 this lowered land temperature and rainfall errors, created a new dry bias in the tropics, and became unstable when winds were corrected as well. Weather forecasting estimates a constant model error from the corrections that accumulate over many forecasts ([Dee 2005](https://doi.org/10.1256/qj.05.137)) (not read in full). In video generation, a small add-on (about 250 times smaller than the model) was trained to cancel the model's drift while the model stayed frozen, which worked because the drift was almost the same from run to run ([Wang 2026](https://doi.org/10.48550/arXiv.2610.25634)).

**Train the model on its own mistakes.** Noise is added to training inputs ([Sanchez-Gonzalez 2020](https://doi.org/10.48550/arXiv.2002.09405)) (not read in full), the model is trained on its own one-step outputs ([Brandstetter 2022](https://doi.org/10.48550/arXiv.2202.03376)) (not read in full), or its rollout states are given corrected labels and added to the training set ([Ross 2011](https://doi.org/10.48550/arXiv.1011.0686)) (not read in full); ([Dai 2026](https://doi.org/10.48550/arXiv.2609.32864)) (not read in full). Lauren counts this family as already done.

**Use a second model that pulls states back to the right distribution.** In fluid dynamics, a second model trained only on states from the true long-run distribution takes small denoising steps between simulator steps, and this kept 10,000-step rollouts stable ([Pedersen 2025](https://doi.org/10.48550/arXiv.2503.18731)). Related methods refine each step ([Lippe 2023](https://doi.org/10.48550/arXiv.2308.05732)) (not read in full) or penalise a wrong long-run distribution during training ([Schiff 2024](https://doi.org/10.48550/arXiv.2402.04467)) (not read in full). In molecular dynamics the right distribution is already known from the forces, and pulling towards it with small random kicks is what a thermostat on every atom does.

## The same problem in molecular dynamics

FlashMD's own paper reports that, even with the energy correction and a single global thermostat, the kinetic energy of each kind of atom comes out wrong, and that a thermostat on every atom is needed, which disturbs how things move over time ([Bigi 2025](https://doi.org/10.48550/arXiv.2505.19350)). Ordinary simulations have a named version of the same thing, hot solvent and cold solute. Its usual cure is one thermostat per group, which disturbs the natural motion more than a single thermostat does ([Lingenheil 2008](https://doi.org/10.1021/ct8000365)) (not read in full). A warning from the same literature: with large steps, apparent temperature differences between kinds of motion can partly come from how temperature is calculated, and two thermostats can create a real imbalance ([Eastwood 2010](https://doi.org/10.1021/ct9002916)). Our measurement compares the model with exact physics using the same calculation, so this does not explain our 27 K.

## A test borrowed from weather forecasting

A learned weather model was checked by disturbing one field and watching what followed: after only the pressure field was changed, the winds came into balance with it over about 6 hours, as the physics predicts ([Hakim 2024](https://doi.org/10.1175/AIES-D-23-0090.1)) (not read in full). The same design answers "can our model undo anything": displace a true state in a known way, run the displaced and the untouched copy with exact physics and with the model, and compare how fast the gap between the copies closes.

## Gap and proposal

No paper found here maps which errors a learned molecular dynamics model undoes, or fixes only the ones it does not undo.

Proposal: slow feedback on how energy is shared. Physics fixes the long-run average of one more quantity besides total energy: every kind of motion has the same temperature. After each step, replace FlashMD's single rescaling number by one number per kind of motion (whole-molecule movement, turning, bond vibration, or simply one per chemical element). The numbers are chosen so that total energy stays exact and so that a kind of motion that has been hotter than the others over the last few picoseconds is cooled very slightly and the others warmed. With exact physics the averaged temperatures already agree, so the feedback does nothing.

Why feedback and not a trained corrector: the energy inside molecules builds up by about 0.2 K per step over the first 2.5 picoseconds and by about 0.01 K per step after 60 picoseconds, while a single step scatters by 1.2 to 5 K. Training sees a few hundred steps at a time and cannot detect the later, smaller rate. A running average over thousands of steps can.

What would make it fail: if exact physics returns bond-vibration energy within about 2 picoseconds, the model is holding the energy there against physics, and a gentle feedback would lose. Then training on displaced states is the better fix. Correcting momenta may also leave the liquid's structure wrong, and any rescaling rule has to be checked for the flying ice cube.

Coverage: searches used Lacuna (machine learning papers) and the web. No dedicated physics or chemistry database was searched, so older molecular dynamics work on restoring energy sharing may be missing. Papers without a mark were read as automatic summaries or excerpts of their text, not the text itself, so check an exact number against the paper before reusing it.
