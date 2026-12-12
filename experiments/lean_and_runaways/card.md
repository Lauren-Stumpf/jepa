# Lean and runaways: which way does a one-step mistake point, and what happens when a rollout runs away

Status (12 Dec 2026): scripts written and tested on made-up data. Under independent review. Nothing has been run on real data.
This card has no R number on purpose: other chats use R14 and R15.

## Why

North star: does stepping in feature space lose accuracy more slowly than stepping in real space? Before that is tried,
we want to know where the real-space models fail. Two things are not understood:

1. Our controls (a random mistake added at every step) heat the molecule. The models cool it. Why?
2. 30 of the 126 organic rollouts run away (energy climbs without limit). What sets them off?

## The idea that is tested (a hypothesis, not a result)

Write G for the exact state after one step, F for the model's answer and e = F - G for its mistake.

- A mistake that has nothing to do with the motion adds energy. Example: speed 10 with a random mistake of 2 becomes
  12 or 8; the energies are 144 or 64, on average 104, above the true 100.
- A model that is unsure answers with the middle of the outcomes it cannot tell apart. The middle of a fan of arrows of
  the same length is a shorter arrow. Its answer then has less motion than the truth, and it loses energy.

One number separates the two, the **lean** (defined in `eval/lean_and_runaways_organic.py`):

| lean | what it means | kinetic energy after the step |
|---|---|---|
| 0 | the mistake is unrelated to the true motion (our controls) | rises by the energy of the mistake |
| 1/2 | | unchanged |
| 1 | the answer is the middle of the model's doubt | falls by the energy of the mistake |
| far above 1 | the model answers a fixed share of the truth (for example always 98 of 100) | falls |

Lauren's point (12 Dec): atoms the model finds hard should be shrunk more. The script splits each kind of atom into an
easy and a hard half (ranked on other starts of the same molecule, never on the start that is measured). "Middle of
the doubt" says: lean 1 in both halves, and the hard half answers a lower speed. "Fixed share" says: the same speed in
both halves.

## Predictions, written on 12 Dec before any of these numbers was seen

1. Our 8 fs model, one step from a true state: for a true speed of 100 the hydrogens' answer is below 100. Lean above
   1/2. If averaging is the whole story: lean 1 within its spread, in both halves, with the hard half answering less.
   A lean below 1/2 would mean the shrink idea is wrong for a step from a true state.
2. The energy the first step adds (from a true state) equals the energy a later step adds in the rollouts that do not
   run away. If later steps lose more, part of the cooling comes from the model reading its own output.
3. Published models against step length: lean below 1/2 at 1 fs (that model gains energy at every step), above 1/2
   from 8 fs on. At 64 fs the kinetic part is negative and the potential part positive (energy in stretched bonds).
4. Runaways (my guess): before the climb the model answers less than 100 for a true 100, like the other rollouts. From
   the start of the climb it answers more than 100, so every step multiplies the energy and the times from 50 to 100,
   100 to 200 and 200 to 400 K are about equal. The other possibility: a bond leaves the range of the true trajectory
   first. Also a guess: runaway molecules have a larger one-step mistake at the true start (more than 70 of 100 pairs).

## What is run

| step | what | needs | command |
|---|---|---|---|
| A | the three parts on our 8 fs model, from the saved files of R04 and R09 | no graphics card, any machine with numpy | `python eval/lean_and_runaways_organic.py --r04 results/eval/r04/trajectories.npz --r09 results/eval/r09/rollout.npz --out results/eval/lean_and_runaways/organic8.json` |
| B | part 1 for the six published models, from the files of the single-step check (R11) | no graphics card | `python eval/lean_and_runaways_organic.py --one_step_published results/eval/r11/one_step/model_states.npz results/eval/r11/one_step/exact_states.npz --out results/eval/lean_and_runaways/published_one_step.json` |
| C | one step of our own 8 fs models (full data, three trainings on a tenth of the data) from the same 126 starts | graphics cards, a few minutes. NOT approved yet | see below |
| D | part 1 for the models of step C | no graphics card | `python eval/lean_and_runaways_organic.py --one_step_own results/eval/lean_and_runaways/one_step_own.npz --out results/eval/lean_and_runaways/own_one_step.json` |

Step C, in the FlashMD environment, with free cards named by hand (check they are free first):

```
/storage3/lauren/code/flashmd/.venv/bin/python eval/one_step_own_organic.py \
  --out results/eval/lean_and_runaways/one_step_own.npz --worker_gpus <free cards> --reference full \
  --models full=results/runs/flashmd_organic8_scratch/model.pt=configs/flashmd_organic8_scratch.yaml \
           tenth_s0=results/runs/flashmd_organic8_scratch_10pct_s0/model.pt=configs/flashmd_organic8_scratch_10pct_s0.yaml \
           tenth_s1=results/runs/flashmd_organic8_scratch_10pct_s1/model.pt=configs/flashmd_organic8_scratch_10pct_s1.yaml \
           tenth_s2=results/runs/flashmd_organic8_scratch_10pct_s2/model.pt=configs/flashmd_organic8_scratch_10pct_s2.yaml
```

Prediction for step C (12 Dec): the trainings on a tenth of the data have a larger mistake and answer a lower speed for
a true 100 than the full model, with the same lean.

## What the saved files cannot answer

- R09 saved the model's mistake against an exact step only at some steps after the first 256 fs (2 of every 16), and
  per kind of atom, not per atom. The lean itself along a rollout therefore needs a new run with cards. The speed
  answered for a true 100 and the energy change of every step are in the files.
- Water is not covered yet (different exact dynamics and file layout).

## Reviews

(none yet)
