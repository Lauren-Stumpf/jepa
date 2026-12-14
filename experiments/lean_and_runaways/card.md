# Lean and runaways: which way does a one-step mistake point, and what happens when a rollout runs away

Status (14 Dec 2026): steps A, B and C run on 14 Dec with the code exactly as reviewed (commit efdeb78 on the cluster;
the python files are those of 1f402cc). Results are at the end of this card. Step E (water) ran on 14 Dec as well.
Lauren approved steps C and E in writing on 14 Dec ("yes to everything").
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

| kind of answer | lean | kinetic energy after the step |
|---|---|---|
| truth plus a mistake unrelated to the motion (our controls) | 0 | rises by the energy of the mistake |
| | 1/2 | unchanged |
| the middle of the model's doubt | 1 | falls by the energy of the mistake |
| a fixed share of the truth and no other mistake (always 98 of 100) | far above 1 | falls |

Two exact relations: kinetic energy after the model's step minus after the exact step = mistake energy x (1 - 2 lean),
and speed answered for a true 100 = 100 x (1 - lean x mistake energy / true kinetic energy).

**The table reads from left to right only** (both reviews, 12 Dec). A lean of 1 does not show that the model averages:

- A model fitted by least squares has a lean of exactly 1, whatever it learned, when four things hold: (1) its answer
  can be rescaled freely, which is so for a model that predicts the momentum itself (for a model that predicts the
  *change* of momentum, such as our 1 fs water model, the same holds for the change and not for the momentum);
  (2) training reached the lowest squared mistake (stopping early or weight decay move the lean a little, to about
  1.04 to 1.11 in the reviewer's toy cases; which epoch our `model.pt` files are is not checked yet); (3) all fitted
  atoms are counted together, not one kind or one half; (4) the data are the fitted data. Our models are trained on
  the squared mistake of momentum / sqrt(mass), the weighting the lean uses. So on seen molecules a lean near 1 is
  what the training alone leads one to expect; R04's "seen" starts are new states of seen molecules, so it is an
  expectation, not a certainty. In plain words: this kind of training by itself pushes the answer to lose kinetic
  energy equal to the energy of its mistake, on data like the training data.
- A fixed share plus an unrelated mistake can give any lean between 0 and far above 1.

What can still tell us something: a clear departure from 1 on seen molecules, the lean on **unseen** molecules, the
**size** of the mistake energy (it sets how much is lost per step), and the easy and hard halves below. The lean from
the model's own states along a rollout would be the most telling, and is not measured here (see the end).

Lauren's point (12 Dec): atoms the model finds hard should be shrunk more. The script splits the atoms of each kind
inside every molecule into an easy and a hard half (ranked on the other starts of the same molecule, never on the
start that is measured). "Middle of the doubt" says: lean 1 in both halves, so the hard half loses more energy.
"Fixed share" says: the same speed answered in both halves. Limits of this split (second review): both halves hold the
same molecules, so it compares atoms inside molecules, not hard with easy molecules; and a ranking made from two other
starts is rough (in the reviewer's test, atoms that truly differed by up to four times read as 1.3 times). "The two
halves read the same" means little unless their mistake energies clearly differ.

## Predictions, written on 12 Dec before any of these numbers was seen

Points 1 to 4 were written before the first review. Changes made after it (still before any number) are marked.

1. Our 8 fs model, one step from a true state: for a true speed of 100 the hydrogens' answer is below 100. Lean above
   1/2. If averaging is the whole story: lean 1 in both halves (within two spreads), the hard half losing more.
   A lean below 1/2 would mean the shrink idea is wrong for a step from a true state.
   *After review:* on seen molecules a lean near 1 is expected from the training alone, so it is weak support at
   best; a clear departure from 1 there would be the surprise. The stronger test is the unseen molecules. There the
   lean may come out below 1 (a fit applied to new data).
2. The energy the first step adds (from a true state) equals the energy a later step adds in the rollouts that do not
   run away. If later steps lose more, part of the cooling comes from the model reading its own output.
   *After the second review:* "the rollouts that do not run away" are chosen by how they ended, which can shift this
   comparison by itself. The number for all rollouts in the first 192 fs (before most climbs) is given next to it.
3. Published models against step length: lean below 1/2 at 1 fs (that model gains energy at every step), above 1/2
   from 8 fs on. At 64 fs the kinetic part is negative and the potential part positive (energy in stretched bonds).
   *After the second review:* the lean is about kinetic energy only; "gains energy at every step" was about the
   total. For the 1 fs model the prediction is therefore: its total energy change of one step is positive; whether
   that sits in the kinetic part (lean below 1/2) or in the potential part is what the numbers will show.
4. Runaways (my guess): before the climb the model answers less than 100 for a true 100, like the other rollouts. From
   the start of the climb it answers more than 100, so every step multiplies the energy and the times from 50 to 100,
   100 to 200 and 200 to 400 K are about equal. The other possibility: a bond leaves the range of the true trajectory
   first. Also a guess: runaway molecules have a larger mistake energy of the first step than the others (more than
   70 of 100 pairs, among the unseen molecules).
   *After review:* "before the climb" means "before the energy is 50 K above the rollout's lowest energy". An energy
   that doubles at a fixed rate has no sharp start, so the answer may already be above 100 some steps earlier.
   *After the second review:* the speed answered exists at only 2 of every 16 steps after the first 256 fs, so each
   point of its lined-up curve is a different few runaways. For that measure the prediction is about the three window
   means (long before, just before, just after), not about the curve. The energy curves have every step.

## What is run

| step | what | needs | command |
|---|---|---|---|
| A | the three parts on our 8 fs model, from the saved files of R04 and R09 | no graphics card, any machine with numpy | `python eval/lean_and_runaways_organic.py --r04 results/eval/r04/trajectories.npz --r09 results/eval/r09/rollout.npz --out results/eval/lean_and_runaways/organic8.json` |
| B | part 1 for the six published models, from the files of the single-step check (R11) | no graphics card | `python eval/lean_and_runaways_organic.py --one_step_published results/eval/r11/one_step/model_states.npz results/eval/r11/one_step/exact_states.npz --out results/eval/lean_and_runaways/published_one_step.json` |
| C | one step of our own 8 fs organic models (full data, three trainings on a tenth of the data) from the same 126 starts, then part 1 for them | 2 or more free graphics cards (one for the models, the others for the PET-MAD workers) for a few minutes. NOT approved yet | `MAIN_GPU=<card> WORKER_GPUS=<cards> bash scripts/run_lean_one_step.sh organic` |
| E | the same for our water models (16 fs, 4 fs, three 16 fs trainings on a tenth of the data), from stored states of the test runs | 1 free graphics card for a few minutes (most of it reading the stored runs), 24 processor cores for seconds. NOT approved yet | `MAIN_GPU=<card> bash scripts/run_lean_one_step.sh water` |

Steps C and E are started in tmux as the head of `scripts/run_lean_one_step.sh` shows. The script checks that the
named cards are free, that the training environment is really active, that no other start of the same stage is
running, runs the built-in tests in the environment it will use, and refuses to replace a result.
Step C is written for torrnode7. PET-MAD was seen in that node's cache on 12 Dec (a read-only look by the author; the
reviewers could not check it, and the script does not). The plan is to run the second half of the single-step check
(R11) on torrnode7 as well, although the head of its script names torrnode15 (that stage has no check of the node):
it would be the first run that uses PET-MAD there. If it fails, step C goes to torrnode15.

Before the first run of step C or E, by read-only looks: the cache (above), and the kind of disk `results/eval` is on.
The programs give a result its final name with a hard link, and the starting script takes a lock with `flock`; both
are new in this repository. If the disk refuses hard links, the result would be lost at the very end of the run.
Our own models load in the training environment; only the PET-MAD workers use the FlashMD environment.

Prediction for step C (12 Dec): the trainings on a tenth of the data have a larger mistake and answer a lower speed for
a true 100 than the full model. *After review:* I had added "with the same lean". By the review's argument less data
should lower the lean on new molecules, so that part is withdrawn; I do not have a prediction for the lean.

Step E notes. The exact state is computed from each stored start with the same force field (q-TIP4P/f), once per step
length, and compared with the frame stored in the run. The 1 fs water model is left out: it predicts the change of
each momentum, the others the momentum itself, and Lauren decided (8 Dec) that models which do not predict the same
thing are not compared. The script can take it if wanted.

Prediction for step E (12 Dec): the 16 fs model answers 99.9 or more for a true 100 (the averaging chat measured 99.92
to 99.98 another way). The trainings on a tenth of the data answer less. In a liquid every hydrogen is the same kind of
atom in a changing surrounding, so the ranking into easy and hard atoms (made on other start times of the same run)
should carry no information: the two halves should read the same. If they do, the split says nothing for water.

## What the saved files cannot answer

- R09 saved the model's mistake against an exact step only at some steps after the first 256 fs (2 of every 16), and
  per kind of atom, not per atom. The lean itself along a rollout therefore needs a new run with cards. The speed
  answered for a true 100 and the energy change of every step are in the files.
- For water only one step from a true state is measured here. The lean along a water rollout is not.
- The sets "rollout runs away" and "does not" are chosen by what the model did later. That choice can shift a lean by
  itself. The colder and hotter halves of the starts (chosen by the input) are given for comparison: R09 found the
  runaways to start colder than the rollouts that lose the most energy.

## Reviews

**First review, 12 Dec (independent agent, commit cf01e48: the analysis and the organic one-step script).** It checked
the lean by its own derivation and numbers, and ran the whole analysis on its own made-up files against a separate
calculation in plain loops (150 values of part 1, 69 of part 2, 5,529 lined-up values agreed). Three blocking points,
all applied:

1. In the lined-up part, a measure of a step was placed one state too early, so "just before the climb" contained the
   step that starts it. Now every step measure sits at the state the step ends in.
2. The limits of the climb (50, 100, 200, 400 K) were counted from the start energy. A rollout that cooled first then
   reads as a slower climb. Now they are counted from the rollout's own lowest energy.
3. The command for step C on this card would not have run (wrong environment, no card checks). Replaced by
   `scripts/run_lean_one_step.sh`, tried in a made-up folder with stand-in programs (15 cases).

Other points applied: the table above reads one way only (see there); the easy and hard halves are now made inside
each molecule, from the other usable starts only; true kinetic energy is reported; halves of the starts by
temperature added; the climb is named only for runaways; a file without a runaway, files with different starts and a
set without hydrogens no longer stop the script late; the exact states of the published models are checked to belong
to the same starts; exit code 2 when a model state is not a number; a result is never replaced; the built-in tests
were rewritten so that the single-line faults the review planted (swapped kinds of atom, wrong lag, wrong exact state
for a step length, wrong box, and others) now fail.
Not changed: the "of 100 pairs" numbers have no uncertainty (with 12 runaway molecules, 30 to 70 is what chance gives;
said in the script). The water script and the starting script were written after this review and are in the second.

**Second review, 12 Dec (another independent agent, commit c0bc30b: all of the above plus the water script and the
starting script). Verdict: nothing blocking; no fault found in any reported measure.** It checked the four fixes with
its own made-up cases against plain loops (291 lined-up values, the cooled-then-doubling rollout gives 64, 80, 80 fs),
ran the water script unchanged inside a stand-in folder with made-up runs and an exactly solvable force field (the
written file and the measures agreed with its hand calculation), ran 67 dry-run cases of the starting script (no path
starts a program on a card without the card check), and planted 66 single-line faults.
Applied from it:

- Water check 3 could have failed with nothing wrong (an absolute limit of 1e-5 A on coordinates up to 100 A in
  single precision). It now uses the relative form of the rollout script's own comparison.
- The water script imported torch before making its worker processes, against its own rule. Fixed, with an assertion.
  The models are now loaded before the stored runs are read, so the card is used right after it was checked.
- The starting script now stops if the training environment is not active after sourcing it, if the output folder
  cannot be made, or if another start of the same stage is running.
- Writing: a file is given its final name by a hard link, so two programs writing at once cannot mix their files;
  a check value that is not a number no longer stops the .json. Exit code 2 also when a model state has no energy.
  A label that begins with "exact" or "start" is refused (it would have replaced the exact state in the file).
- The reading of the water starts is now a function with a test (run names and start times were reached by no test).
- Start of the climb: every runaway's own times are written, not only medians; rollouts that are no runaways but end
  more than 500 K above their own lowest energy are named; a missing energy inside a followed rollout stops the script.
- Wording: when a lean of 1 is automatic (four conditions, above); what the easy and hard halves can and cannot
  show; which lined-up measures to read by window means.
- Tests added for the planted faults that had survived. The third review planted the eleven again: eight are now
  caught, one changes nothing, two still pass (see below).

Left as they are (no effect on a number): the exact states of the published models are checked against their starts
only by position at the shortest step; a model state more than half a box from its start is logged, not counted in
the exit code; the "of 100 pairs" numbers have no uncertainty.

**Third review, 12 Dec (a third independent agent, only the changes after the second review, commit 1f402cc).
Verdict: every file fit to run as it is; nothing blocking.** It ran the real long-rollout code with made-up models to
see that the two new assertions cannot trip on a real file (every way a rollout stops, two interrupted runs), checked
the new counts and every runaway's times against plain loops, had 8 programs write the same file name at once 40 times
(always one writer, never a replaced or left-over file), compared the reordered water program with the previous one on
the same made-up runs (25 identical arrays), ran 59 dry-run cases of the starting script and planted 50 faults.
The code is left exactly as reviewed. Small points, recorded and not changed:

- The two things to look at before the first run (PET-MAD in the cache; hard links and locks on the disk) are above.
- The two result files of a run are readable by their owner only (mode 0600). The next step runs as the same user.
- Two planted faults of the second review still pass the built-in tests: the largest velocity mistake of one atom
  taken over all starts of the file, and the energy change of the first step read from the second step (part 3 b).
  The reviewer checked both numbers of the real code against plain loops. Some other new lines have no test that would
  catch a fault (the two new assertions, the list of non-runaways that end far above their lowest energy when it is
  not empty, the folder of the temporary file).
- If a start is killed after its states file is written, a new start is refused and the measures are run by hand
  (`python eval/lean_and_runaways_organic.py --one_step_own <the states file> --out <the result>`).
- Wording in headers: exit code 2 also covers "no potential energy"; the climb starts at the state after a single
  low state, not at it.

## Results, 14 Dec 2026

All on the 126 organic starts of R04 (42 molecules, 3 starts each; 63 starts from molecules our own models saw in
training, as new states, and 63 from molecules they never saw). "One step" is one model step from a true state,
compared with the exact simulation (PET-MAD 1.0.0) over the same time from the same state. Energies are in kelvin per
atom (energy / 1.5 kB). "+-" is the spread over draws of molecules. Files: `results/eval/lean_and_runaways/` on the
cluster (`own_one_step.json`, `one_step_own.npz`), and `organic8.json`, `published_one_step.json` computed on the
laptop from copies of the saved files (same script, same checksum).

### Step B: the six published models, one step (all atoms, all 126 starts)

Checks of the single-step run (R11): a, b and c all passed (exact states against R04's file within 8e-6 A; the 8 fs
model step equals R11's first rollout step to 2e-9 A).

| step | answer for a true speed of 100 | lean | energy of the mistake | kinetic energy against the exact step | total energy against the exact step |
|---|---|---|---|---|---|
| 1 fs | 100.00 | -0.00 +- 0.22 | 1.3 K | +1.3 K | +1.5 K |
| 4 fs | 99.79 | 0.15 +- 0.11 | 11.0 K | +7.6 K | +9.4 K |
| 8 fs | 99.28 | 1.44 +- 0.23 | 3.9 K | -7.3 K | -10.7 K |
| 16 fs | 99.16 | 1.19 +- 0.17 | 5.4 K | -7.5 K | -8.2 K |
| 32 fs | 95.93 | 1.01 +- 0.07 | 31.7 K | -32.3 K | -32.1 K |
| 64 fs | 84.48 | 0.81 +- 0.03 | 146.4 K | -91.1 K | +232 K (potential +323 K) |

- Prediction 3 held: lean below 1/2 at 1 fs (and at 4 fs), above 1/2 from 8 fs on; at 64 fs the kinetic part is negative
  and the potential part positive.
- At 1 and 4 fs the model behaves like our controls: the mistake is unrelated to the motion (lean 0) and the kinetic
  energy rises by about the energy of the mistake. At 8 to 32 fs it behaves like a least-squares answer (lean about 1)
  and the kinetic energy falls by about the energy of the mistake.
- The 4 fs model's one-step mistake is larger than the 8 fs model's (hydrogen velocity 7.8 against 3.6 A per ps;
  mistake energy 11.0 against 3.9 K). A shorter step is not more accurate per step for these models.
- One step against the rollout (R11, 192 fs, energy per step): 1 fs +1.5 against +4.5 in the rollout; 4 fs +9.4 against
  +11 to +13; 8 fs -10.7 against -9 to -12; 16 fs -8.2 against -11; 32 fs -32 against -21 to -22; 64 fs +232 (very
  uneven between starts) against +150 to +275. From 4 fs up, one step from a true state accounts for the rollout's
  change per step. At 1 fs the rollout gains three times more per step than one step does.
- Easy and hard halves, where the ranking separates them (32 fs hydrogens: mistake energy 29 against 41 K): the same
  lean (0.94 and 0.92) and a lower speed in the hard half (96.9 against 95.4). That is the pattern of "middle of the
  doubt", not of a fixed share.
- "Seen" and "unseen" refer to our own training split and mean nothing for the published models.

### Steps A and C: our own 8 fs models, one step

Check 1 of step C passed (the full model's step equals R04's saved first step to 4e-6 A). **Check 2 failed against its
limit**: the exact simulation's total energy changes over the 8 fs by more than 1 K per atom in 6 of 126 starts
(largest 2.0 K; median 0.14 K; mean -0.03 K). All six are very hot starts (900 to 1,800 K) of small molecules, and the
size of the change goes with the start temperature (correlation 0.54). This is the energy wobble of the simulation's
own time stepping, which grows with temperature; the limit of 1 K was a guess of mine and too tight for the hottest
starts. The kinetic numbers and the lean do not use this energy. The total and potential numbers below are averages
over 126 starts and carry it as an error of about 0.03 K per atom.

| model | answer for a true speed of 100 | lean | energy of the mistake | kinetic energy against the exact step |
|---|---|---|---|---|
| all the data | 99.90 +- 0.07 | 0.48 +- 0.29 | 1.7 K | +0.1 K |
| a tenth of the data, training 1 | 99.40 +- 0.11 | 0.88 +- 0.15 | 5.3 K | -4.1 K |
| a tenth of the data, training 2 | 99.35 +- 0.10 | 0.94 +- 0.14 | 5.3 K | -4.7 K |
| a tenth of the data, training 3 | 99.40 +- 0.12 | 0.87 +- 0.13 | 5.4 K | -4.0 K |

- Prediction for step C held: the trainings on a tenth of the data have three times the mistake energy, answer a lower
  speed and lose 4 to 5 K of kinetic energy in one step; the full model loses none. The three trainings agree.
- Lauren's point (harder atoms shrink more) holds in all three tenth-data trainings: hard hydrogens (mistake energy
  about 6.4 K) answer 99.0 to 99.1, easy ones (about 4.3 K) answer 99.3 to 99.5, with the same lean.
- Prediction 1 for the full model: only partly testable. Its mistake is so small that the lean is poorly fixed
  (0.48 +- 0.29; seen molecules -0.38 +- 0.57, unseen 0.89 +- 0.31). On seen molecules it is NOT near 1, against what
  the reviews led me to expect, but the spread does not exclude it.

### Step A: energy per step along the 5 ps rollouts of the full model (R09)

| rollouts | first step, from a true state | steps 2 to 24 | steps 25 to 125 | steps 126 to 625 |
|---|---|---|---|---|
| 92 that neither run away nor stop | +0.7 K | -2.2 K | -1.5 K | -0.5 K |
| 30 runaways, before their climb | +4.1 K | -0.1 K | -0.6 K | +0.1 K |
| all 126 | +1.6 K | -1.7 K | -0.8 K | +0.9 K |

- **Prediction 2 did not hold.** One step from a true state does not cool. From the second step on the model loses
  about 2 K per atom at every step. The cooling of our own model appears only once it is fed its own output.
- In numbers: from a true state the model answers 99.9 for a true 100; from its own states 99.7 (R09's measure).
  Removing 0.3 in 100 of the speed at 755 K takes about 4.5 K of kinetic energy per step; the mistake itself gives
  back 2 to 3 K. The balance is the -2 K that is measured.

### Step A: runaways

- 30 runaways, 4 rollouts stopped without running away, 92 neither. Four of the non-runaways (starts 15, 24, 78, 87)
  end more than 500 K above their own lowest energy: they cooled far first and then climbed.
- They differ from the first step: it adds +4.1 K per atom against +0.7 K for the others. By molecule, the one-step
  mistake energy is larger for runaway molecules in 69 of 100 pairs (65 of 100 among unseen molecules only). The guess
  "more than 70 of 100 among the unseen" did not hold; the difference is modest.
- They never cool. Before the climb their energy is level (0.0 K per step, where the others lose 1.8 K per step at the
  same steps); from the start of the climb they gain 4.6 K per atom and step (kinetic +1.6, potential +3.0).
- The climb is steady, not doubling: 188, 264 and 560 fs from 50 to 100, 100 to 200 and 200 to 400 K above the lowest
  energy. Start of the climb: 444 fs (median), between 48 and 2,344 fs.
- **Prediction 4 did not hold.** The model does not start to answer more than 100: hydrogens 99.0 long before, 99.3
  just before and 99.5 just after the start of the climb (others 99.7). No bond is outside the range of the true
  trajectory before the climb (longest bond 0.95 of the true trajectory's longest, as for the others).
- What differs along the rollout: the mistakes are larger (hydrogen velocity 2.6 against 1.7 A per ps; hydrogen
  position 0.011 against 0.007 A) and more alike from one step to the next (0.49 against 0.30 for hydrogen momenta).
- Among unseen molecules the runaways are those that start colder (680 K against 1,010 K, median).

Reading (a hypothesis that fits these numbers, not a result): every step does two things. The answer is slightly too
short, which removes energy, more when the molecule is hot. The mistake itself adds energy, more when the mistake is
large. In most rollouts the first wins and they cool. In the runaways the mistakes are about one and a half times
larger, so the energy they add is more than twice as large, and it wins. Measuring the lean itself along a rollout
(new run with cards) would test this directly.

### Step E: our own water models, one step (112 starts: 4 start times in each of the 28 test runs; all atoms)

All three checks passed (exact state against the stored frame at 4 and 16 fs; the exact step keeps the total energy to
0.25 K per atom; the step function equals the batched step of the rollouts to 3e-7 of a coordinate). Exit code 0.

| model | answer for a true speed of 100 | lean | energy of the mistake | kinetic energy against the exact step | total |
|---|---|---|---|---|---|
| 16 fs, all the data | 99.95 +- 0.01 | 0.92 +- 0.18 | 0.16 K | -0.14 K | -0.18 K |
| 4 fs, all the data | 100.00 | not fixed (mistake too small) | 0.01 K | 0.00 K | +0.02 K |
| 16 fs, a tenth of the data, training 1 | 96.26 +- 0.08 | 1.01 +- 0.02 | 11.1 K | -11.4 K | +11.7 K |
| 16 fs, a tenth of the data, training 2 | 96.78 +- 0.06 | 1.02 +- 0.02 | 9.5 K | -9.9 K | +7.5 K |
| 16 fs, a tenth of the data, training 3 | 96.14 +- 0.08 | 1.04 +- 0.02 | 11.2 K | -12.0 K | +7.3 K |

- Prediction for step E held: the 16 fs model answers 99.95 (99.93 for hydrogens), in the range the averaging chat
  measured another way; the trainings on a tenth of the data answer much less (96.1 to 96.8).
- In the three tenth-data trainings the lean is 1 to within 0.02 to 0.04: the kinetic energy lost in one step equals
  the energy of the mistake. Their total energy still rises, because the positions are wrong enough to add 17 to 23 K
  of potential energy.
- As predicted, the easy and hard halves read the same in the liquid (hydrogen mistake energies 13.1 against 13.3 K):
  the split says nothing for water.
