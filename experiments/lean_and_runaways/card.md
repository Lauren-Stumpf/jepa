# Lean and runaways: which way does a one-step mistake point, and what happens when a rollout runs away

Status (12 Dec 2026): scripts written and tested on made-up data. Three independent reviews done. The third found
every file fit to run as it is; the code is left exactly as it was reviewed (commit 1f402cc). Nothing has been run
on real data.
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
