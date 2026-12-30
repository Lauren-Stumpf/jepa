# Paper results, water: the published models with the paper's corrections on and off

Status (19 Dec 2026): code written and tested without a graphics card; review record at the end. Lauren gave her
written yes on 19 Dec ("im happy for you to do anything to get these results", in reply to the list of what would be
run: the four systems of the main paper, water first; all six step lengths in each of the four boxes; the recordings;
100 ps for water; the matching ordinary simulations; code independently reviewed before anything runs). The same
message asked for the random rotation and the removal of whole-box motion as switches, tried on and off.

## Why

Lauren, 17 Dec: recreate the FlashMD paper's main results first; run the published checkpoints with the corrections
turned off; record potential, kinetic and total energy for the different step lengths; run for longer times with
matching data. Goal: understand where the published models fail. Her hypothesis: everything fails once the corrections
are removed. Her question: how can the error grow at every step while the averages come out right?

Water is the first of the paper's four main systems (then the peptide in water, the aluminium surface, the lithium
conductor). It comes first because the paper itself reports water with the energy fix on and off, so there are
published numbers to check our runs against.

## What the paper does (read from the authors' own files)

The paper is Bigi, Chong, Kristiadi, Ceriotti, "FlashMD: long-stride, universal prediction of molecular dynamics",
arXiv 2505.19350. Its reproduction archive is on Materials Cloud, doi 10.24435/materialscloud:b7-xq
(flashmd_251028.zip). The water runs are in the archive's folder `water/nvt-langevin/`.

- The box: 192 atoms (64 water molecules), side 12.4244 A, 450 K. The start file is `water.xyz` of the archive, copied
  here unchanged as `experiments/paper_water/water.xyz`. It is the end of an earlier simulation and carries momenta
  (kinetic energy 11.9038 eV, which is 480 K at that moment).
- A model run takes 100 ps: `100000 // step` steps.
- Two corrections act at every step:
  1. **Energy fix.** After the model's step, the potential energy is worked out with the true potential, and all
     momenta are multiplied by one number so that kinetic + potential energy equals its value before the step.
     Positions are not corrected. So a mistake in the positions that costs potential energy is paid for by slowing all
     atoms down.
  2. **Thermostat.** Langevin, time constant 100 fs: half before the model's step, half after it.
- Two more things happen at every step (neither uses the true potential or a target temperature):
  3. **Random rotation.** The box is given a random rotation or mirror image before the model sees it, which is undone
     afterwards. The model is not built to give the same answer in every orientation, and this averages its
     preference for any direction away over many steps.
  4. **Removal of whole-box motion.** The momentum of the box as a whole is set to zero after every model step and
     after every half of the thermostat (i-PI calls this "fixcom"; it is i-PI's default and the authors leave it on).
- The paper's water table (its Table 1) has, for the "universal" models at 1, 4 and 16 fs and for water-only models
  that were never released, the temperature minus 450 K, with the fix off and on. The universal models with the fix off:
  +33.8, +10.7, -22.5 K (each +-1 K); with the fix on: +0.2, -0.7, +0.4 K. These are from `plotting/table.txt`.

## Question

For each published model (steps of 1, 4, 8, 16, 32, 64 fs), what does the model do in this water box alone, and what
does each of the two corrections change?

## What is varied

| | thermostat off | thermostat on |
|---|---|---|
| **energy fix off** | the model alone (new) | in the paper for 1, 4, 16 fs: our check that we run what they ran |
| **energy fix on** | new | the paper's setup |

Six models x four boxes = 24 model runs, plus two ordinary simulations (the true potential, 0.25 fs steps, thermostat
off and on) as the matching data. Run names: `m16_Toff_Foff` is the 16 fs model, thermostat off, fix off; `ref_Ton` is
the ordinary simulation with the thermostat.

Lauren, 19 Dec: the random rotation and the removal of whole-box motion are switches too, tried on and off. So the 24
model runs are made four times: as in the paper (both on), rotation off (`..._Roff`), removal of whole-box motion off
(`..._Doff`), and both off (`..._Roff_Doff`). That is 96 model runs and 98 runs in all. The 24 as in the paper run
first. The ordinary simulations are run once, with i-PI's removal of whole-box motion on; rotation does not apply to
them. Every run also records, every 64 fs, the kinetic energy of the motion of the box as a whole.

## What is the same in every run

The box, the start positions, the potential (PET-MAD 1.0.0), the program (i-PI 3.3.1 driven from python, as the
authors do), the authors' own stepping functions (flashmd 0.1.2, `flashmd.ipi.get_nvt_stepper` and `get_nve_stepper`,
unchanged; the fix is their switch `rescale_energy`), 100 ps, the random seed 32123 (the authors').

Start momenta: with the thermostat on, new random momenta at 450 K, as in the paper's runs. With the thermostat off,
the momenta stored in the start file, as in the authors' own no-thermostat test
(`ablation/energy_enforcement/run_nve.py`); every thermostat-off run, model or ordinary, therefore starts from exactly
the same state.

## What is recorded

One line per model step in `md.out` (the authors' columns): time, temperature, kinetic energy, potential energy
(worked out with the true potential; when the fix is off this is only recorded and never fed back), pressure, kinetic
energy of the oxygens, kinetic energy of the hydrogens. Total energy = kinetic + potential. The ordinary simulations
write a line every 1 fs. Positions and velocities are saved every 16 fs.

A run is stopped early only if a number is no longer finite or the temperature passes 4,500 K (ten times the target):
the box has then come apart and the potential means nothing. A run that cools is not stopped.

## What each model was trained on (seen or unseen)

The universal models were trained by their authors on 10,000 structures of the MAD collection, each simulated at a
random temperature between 0 and 1,500 K. Whether water boxes like this one are among them has not been checked. So for
now this box counts as "of the kind the models are meant for, not known to be seen".

## Predictions (written 19 Dec, before any run)

How the numbers were got: with only the thermostat on, a model that adds or removes energy at a steady rate settles at
a temperature offset = rate x (thermostat time / 2). Turned round, the paper's offsets give the rate: 1 fs model +0.68,
4 fs +0.21, 16 fs -0.45 K per atom per fs.

1. **Model alone** (thermostat off, fix off). The 1 fs and 4 fs models heat, the 16 fs model cools, and the
   temperature has moved by 100 K after about 300 fs, 950 fs and 450 fs. Direction: 85% sure. Times within a factor of
   three: 60%. For the 8 and 32 fs models (not in the paper's table) our organic one-step numbers say both cool: 65%.
   For the 64 fs model they say the total energy climbs by more than 100 K per atom within ten steps: 60%.
   *Amended 19 Dec after the first review, still before any run:* the first version said 150, 470 and 220 fs. Those
   are the times for the **total** energy to move by 100 K per atom. Without a thermostat about half of any added
   energy ends up as potential energy, so the temperature moves about half as fast (the reviewer's test with a
   stand-in potential: 400 to 550 fs where the first rule said 223 fs).
2. **Thermostat only.** We get the paper's +34, +11, -22 K to within 5 K: 75%. This is the check that we run what
   they ran. If it fails, nothing else is interpreted until the difference is found. With the fix off the true
   potential never enters the motion (it is only recorded), so this prediction does not depend on which PET-MAD
   version we use: it tests the model files, the stepping, the thermostat and i-PI. The comparison uses the
   temperature column of `md.out`, as the authors' table does; that column is the plain temperature plus a constant
   2.34 K (i-PI counts the three removed whole-box motions at 450 K).
3. **Energy fix only.** Total energy is flat (less than 1 K per atom over the run, by construction): 90%. Oxygens and
   hydrogens end at different temperatures; for the 1 fs model hydrogens hotter than oxygens by more than 20 K: 60%
   (the paper's runs with a weak, global thermostat show oxygens 59 K cold and hydrogens 28 K hot). Whether the mean
   temperature drifts while the total energy is flat is open: it would mean potential energy is being traded for
   kinetic energy, the split Lauren asked for.
4. **Both on.** Within 2 K of 450 K for all three of the paper's step lengths: 80%.
5. **Ordinary simulation, thermostat off.** Total energy changes by less than 1 K per atom in 100 ps: 80%.
6. **Removal of whole-box motion off.** Little changes for these models: with the thermostat off, the kinetic energy
   of the box as a whole stays below 1 K per atom in every run that reaches 100 ps: 65%. Reason: in our organic test
   of 3 Dec the published 8 fs model kept its total momentum (our own model did not).
   *Amended 19 Dec after the second review, still before any run:* the first version said this of every run. With the
   thermostat on it cannot hold for a reason that has nothing to do with the model: the Langevin thermostat itself
   heats the motion of the whole box to the target temperature, which is 450 / 192 = 2.34 K per atom in this unit
   (the reviewer measured 2.15 K per atom on average with an exact simulation). So thermostat-on runs are compared
   with 2.34 K per atom, not with zero. Also to keep in mind for these runs: the box as a whole can then wander, and
   positions are never folded back into the box, so the single-precision numbers given to model and potential slowly
   lose accuracy.
7. **Rotation off.** The direction of heating or cooling of the model alone is the same as with rotation on, for all
   six models: 75%. With the thermostat on and the fix off, the temperature offsets move by less than 5 K: 55% (there
   is nothing to base this on except that the authors chose to switch the rotation on).

## Assumptions, and how each is checked

1. *PET-MAD 1.0.0 is the potential the published models imitate, and it is close enough to the potential of the
   authors' water runs.* Our check of 30 Oct: version 1.0.0 reproduces the authors' training pairs to 5e-8 A, version
   1.0.2 does not. But the authors' water input names a file `pet-mad-v1.0.1.pt`, which we do not have, and the first
   review found signs that it is not the 1.0.0 file: their input gives no "extensions" folder (version 1.0.0 needs
   one), their training-data script uses yet another file name, and the start file stores an energy (-952.0109 eV)
   that differs by 0.83 eV from the energy their own no-thermostat test starts from (-951.1800 eV). Every run prints
   our potential energy of the start state next to both numbers, and our forces next to the forces stored in the
   start file. What follows: the potential matters only where it enters the motion or is read off, that is for the
   energy fix (predictions 3 and 4) and for every recorded potential energy; it does not matter for the fix-off runs'
   motion (predictions 1 and 2). If ours equals neither of the authors' numbers, the fix-on rows of the paper's table
   may not be matched for that reason, and getting version 1.0.1 means a download of one file to the node's cache.
1b. *The published model files are the models of the paper's table.* The authors' scripts load files named
   `universal_<step>fs_final.pt` from a folder that is empty in the archive; the project's page says the published
   `flashmd_<step>fs.pt` files are the paper's models. If prediction 2 fails, this is the first suspect.
2. *flashmd 0.1.2 steps as the paper's code did.* The paper used an earlier copy of the package (called skipmd, in the
   archive). Read side by side on 19 Dec: the same energy rescaling, the same random rotation with mirror images, the
   same removal of whole-box motion, the same order of half thermostat, step, half thermostat. The project's page says
   the paper's results need flashmd 0.1.2, which is what the cluster has. The page also names ase 3.24.0; the cluster
   has 3.29.0, and ase is used here only to read the start file.
3. *The start state is an equilibrated one.* Its stored kinetic energy is the number the authors' own test starts from.
   With the thermostat on, the random momenta that i-PI draws for seed 32123 start at 413 K (the same in every
   thermostat-on run), and the thermostat brings them to the target within a few hundred fs.
4. *One start per setting*, as in the paper. How much a model-alone run varies from start to start is not known;
   repeats can be made later with other random momenta (`--velocities thermal --seed`).
5. *i-PI 3.3.1 against the authors' frozen copy.* The first review compared the two copies: the time stepping, the
   thermostat, the removal of whole-box motion, the random rotation and the way i-PI is driven from python are the
   same. Prediction 2 is the test.
6. *The potential reaches i-PI by another route than in the authors' runs, with the same numbers.* The authors' input
   uses i-PI's built-in interface to this family of potentials. In the cluster's environment that interface does not
   run (first trial, below), so `eval/ipi_petmad_pes.py` hands i-PI the calculator of the pet_mad package instead,
   the same calculator that made every PET-MAD number of this project so far. Energy and forces are those of
   PET-MAD 1.0.0 either way; check 2 of every run compares them with the authors' stored numbers.

## Steps (covered by Lauren's yes of 19 Dec, once the review says the code is fit to run)

1. `trial`: seven short runs on one free card (a few minutes). Prints seconds per step and the card-hours the set
   would take. This is also the first time the pieces run together, so it is the smoke test.
2. `set`: the 98 runs, one at a time on each named free card. Each card takes the next run nobody has taken, so the
   set can be started again later with more cards, on the same node or another.

Commands are at the top of `scripts/run_paper_water.sh`. Results go to `results/paper/water/100ps/` (the length is
part of the path, so a longer set later is a separate set).

How a run ends, in its folder: `summary.json` (the planned length was reached, or the stop rule ended it: too hot,
or a number that is not a number; the file says which) or `ended_by_error.json` and no summary (an error, or the
program was told to stop). A folder without `summary.json` is an unfinished run and is never counted as done.

Where it runs (19 Dec): the shared copy of the repository on the cluster, `/storage3/lauren/code/jepa`, is in use by
another chat's job (the organic data run every 1 fs, tmux session `r12d`, started 19 Dec 13:34 on cards 3 to 7 of
torrnode7), so it is not touched. These runs use a copy of their own, `/storage3/lauren/code/jepa_paper`, cloned from
GitHub at the reviewed commit; their results are in that copy's `results/paper/water/`. The disk is shared between
nodes, so the set can be started on more than one node (torrnode7 and torrnode12 have the published models in their
cache); each start takes only runs that no start has taken.

Not written yet: the script that turns `md.out` into graphs (kinetic, potential and total energy against time per step
length; oxygen and hydrogen temperatures; the paper's table next to ours; the spacing curves next to the authors'
stored ones). It will be reviewed before it is used.

## First trial, 19 Dec 14:49 (torrnode7, card 1, code b1fa893): nothing ran

All seven trial runs stopped at the first evaluation of the potential, before any step (about 12 s each; the card was
free again at once). The error came from i-PI's built-in interface to the potential: its neighbour-list helper (the
package vesin 0.6.2) calls a function of the package metatensor-torch 0.7.6 with one argument more than that version
accepts. The two packages in the cluster's FlashMD environment do not fit together for this one route. The reviews
had named this as the part that could not be checked before the first run on a graphics card.

The environment was left as it is: other jobs are running from it. Instead the potential is handed to i-PI through
`eval/ipi_petmad_pes.py` (assumption 6). With that, the step that wrote PET-MAD to a file (`export`) is no longer
needed and was removed; the file it made on 19 Dec (`results/paper/water/potential/` in the cluster copy) is unused.
The trial's folder `trial_20261219_144949_torrnode7` is kept as the record: its seven run folders hold no summary.

## Second trial, 19 Dec 15:12 (torrnode7, card 1, code 7e5c48b at commit 3f6a34d): all seven runs ended as planned

Folder `results/paper/water/trial_20261219_151231_torrnode7` in the cluster copy. Nine minutes in all. Every point of
the reviewer's list for after the trial holds: the shared folder `~/.cache/pet-mad` still carries its time of 13:38;
our cache holds one folder, `torrnode7_card1`; no refusal line, no traceback, no value that is not a number; the
record files have the planned numbers of lines (201 for the ordinary runs, 101 for the 16 fs and 64 fs runs, 161 for
the 1 fs run).

What the trial says about the set-up (these are checks, not results):

- **Our potential is the authors' potential.** At the start structure PET-MAD 1.0.0 gives -951.1802 eV; the authors'
  own no-thermostat test starts at -951.1800 eV. The energy stored in the start file (-952.0109 eV) belongs to a
  different potential (0.83 eV apart; forces up to 0.066 eV/Å apart). So no other PET-MAD version has to be fetched
  for the rows with the energy fix on (open question of assumption 6, closed).
- **Start state** (check 1): 11.9038 eV of kinetic energy in the runs that start from the stored momenta, as expected.
- **The ordinary simulation keeps its energy** (check 3): +0.03 K per atom over 0.2 ps in the trial; the set repeats
  the check over 100 ps.
- **One note on a recorded field.** `potential_checkpoint_sha256` in each summary holds the name the node's cache
  gives the checkpoint file (991a9c72…), which in this cache is not the fingerprint of the file's content. The
  content's sha256 is 89da271f06f5889e1d489c881fe0d500d3a1165a8ce36704380a0c2312d4c19b (checked on the node,
  19 Dec). The code is left as reviewed; the graph script should print the content's fingerprint from this card.

Time per step on a Quadro RTX 6000, read from the trial: ordinary simulation 0.043 to 0.048 s (5.3 hours for 100 ps);
the 1 fs model with the energy fix 0.10 s. The 16 fs and 64 fs trial runs show 0.5 to 0.8 s per step, but in the
trial they write a frame, a record of the state and a look at every step; that cost belongs to each written frame, not
to each step. The start script's own estimate (479 card-hours) applies the slowest per-step time to every step of
every model and is far too high: the 1 fs model has two thirds of all steps and ran at 0.10 s. A better bracket from
the same numbers is 60 to 120 card-hours for the 98 runs.

Early signs, from 100 steps each, to be confirmed or not by the set (they are not results):

- The 16 fs model alone, rotation and drift removal on: the total energy jumps up and down by tens of K per atom from
  one step to the next, with no steady direction over 1.6 ps (it happened to end 0.03 K per atom from its start).
- The same with rotation and drift removal both off: the total energy falls steadily, 346 K per atom lower after
  1.6 ps (about 3.5 K per atom per step), temperature 480 K to 311 K.
- The 64 fs model alone: 480 K to below 20 K within 1.3 ps, and it stays there.

## The set, started 19 Dec 15:25 (torrnode7, card 1, tmux session `pw_set`)

`GPUS=1 bash scripts/run_paper_water.sh set`, code version 3f6a34d. Order of the runs: the two ordinary simulations,
then the 24 model runs with rotation and drift removal as in the paper (1 fs first, 64 fs last), then rotation off,
then drift removal off, then both off. More cards can join at any time with a second start (each node needs its own
trial first; torrnode12 has only the 8 fs model in its cache, torrnode5 and torrnode6 have no model files).

## Review record

**First review, 19 Dec (independent agent; commit cd335c1): not fit to run as it was.** It read the installed
flashmd 0.1.2, i-PI 3.3.1 and pet_mad 1.4.3 on torrnode7, installed the same i-PI here and ran the runner end to end
with a stand-in potential and model. Found correct: the i-PI input, the use of the authors' stepping functions (the
thermostat-on, fix-off run is operation for operation the paper's; the thermostat-off, fix-off run is the model alone
apart from rotation and removal of whole-box motion), units, step counts, one evaluation of the potential per step,
the export. Three faults, all repaired:

1. A run that received a kill signal (or found a file named EXIT) wrote a summary saying it had reached the planned
   length: i-PI catches the signal and leaves its loop quietly. Now the runner asks i-PI after every chunk, and such
   a run ends as an error with no summary.
2. A run that ended with an error counted as finished. Now there are three endings (planned length; stop rule;
   error or interruption), and only the first two write `summary.json`.
3. The trial looked at its card once, not before each of its runs, and the trial and the set could be started on
   the same card within the same seconds. Now every run looks at its card first, and a start holds a lock per card.

Taken from its other points: no model step is taken on a state that is not a number, and the step at which it arose
is recorded; a failed check 1 stops the run; the length is part of the results path; the trial's timing leaves out
the first chunk; `md.out` is flushed every 50 lines and closed by the runner (found while testing: i-PI ends the
program without flushing, so the file has to be closed explicitly); check 2 also compares with the energy and forces
stored in the start file; predictions 1 and 2 and assumption 1 were corrected as marked above.

Added after the first review, on Lauren's word of 19 Dec: the switches for rotation and removal of whole-box motion,
the 98-run list, and the way runs are handed to cards (a claim folder per run instead of a fixed share per card).

**Second review, 19 Dec (the same independent agent; commit ff3124e): not fit to run as it was; one new fault.**
The repairs of the first review hold (tested with real i-PI: after a kill signal exit code 3, `ended_by_error.json`,
no summary, `md.out` complete up to the cut). The new switches are right: `<fixcom> False` is in the right place and
switches off every removal of whole-box motion; rotation off only skips the rotation; neither can break the authors'
stepping functions; the whole-box kinetic energy is computed correctly. No way was found to start a run twice or on
a held card. The fault, repaired:

4. A start whose runs fail at once (no card visible, a folder that does not load on that node, a full disk) took one
   claim after another until the whole list was used up, leaving nothing for healthy starts. Now a card whose run
   ends without a summary takes no more runs, and the set is refused on a node that has no complete trial of its own.

Taken from its other points: a file named EXIT made in the last second of stepping could still pass as a complete
run (i-PI's loop sees the file before its stop flag is set), so the runner now also compares i-PI's own step count
with the steps asked for; a position that is not a number, refused inside a step by the neighbour-list library, is
recorded as that ending and not as an error; i-PI's files are closed whatever happens; each claim folder says who
took it; one spelling per set length; prediction 6 amended as marked above. Not changed, and to keep in mind: the 98
runs are about 10 GB on the network disk; `kill` of the start script alone leaves its workers running (stop a start
with `tmux kill-session`).

**Fifth look, 19 Dec (the same agent; commit 7e5c48b, the cache change): fit to run as it is.** No fault found.
Nothing of ours can write into the shared cache any more; two runs can never share one cache folder (the folder name
is node plus card, and one start holds a card); the refusal was tested against twelve settings with the version of the
library on the node. Still true: the trial is the first time the real pieces run together in one program (the
authors' model step with i-PI 3.3.1, and PET-MAD together with a FlashMD model). The code is left exactly as reviewed.

What to look at after the trial (from the reviewer): the shared folder `~/.cache/pet-mad` still carries its time of
19 Dec 13:38; `results/paper/water/pet_mad_cache/` holds one folder, `torrnode7_card1`; each summary names that
folder, the checkpoint 89da271f… and the package versions; no line "pet_mad would write"; check 1 passed in the three
thermostat-off runs; check 2 says which of the two stored energies our potential gives.

**Fourth look, 19 Dec, after the first trial (the same agent; commit d56b985): not fit to run as it was; one fault.**
The new route is sound: it cannot hit the fault of the first trial (the calculator uses the plain neighbour-list
call, which the job running today from the same environment also uses), i-PI receives the same energy, forces and
pressure term as its built-in interface would have given (tested with real i-PI to rounding), one evaluation of the
potential per step as before, the file is loaded and called correctly. The fault, repaired:

5. Every time the pet_mad calculator is built, the library writes its model file into a cache folder and deletes and
   re-creates a folder next to it. By default that is `~/.cache/pet-mad` on the network home, shared by all PET-MAD
   jobs of the user on all nodes. Two of our runs starting together could break each other, and our 105 run starts
   could break a start of another job (the data run of the other chat uses the same folder). Now every node and card
   has a cache folder of its own inside our results folder, and the interface file refuses to build the calculator if
   the shared folder would be written.

Also taken: the start script checks that PET-MAD 1.0.0 is in the node's cache before anything starts; each summary
records the fingerprint of the PET-MAD checkpoint and the versions of the packages.

**Third look, 19 Dec (the same agent; commit b1fa893, the lines changed since ff3124e): fit to run as it is.**
No blocking finding. Twelve healthy runs of every kind ended as planned with complete `md.out` (the new step-count
test gives no false alarm); a file named EXIT inside the last chunk, a kill signal and a second signal all end
without a summary; a start whose runs all fail uses at most one claim per card; the set is refused without a complete
trial of the same node. The code is left exactly as reviewed. Its notes, for whoever runs this:

- An earlier complete trial on a node still counts after the code changes: run the trial again on the card to be used.
- There is no gentle way to hand a card back between runs: `kill` of a run ends that run and stops its card.
- A set length with more than six digits would be rounded in the folder name (not an issue for 100 ps).
- Not verifiable before the trial: the real flashmd stepping functions with i-PI 3.3.1, the `metatomic` interface
  and PET-MAD 1.0.0 on a graphics card. The trial is the first joint run.
- Cards 0 and 1 of torrnode7 were another person's on 3 Dec (note in `scripts/run_r11_one_step.sh`). The script
  refuses a card that holds memory and looks again before every run, but a run in flight would share the card if that
  person started meanwhile. The first start therefore uses card 1 only and leaves card 0 free.

## Graphs and table: `eval/paper_water_graphs.py`

Reads the record file `md.out` of every run (and `summary.json` where there is one) and writes nothing into the
folders of the runs. It makes: the temperature table of the thermostat-on runs beside the paper's numbers, as text
and as a picture; for each of the four settings of thermostat and energy fix a picture of kinetic, potential and
total energy against time (settings as in the paper) and a four-panel picture for rotation and drift removal on and
off. Commands and the meaning of every curve are at the top of the file.

The paper's numbers are read from `experiments/paper_water/authors_table.txt`, an unchanged copy of
`plotting/table.txt` from the authors' archive (Materials Cloud, doi 10.24435/materialscloud:b7-xq, licence CC BY 4.0;
sha256 2b9175d66a671f9db3ec652aa6996075303b2f944aab1585c65f6caf0fa7535c). The archive holds no record files of their
water runs, so their table cannot be recomputed, only read.

What the review of this script established (sixth look, 19 Dec, against i-PI 3.3.1 with a stand-in model):

- Columns and units are as the script takes them; `kinetic_md(O)` and `kinetic_md(H)` are plain sums over the atoms of
  that kind; column 4 is the plain temperature plus 450/192 K when drift removal is on.
- The table is computed as the authors computed theirs (mean of the whole run; their tool's mean is the plain mean).
  Our uncertainty is from blocks of 5 ps, which is long enough (their correlation times are 34 to 72 fs).
- **Column 3 of the record file.** With the energy fix off, in every setting, its change is the energy that the
  model's own steps have put in so far (tested: 0.16495270 against 0.16495268 Hartree over 100 steps). With the fix
  on and drift removal on it is only the whole-box energy the model's steps made; with the fix on and drift removal
  off it is constant. So the script draws it for fix-off runs only.
- Temperatures in the pictures count 191 atoms' worth of motion (the box as a whole is at rest), 192 only with the
  thermostat on and drift removal off. The run summaries and this card count 192: the start of the runs without
  thermostat is 479.65 K here and 482.16 K in the pictures.

Review record of the script: sixth look (commit 20657e1): not fit; four faults in the pictures (a cross on runs that
had reached their planned length; lines that did not begin at the shared start; the 450 K line 2.34 K too high for the
scale drawn; unfinished runs shown as ordinary points in the table picture). Repaired. Seventh look (c938f96): fit for
the table, the table picture and pictures without vertical limits; two faults with limits (a run that ended outside
the range had no mark; labels at the first place a line left the range, on top of each other). Repaired (faefdc4).
Eighth look (faefdc4): both repaired; one fault left (labels of two or more ended runs in one panel could lie on each
other). Repaired (1e364ff): labels inside a panel are placed by their own width so that none lies on another.
**Ninth look, 19 Dec (1e364ff): fit to be used on the results.** The code is left exactly as reviewed.

Left as it is, none of it gives a wrong or misleading picture (from the ninth look): in a four-panel picture a label
of an ended run can be written to the left of its point without need and reach past the panel's left side; labels of
runs that end at nearly the same height can stand several rows from their lines (they stay joined by a thin line); a
label can cover another run's cross (that run's own label still says "ended at"); a right-edge label can lie on the
last number of the time axis. If one of these spoils a picture of the real runs, repair it then, with a review.

## Results (read 22 Dec 2026; all 98 runs ended on 22 Dec 12:14, on one card)

Read with `eval/paper_water_graphs.py` at the reviewed commit 1e364ff from the record files of the set (copies:
`paper_water/part*.tgz` in the laptop's `claude-cluster` folder). Pictures and the table as a file:
`experiments/paper_water/results_100ps/`. 86 runs reached 100 ps. 4 were ended by the stop rule for heat (1 fs and
4 fs alone, with rotation on). 8 runs of the 64 fs model with the energy fix on ended on values that are not numbers
within 1 to 17 steps (the fix would have to take out more kinetic energy than there is); two of them have a single
record and are not read by the graph script.

**Check of our own thermostat.** In every thermostat-only run, the energy that the model's steps put in per fs
(slope of column 3) and the mean temperature offset give a thermostat time of 2 x offset / rate = 94 to 103 fs; the
input says 100 fs. So the offsets below are what these model files do under this thermostat.

**1. The sanity test fails: the paper's thermostat-only numbers are not reproduced.** Mean temperature minus 450 K
(all atoms; K), thermostat only, rotation and drift removal on as in the paper:

| step | paper | ours | ours, rotation off | energy put in by the model, ours (K per atom per fs) | paper, implied |
|---|---|---|---|---|---|
| 1 fs | +33.8 | +101.0 +/- 1.0 | +1.7 +/- 1.3 | +1.97 | +0.68 |
| 4 fs | +10.7 | +198.3 +/- 1.4 | -22.0 +/- 0.7 | +3.95 | +0.21 |
| 8 fs | | -40.6 +/- 0.8 | -46.9 +/- 0.7 | -0.85 | |
| 16 fs | -22.5 | +1.0 +/- 1.1 | -15.9 +/- 0.8 | -0.003 | -0.45 |
| 32 fs | | -74.3 +/- 1.0 | -73.6 +/- 1.4 | -1.55 | |
| 64 fs | | +1301 +/- 15 | +1264 +/- 46 | +28.1 | |

With thermostat and energy fix both on, all atoms: -0.1, +0.2, +0.9, -0.4, +0.4 K for 1 to 32 fs (paper: +0.2, -0.7,
+0.4 for 1, 4, 16 fs). This row comes out near zero for any model, so it does not test much. Not explained yet.
Checked and the same as in the authors' archive: the input file (Langevin, 100 fs, seed), the order of a step
(thermostat, drift removal, rotation, model, rotation back, drift removal, thermostat), the rotation routine (uniform,
mirror images half the time). The neighbour search of the cluster's environment (vesin 0.6.2) gives the same pairs
for a rotated and for a mirrored box (tested 22 Dec). The model card of the published files says they are the
models of the paper; the authors' archive holds no model files. The models' injection is there from the first 50 fs
(1 fs: 1.5, 4 fs: 2.7 K per atom per fs) and does not grow with temperature, so it is not a runaway.

**2. Without thermostat and energy fix every model leaves 450 K** (rotation and drift removal on). 1 fs: above
1,000 K after 0.85 ps, ended at 8.7 ps. 4 fs: above 1,000 K after 0.45 ps, ended at 3.0 ps. 8 fs: below 100 K after
3.45 ps, 11 K at the end. 16 fs: stays near the ordinary simulation for about 10 ps, then cools, 215 K in the last ps.
32 fs: below 100 K after 1.15 ps, 18 K. 64 fs: below 100 K after 0.86 ps, 12.5 K. The ordinary simulation keeps its
total energy within 0.10 K per atom over 100 ps (check 3) and ends at 453 K.

**3. The random rotation changes the outcome.** With rotation off (drift removal on), models alone: 1 fs heats slowly
(812 K in the last ps, no stop), 4 fs cools (110 K), 8 fs 0.3 K, 16 fs 1.2 K, 32 fs 26 K, 64 fs 38 K. Thermostat
only: see the table. Rotation adds heat for the 1, 4 and 16 fs models and changes little for 8, 32 and 64 fs. Drift
removal on or off changes little. Reading, not yet tested: the model's answer depends a little on the direction the
box is seen from; a new random direction at every step turns that into a random kick at every step, and random kicks
add energy.

**4. With both corrections on the total is right and the parts are not.** Mean temperature minus 450 K of oxygen and
hydrogen (rotation on): 1 fs -57.2 / +28.1; 4 fs -98.8 / +49.0; 8 fs +32.5 / -14.7; 16 fs -7.8 / +3.3; 32 fs
+36.7 / -17.5; ordinary simulation -1.4 / -1.8. Paper (Langevin, fix on): 1 fs -1.4 / +0.9; 4 fs -1.9 / -0.1; 16 fs
+2.9 / -0.8. (The paper's rows for its other thermostat, which acts on all atoms together, read -58.6 / +28.2 at
1 fs.)

**Predictions of 19 Dec.** 1 (models alone: 1 and 4 fs heat, 16 fs cools): directions right, times wrong (predicted
0.30, 0.95 and 0.45 ps for a move of 100 K at 1, 4 and 16 fs; measured 0.22, 0.12 and 12 ps). 2 (thermostat only within 5 K of the paper): wrong, see 1 above. 3 (fix
only: total energy flat, oxygen and hydrogen apart): right. 4 (both on within 2 K): right. 5 (ordinary simulation keeps
energy to 1 K per atom): right. Rotation off was predicted to matter little: wrong.

## Rotation tests (run 23 Dec 2026, 22:04 to 22:43, torrnode7 card 5, with Lauren's written yes of 22:03)

Question: which part of the random rotation makes the 1 fs and 4 fs models put in so much more energy than with the
rotation off (thermostat only: +101 and +198 K against +2 and -22 K), and does any variant give the paper's numbers?
The rotation of the set, as in the authors' own runs, is a new uniformly random rotation at every step that is also
a mirror image half the time. Three variants, each as 5 ps runs of the 16, 4 and 1 fs models with the thermostat on,
the energy fix off and drift removal on (nine runs, about 40 minutes on one Quadro RTX 6000):

| kind | what the model is shown at every step | what it would tell |
|---|---|---|
| proper | a new random rotation, never a mirror image | whether the mirror images are the cause |
| mirror | no turning; inverted through the origin half the time | the other half of the same question |
| fixed | one random rotation, the same at every step | whether the heat comes from the direction changing at every step |

Together with rotation off and the set's own rotation these make a two-by-two table (turning or not, mirror images or
not), plus the fixed direction as a control. Compared by the energy the model's steps put in per fs (column 3) over
the first 5 ps, against the first 5 ps of the set's runs of the same name.

Code: `eval/paper_water_rotation.py` (runs `eval/paper_water.py` unchanged in the same process after replacing the
one routine flashmd takes its rotation matrix from; writes `rotation_kind.json` into each run's folder) and
`scripts/run_paper_water_rotation.sh` (one card; the set's lock files, card check before every run, private pet_mad
cache, model files compared with the set's by sha256). Start, from the root of the cluster copy:
`tmux new-session -d -s pw_rot "CARD=<free card> bash scripts/run_paper_water_rotation.sh >> results/paper/water/run_paper_water_rotation_$(hostname -s).log 2>&1"`.
Results go to `results/paper/water/rotation_<time>_<node>/<kind>/<run name>/`.

Review: tenth look, 23 Dec (commit c077a6e): not fit; one fault (with a relative folder the rotation record was not
written, because the runner changes the working folder; the start script would have stopped after its first run).
Repaired. Eleventh look, 23 Dec (d7b5a07): fit to run as it is. The reviewer also confirmed on the node that the
installed flashmd looks the routine up at every step, and that the fixed rotation should be the same in all three
runs (a turn of 120.6 degrees, beginning 0.0672, -0.7638, -0.6420).

Run: the copy `/storage3/lauren/code/jepa_paper` was brought to d7b5a07 by git (files as reviewed, compared by
sha256). A first start at 21:50 was refused by the session's own permission check, because Lauren's message then
("you should be able to connect") was not an explicit yes; she gave it in writing at 22:03. Started at 22:04 in tmux
session `pw_rot` on card 5 (cards 0 and 1 were in use by the step-length chat's measurement). All nine runs reached
5 ps with exit code 0; the last ended at 22:43:32. Results: `results/paper/water/rotation_20261223_220410_torrnode7/`
(61 MB), log `results/paper/water/run_paper_water_rotation_torrnode7.log`. Record files copied to Lauren's laptop as
`claude-cluster/paper_water/rotation_tests_small.tgz`.

Also checked on 22 and 23 Dec, without a run: the authors' archive has the same input file, the same order of a step
and the same rotation routine (their frozen i-PI) as ours; the published model files are NanoPET models exported on
1 June 2025 from the authors' own working folder; the neighbour search of the node's environment gives the same
pairs for a rotated and for a mirrored box. The first version of the paper (May 2025) already reports about +34 K
for the 1 fs model with the thermostat only.


### Results of the rotation tests

Read with `eval/paper_water_rotation_table.py` (uses the reviewed reader unchanged; 9 built-in checks). Table and
picture: `experiments/paper_water/results_rotation_tests/`. Thermostat on, energy fix off, drift removal on. "off" and
"both" are the first 5 ps of the 100 ps set's runs `m<S>_Ton_Foff_Roff` and `m<S>_Ton_Foff`. Temperature: mean of
column 4 from 1 ps to 5 ps minus 450 K (the runs start from freshly drawn velocities, 415.5 K at step 0). Energy put
in: fitted slope of column 3 over 0 to 5 ps, K per atom per fs. A 5 ps run cannot resolve temperature differences
under about 10 K (4 ps means inside the 100 ps runs scatter by 4.3 to 6.4 K; the +- from 0.5 ps blocks in the table
file, 2.2 to 9.4 K, is on the low side).

| model | version of the rotation | temperature - 450 K | oxygen | hydrogen | energy put in |
|---|---|---|---|---|---|
| 1 fs | off: no rotation | +3.5 | +13.4 | -1.4 | +0.046 |
| 1 fs | fixed: one rotation, the same at every step | -6.0 | +7.5 | -12.7 | +0.017 |
| 1 fs | proper: new rotation every step, no mirror image | +95.1 | +29.6 | +128.2 | +2.070 |
| 1 fs | mirror: no rotation, mirror image on half the steps | +96.3 | +33.9 | +127.9 | +1.911 |
| 1 fs | both, as published | +109.4 | +42.2 | +143.5 | +2.070 |
| 4 fs | off | -18.8 | +1.7 | -29.1 | -0.394 |
| 4 fs | fixed | -19.3 | +2.2 | -30.0 | -0.396 |
| 4 fs | proper | +199.6 | +75.8 | +262.3 | +4.008 |
| 4 fs | mirror | +198.0 | +84.8 | +255.3 | +3.895 |
| 4 fs | both, as published | +194.4 | +78.0 | +253.4 | +3.926 |
| 16 fs | off | -13.7 | -7.6 | -16.8 | -0.297 |
| 16 fs | fixed | -14.3 | -5.9 | -18.5 | -0.296 |
| 16 fs | proper | +1.7 | -12.2 | +8.6 | -0.028 |
| 16 fs | mirror | +10.8 | -4.7 | +18.6 | +0.071 |
| 16 fs | both, as published | +2.2 | -8.9 | +7.8 | +0.022 |

Paper (authors' table, universal models, Langevin, energy fix off, 100 ps): +33.8, +10.7, -22.5 K for 1, 4, 16 fs,
with oxygen and hydrogen within 5.3 K of each other (O +36.2 / H +32.8; +7.3 / +12.5; -20.9 / -23.5).

Checks of the records: kind as asked; one matrix for every step (5000, 1250, 312); mirror images 2522, 626 and 172 in
the mirror runs, none in the others; the fixed rotation is the same in the three runs (a turn of 120.6 degrees, first
row 0.0672, -0.7638, -0.6420, as the reviewer expected); model files those of the set (sha256).

What the three tests were to tell, scored:
- proper (are the mirror images the cause?): no. Without mirror images the result is that of the published setting.
- mirror: mirror images alone, without any rotation, also give the result of the published setting.
- fixed (does the heat come from the direction changing at every step?): yes. One fixed rotation gives the result of
  no rotation.

So for each of the three models there are two groups: the direction the model sees stays the same at every step (off,
fixed), or it changes between steps (proper, mirror, both). Within a group the versions agree within the noise of 5 ps
runs. Between the groups the energy put in differs by 2.0 (1 fs), 4.3 to 4.4 (4 fs) and 0.27 to 0.37 (16 fs) K per
atom per fs. The extra kinetic energy is mostly in the hydrogen atoms: hydrogen is above oxygen by 94 to 101 K (1 fs)
and 170 to 186 K (4 fs) in the changing-direction runs, and below it by 15 to 20 K and 31 to 32 K in the others.

Reading (an inference, not tested): the model's answer has a part that stays fixed to the model's own axes instead of
turning with the box, and that part is nearly the same for a box and its mirror image. Shown from one direction, it
is the same small push at every step and does not heat. Shown from a direction that changes, it is a kick in a new
direction at every step, which heats. If the part changed freely with the direction, the mirror-only version would be
expected to heat about half as much as the others; it heats as much. A one-step measurement (the same state shown
from many directions and mirrored) would test this directly; not built.

None of the five versions gives the paper's temperatures, and the paper's runs do not show the oxygen and hydrogen gap
of our changing-direction runs.

Review, twelfth look (23 Dec, script at 4ae718a): numbers and script fit to be reported; all 15 rows recomputed from
the record files by the reviewer's own code (largest difference 0.049 K and 0.0005 K per atom per fs). Three points,
none changing a number: the +- is on the low side (above); the script's description gave a wrong reason for leaving
out the first picosecond (corrected afterwards in the description only; the script still writes the same table byte
for byte, sha256 93d77c216a1f4bb3...); `check_rotation_record` compares only the model file with the set's run (the
reviewer compared the other settings himself: no difference). On the picture: the paper's values are 100 ps means
while ours are 1 to 5 ps, and for the 16 fs model "extra heat" means relative to no rotation (the changing-direction
runs sit near 450 K and the others 14 K below).

## The published model files were replaced on 1 June 2025 (found 23 Dec 2026)

The authors' Hugging Face page (lab-cosmo/flashmd) has two versions of the six files `flashmd_<S>fs.pt`:

| commit | date | message | file format inside |
|---|---|---|---|
| 709c1baee30d18a2ad8b0c105a34753e0d42c342 | 25 May 2025 (the day of the paper's first version on arXiv) | Add FlashMD models | metatensor 0.7.3 |
| f0067e871ed6fa8a3d1ecf880aa46662f6245a99 | 1 June 2025 | Upload metatomic models | metatomic 0.1.1 |

All our runs used the second version (sha256 of each file equals `model_sha256` in the run summaries). Both versions
were downloaded into the cloud workspace and compared as zip archives, without loading them as models: each holds 98
weight arrays of 1 kB or more (49.54 MB, 32-bit floats, same sizes in the same order in both versions).

| model | weight arrays identical in the two versions | middle correlation of matching arrays (reviewer) |
|---|---|---|
| 8 fs, 64 fs | all 98 | (identical) |
| 1 fs | none | 0.997 |
| 4 fs | none | 0.974 |
| 16 fs | none | 0.9993 |
| 32 fs | none | 0.998 |

So the 8 and 64 fs models were only re-exported in a new file format, and the 1, 4, 16 and 32 fs models have different
weights since 1 June 2025: closely related to the first ones, which fits further training or another checkpoint of
the same training (the reviewer's inference). Inside the files, the first uploads were exported between 8 and 11 May
2025. sha256 of the first uploads: 1 fs dbf5de6d..., 4 fs 43ea6e4b..., 8 fs 0c8bdd5b..., 16 fs 711f873f...,
32 fs f9861264..., 64 fs 752d7148....

What this does and does not show: the paper's water table (already in the first arXiv version of 25 May 2025) uses the
1, 4 and 16 fs universal models, which are three of the four that changed. The files do not say which weights the
table was made with, and the authors' archive holds no model files. The test that would say: the same thermostat-only
water runs with the first-upload files. They are in the older file format, so the run script needs a way to load them
(not built; no run asked for yet). Checked by the reviewer (twelfth look, statement e): yes, different weights, not a
harmless cause (same number format and byte order; a re-export left the 8 and 64 fs arrays untouched).

## One-step measurement by direction, and what is inside the two versions of the files (30 Dec 2026)

Code: `eval/paper_water_one_step.py` (22 built-in checks). Run on the processor in a copy of the node's software
versions (torch 2.5.1, metatensor-torch 0.7.6, metatomic-torch 0.1.3, metatrain 2025.10, flashmd 0.1.2). Files of the
first upload are loaded with the interface they were exported for (metatensor.torch.atomistic) and run with the code
stored inside them; replaced files through metatomic, as flashmd does.

What is inside the files. Besides the weights, each file stores the model's code. One part of that code keeps the
whole-box motion: it shifts the predicted displacements and momenta so that the box moves as its total momentum says.

| file | stored code keeps whole-box motion by | exported |
|---|---|---|
| first upload 4 fs ("universal_4fs"), 16 fs ("universal_16fs") | the same momentum shift for every atom (plain mean over atoms) | 8 and 9 May 2025 |
| first upload 1 fs, 8 fs ("v3"), 32 fs ("v3"), 64 fs ("v2") | the same velocity shift for every atom (mass-weighted, per structure) | 10 and 11 May 2025 |
| all six replaced files | the same velocity shift for every atom | 1 June 2025 |

The two ways differ, for the same raw answer of the network, by dP (1/N - m_i/M) on atom i, where dP is the total
momentum the raw answer adds: under the first way every atom loses dP/N, under the second atom i loses m_i dP/M. A
network trained under the first way is never penalised for a raw answer with a wrong total momentum (it is removed
before the loss), so dP can be anything; run under the second way, that dP is spread by mass and the light atoms keep
a shift.

The measurement. One state, one step, shown from 12 random directions (6 of them mirrored) plus the identity and the
inversion, the answers turned back; three states (the authors' start and two fresh draws of the momenta at 450 K).
"Kick": kinetic energy of the differences between directions of the new momenta, K per atom per step (what a new
random direction at every step adds per step). "Fixed vector": the part of the kick that is one fixed vector per kind
of atom in the model's own axes. "Runs gained": energy put in per step in the 100 ps set, rotation on minus off.

| file | stored code | kick | hydrogen | oxygen | fixed vector | displacement spread (A) | runs gained |
|---|---|---|---|---|---|---|---|
| first upload 1 fs | equal velocity | 0.07 | 0.09 | 0.02 | 0.04 | 0.0002 | |
| replaced 1 fs | equal velocity | 1.87 | 2.49 | 0.63 | 1.70 | 0.0021 | +1.9 |
| first upload 4 fs | equal momentum | 0.09 | 0.12 | 0.03 | 0.03 | 0.0012 | |
| replaced 4 fs | equal velocity | 15.5 | 20.6 | 5.2 | 13.0 | 0.0064 | +17.5 |
| replaced weights in first-upload code, 4 fs | equal momentum | 0.03 | 0.04 | 0.01 | 0.00 | 0.0007 | |
| first-upload weights in replaced code, 4 fs | equal velocity | 7.3 | 9.7 | 2.4 | 5.8 | 0.0222 | |
| first upload 8 fs = replaced 8 fs (same weights) | equal velocity | 0.61 | 0.73 | 0.38 | 0.05 | 0.0055 | +0.6 |
| first upload 16 fs | equal momentum | 0.43 | 0.56 | 0.19 | 0.08 | 0.0066 | |
| replaced 16 fs | equal velocity | 0.40 | 0.50 | 0.19 | 0.02 | 0.0134 | +5.1 |
| replaced weights in first-upload code, 16 fs | equal momentum | 0.38 | 0.48 | 0.19 | 0.01 | 0.0057 | |
| first-upload weights in replaced code, 16 fs | equal velocity | 0.43 | 0.56 | 0.19 | 0.07 | 0.0126 | |
| first upload 32 fs | equal velocity | 3.4 | 4.5 | 1.3 | 0.03 | 0.0222 | |
| replaced 32 fs | equal velocity | 3.0 | 3.7 | 1.4 | 0.04 | 0.0223 | -1.6 |
| first upload 64 fs = replaced 64 fs (same weights) | equal velocity | 4.6 | 5.9 | 2.0 | 0.13 | 0.0344 | 0.0 |

The three states agree within 0.03 K (1 and 4 fs), 0.1 K (8, 16 fs) and 0.9 K (32, 64 fs).

Reading:
- 1 fs and 4 fs: the replaced files have a kick of 1.9 and 15.5 K per atom per step, nearly all of it one fixed vector
  per kind of atom in the model's own axes, mostly on the hydrogen atoms. The 100 ps runs gained 1.9 and 17.5 K per
  step from the rotation: the one-step number accounts for the heat. The first-upload files have a kick under 0.1 K.
- 4 fs, the swaps: the replaced weights in the first-upload code give 0.03 K; the first-upload weights in the
  replaced code give 7.3 K. So for the 4 fs model the heat under rotation is made by the stored code not fitting the
  weights (weights trained with the equal-momentum shift, exported on 1 June with the equal-velocity shift), not by
  the weights. For 1 fs no such swap exists (both versions store the equal-velocity code); there the first-upload
  weights fit that code and the replaced weights do not.
- 16 fs: the momentum kick is 0.4 K in all four combinations and does not account for the +5.1 K per step of the
  runs. What changes with the stored code is the spread of the displacements, 0.013 A with the replaced code against
  0.006 to 0.007 A with the first-upload code, whichever the weights. Displacements in a new direction at every step
  stretch bonds and add potential energy; this program does not measure that energy. An inference, to be tested by
  the runs below.
- 8 fs: 0.6 K per step, as the runs. 32 and 64 fs: kicks of 3 to 5 K per step with no fixed vector, and the runs show
  no heat from the rotation (-1.6 and 0.0): for the long steps the differences between directions are not a kick
  added on top of the step. Not understood further.
- Caution: for this box the hydrogen and oxygen mean vectors are tied (128 c_H + 64 c_O = 0, because every answer has
  the same total momentum), so the two estimates of dP/N the program prints are equal by construction and are no
  evidence for the reading. The evidence is the swap.

## First-upload files: runs (planned 30 Dec 2026, Lauren's written yes of 30 Dec)

Question: do the files first uploaded with the paper (25 May 2025) give the paper's thermostat-only temperatures
(+33.8, +10.7, -22.5 K for 1, 4, 16 fs; oxygen and hydrogen within 5.3 K of each other)?

Six runs of 20 ps: the first-upload 1, 4 and 16 fs files, thermostat on, energy fix off, drift removal on, rotation on
and off. Program: `eval/paper_water_older_format.py` (runs `eval/paper_water.py` unchanged; a stand-in lets flashmd's
stepper drive a file of the older interface; 28 built-in checks; `--check` compares one real step through flashmd's
stepper with the same step through the older interface directly: 2.5e-07 of the momenta's root mean square for the
16 fs file on the processor). Start: `scripts/run_paper_water_first_upload.sh`. Reading:
`eval/paper_water_first_upload_table.py` (9 built-in checks).

Predictions, written before the runs (Claude's):
1. First-upload 1 fs and 4 fs files: rotation on and off give temperatures within 15 K of each other (no large heat
   from the rotation): 90%.
2. First-upload 16 fs file: rotation on is less than 10 K above rotation off (against +17 K for the replaced file):
   65%.
3. With the rotation on, all three first-upload files are within 10 K of the paper's temperatures: 50%. The 4 fs and
   1 fs files each within 10 K: 60% each.
4. With the rotation on, oxygen and hydrogen are within 15 K of each other for all three first-upload files: 75%.

Review of the first-upload code. Thirteenth look, 30 Dec (commit 5a2f4ba): not fit to run; two faults. B1: the
stand-in for metatomic's loader also caught PET-MAD's own file, which pet_mad loads through the same name, so every
run would have stopped while the potential was built, before its first step (shown end to end with the real i-PI,
flashmd, metatomic and pet_mad on the processor). B2: `--check` compared a model's first call in a fresh process with
a later call; on the processor a first call sometimes differs from all later calls on the same input (up to 2.4e-3 of
the momenta's root mean square; cause not found; also seen for a replaced file through metatomic, so it is neither
the wrapper nor the older interface), which made the check fail in 4 of 9 tries. Both repaired (02ee479): files that
are not of the older interface go to metatomic's own routine and are listed in the record; each route is called once
before the call that is compared; an interrupted run keeps the runner's exit code 3; a fetched file's fingerprint is
checked before it gets its final name. Fourteenth look, 30 Dec (02ee479): fit to run as it is. End to end on the
processor: all six runs of the unchanged start script, calls equal to steps, the potential's file passed on; the
first-upload 8 fs file through the wrapper gives byte-identical records to the replaced 8 fs file through the runner
(same weights), rotation on and off. `--check` 20 of 20. Could not be tested there: anything on a graphics card, the
real PET-MAD, the real download from the node.

The reviewer's own recomputation of the one-step numbers (own directions, states and evaluation), 4 fs, K per atom
per step: first upload 0.084, replaced 15.4, replaced weights in first-upload code 0.029, first-upload weights in
replaced code 7.0; 1 fs: 0.066 and 1.63 (ours 1.87: the choice of 12 directions moves a kick by about a tenth, more
than the 0.03 K between states, which share the directions). Directly: for the same weights, input and direction the
two stored codes give momenta that differ by exactly one vector per kind of atom (hydrogen 0.074, oxygen 0.148 in
ASE's momentum unit, scatter within a kind 1e-7, the same in three states), with a kinetic energy of 15.8 to 15.9 K
per atom for the replaced weights and 8.4 to 8.5 K for the first-upload weights. "Trained with the equal-momentum
shift" is an inference: the files do not show how the weights were trained.

Remarks of the fourteenth look on the reading script `eval/paper_water_first_upload_table.py` (none blocking; windows
and numbers recomputed by the reviewer from stand-in runs, every printed digit agrees): it does not look at
`models_loaded` in the record; if a run ends before 5 ps it stops and writes nothing; in the picture the panel titles
say "0 to 20 ps" while the mean starts at 1 ps, "paper" is a 100 ps mean and the picture says "original file" where
the table says "first-upload file". For reference, the replaced files over 1 to 20 ps (reviewer): 1 fs +2.9 (rotation
off) and +102.6 (on); 4 fs -23.2 and +202.0; 16 fs -17.0 and +4.2.

Run: the node's copy `/storage3/lauren/code/jepa_paper` was brought to e7cdb98 by git (the reviewed files compared by
sha256: equal to 02ee479's). Started 30 Dec 17:16 in tmux session `pw_first` on card 5 of torrnode7 (all eight cards
were free). The three first-upload files were fetched from the authors' page by the script (sha256 as expected), the
built-in tests passed (exit codes 0, 0, 0), and one step two ways agreed for the three files on the node (2.5e-07,
2.5e-07 and 2.4e-07 of the momenta's root mean square). Runs go to
`results/paper/water/first_upload_20261230_171808_torrnode7/first_upload/`; log
`results/paper/water/run_paper_water_first_upload_torrnode7.log`. Order: 16 fs (rotation on, off), 4 fs, 1 fs.

