# Paper results, water: the published models with the paper's corrections on and off

Status (19 Dec 2026): code written and tested without a graphics card; review record at the end. Nothing has run on the
cluster. Running needs Lauren's written yes for each named step.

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
- Two more things happen at every step and are kept on in all our runs (neither uses the true potential or a target
  temperature): the box is given a random rotation or mirror image before the model sees it, which is undone
  afterwards; and the motion of the box as a whole is removed.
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
   temperature has moved by 100 K after about 150 fs, 470 fs and 220 fs. Direction: 85% sure. Times within a factor of
   three: 60%. For the 8 and 32 fs models (not in the paper's table) our organic one-step numbers say both cool: 65%.
   For the 64 fs model they say the total energy climbs by more than 100 K per atom within ten steps: 60%.
2. **Thermostat only.** We get the paper's +34, +11, -22 K to within 5 K: 75%. This is the check that we run what
   they ran. If it fails, nothing else is interpreted until the difference is found.
3. **Energy fix only.** Total energy is flat (less than 1 K per atom over the run, by construction): 90%. Oxygens and
   hydrogens end at different temperatures; for the 1 fs model hydrogens hotter than oxygens by more than 20 K: 60%
   (the paper's runs with a weak, global thermostat show oxygens 59 K cold and hydrogens 28 K hot). Whether the mean
   temperature drifts while the total energy is flat is open: it would mean potential energy is being traded for
   kinetic energy, the split Lauren asked for.
4. **Both on.** Within 2 K of 450 K for all three of the paper's step lengths: 80%.
5. **Ordinary simulation, thermostat off.** Total energy changes by less than 1 K per atom in 100 ps: 80%.

## Assumptions, and how each is checked

1. *PET-MAD 1.0.0 is the potential the published models imitate.* Our check of 30 Oct: version 1.0.0 reproduces the
   authors' training pairs to 5e-8 A, version 1.0.2 does not. The authors' water input names a file
   `pet-mad-v1.0.1.pt`, which we do not have. Every run prints the potential energy of the start state next to the
   value the authors' no-thermostat test starts from (-951.1800 eV). If they agree to 0.05 eV the two potentials are the
   same for our purpose. If not, the runs are still a fair test of the models against PET-MAD 1.0.0, but prediction 2
   may miss for that reason, and getting version 1.0.1 would need a download (a new yes).
2. *flashmd 0.1.2 steps as the paper's code did.* The paper used an earlier copy of the package (called skipmd, in the
   archive). Read side by side on 19 Dec: the same energy rescaling, the same random rotation with mirror images, the
   same removal of whole-box motion, the same order of half thermostat, step, half thermostat. The project's page says
   the paper's results need flashmd 0.1.2, which is what the cluster has. The page also names ase 3.24.0; the cluster
   has 3.29.0, and ase is used here only to read the start file.
3. *The start state is an equilibrated one.* Its stored kinetic energy is the number the authors' own test starts from.
4. *One start per setting*, as in the paper. How much a model-alone run varies from start to start is not known;
   repeats can be made later with other random momenta (`--velocities thermal --seed`).
5. *i-PI 3.3.1 against the authors' frozen copy.* Only the name of the potential interface differs in the input
   (metatomic; earlier metatensor). Prediction 2 is the test.

## Steps (each needs its own yes)

1. `export`: write PET-MAD 1.0.0 as a file for i-PI (no graphics card, about a minute, nothing downloaded).
2. `trial`: six runs of 100 to 200 steps on one free card (a few minutes). Prints seconds per step and the card-hours
   the set would take. This is also the first time the pieces run together, so it is the smoke test.
3. `set`: the 26 runs, one at a time on each named free card.

Commands are at the top of `scripts/run_paper_water.sh`. Results go to `results/paper/water/`.

Not written yet: the script that turns `md.out` into graphs (kinetic, potential and total energy against time per step
length; oxygen and hydrogen temperatures; the paper's table next to ours; the spacing curves next to the authors'
stored ones). It will be reviewed before it is used.

## Review record

(to be filled in)

## Results

(none yet)
