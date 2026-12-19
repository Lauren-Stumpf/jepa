"""
Paper results, liquid water: the published FlashMD models with the paper's two corrections switched on and off.
See experiments/paper_water/card.md.

The FlashMD paper (Bigi, Chong, Kristiadi, Ceriotti, arXiv 2505.19350) does not run its models alone. Every
simulation in its main results has two corrections:
  - the "energy fix": after every step of the model, the potential energy is worked out with the true potential
    (PET-MAD), and all momenta are multiplied by one number so that the total energy is what it was before the step
    (positions are not changed);
  - a thermostat (in the water runs: Langevin, time constant 100 fs).
This script runs ONE simulation of the paper's water box (192 atoms at 450 K; experiments/paper_water/water.xyz is
the authors' start file) for one choice of
  --kind        flashmd (a published model takes the steps) or reference (ordinary simulation: i-PI's own time
                stepping with PET-MAD forces, 0.25 fs steps)
  --thermostat  on or off
  --fix         on or off (the energy fix; only for --kind flashmd)
so that the four combinations and the matching ordinary simulations can be compared.

Everything else follows the authors' run script (water/nvt-langevin/run_skipmd.py and input_skipmd.xml in their
archive, Materials Cloud doi 10.24435/materialscloud:b7-xq):
  - the simulation program i-PI, driven from python;
  - the authors' own stepping functions, unchanged: flashmd.ipi.get_nvt_stepper (thermostat on) and
    flashmd.ipi.get_nve_stepper (thermostat off) of flashmd 0.1.2, the version the paper's results need. Their
    switch rescale_energy is the energy fix. Their switch random_rotation (a random rotation or mirror image of the
    box before every model step, undone after it) stays on as in the paper unless --rotation off;
  - the recorded quantities, one line per step in md.out, in the authors' order and units: step, time (ps),
    conserved quantity, temperature (K), kinetic energy, potential energy, pressure, kinetic energy of the oxygens,
    kinetic energy of the hydrogens (energies in Hartree, i-PI's unit; total energy = kinetic + potential);
  - positions and velocities are saved every 16 fs (the authors save every step and thin afterwards).
Differences from the authors' runs, all named in experiments/paper_water/card.md: the potential file is PET-MAD
1.0.0 (theirs is called pet-mad-v1.0.1.pt); with the thermostat off the run starts from the momenta stored in the
start file, as their own no-thermostat test does (ablation/energy_enforcement/run_nve.py); the ordinary simulation
with the thermostat on uses the same Langevin thermostat as the model runs (theirs uses another thermostat).

While it runs, the script looks at the state every 64 fs and stops early if the temperature is not a number or is
above --stop_above_K (default 10 times the target: the box has come apart, and the potential means nothing there).
A run that cools is not stopped. What was reached, and why the run ended, is written to summary.json.

Checks (printed and saved in summary.json; none of them stops the run):
  1. start state: with --velocities file, the kinetic energy i-PI reports before the first step equals the kinetic
     energy of the momenta in the start file (11.9038 eV) to 0.001 eV. A wrong unit or a state that was not set
     would fail it.
  2. potential: the potential energy before the first step, next to the value the authors' own no-thermostat test
     starts from with their potential file (-951.1800 eV). A difference above 0.05 eV says that PET-MAD 1.0.0 and
     their file are not the same potential (the run is then still valid for PET-MAD 1.0.0; the card says what follows).
  3. reference runs with the thermostat off: the total energy at the last look minus at the start, per atom, in K.

Exit codes: 0 the planned length was reached; 2 the run ended early (stop rule or an error while stepping; the
files and summary.json are written); 1 nothing was run (a refusal, or the built-in tests failed).

It runs in the FlashMD environment (env.sh: flashmd 0.1.2, i-PI 3.3.1, pet_mad 1.4.3, metatomic), on one graphics
card. Started by scripts/run_paper_water.sh, not by hand.

  python eval/paper_water.py --selftest
  python eval/paper_water.py --export_potential 1.0.0 --out_dir results/paper/water/potential
  python eval/paper_water.py --kind flashmd --model <flashmd_16fs.pt> --step_fs 16 --thermostat off --fix off \
      --potential results/paper/water/potential/pet-mad-1.0.0.pt --extensions results/paper/water/potential/extensions \
      --out_dir results/paper/water/m16_Toff_Foff
  python eval/paper_water.py --kind reference --thermostat off --potential ... --extensions ... --out_dir results/paper/water/ref_Toff
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

KB_EV = 8.617333262e-5                 # Boltzmann constant, eV per K
MODEL_STEPS_FS = (1, 4, 8, 16, 32, 64)  # the published models
REFERENCE_STEP_FS = 0.25               # the authors' step for ordinary simulation of this box
START_FILE = "experiments/paper_water/water.xyz"
START_SHA256 = "7ac049cc6ed396b09f56041d75eb7d6410338996d9324fed1581812596c049bf"
START_KINETIC_EV = 11.9038             # kinetic energy of the momenta stored in the start file
PAPER_START_POTENTIAL_EV = -951.1800   # first entry of ablation/energy_enforcement/potential_energies_False.npy
N_ATOMS = 192
# the authors' list (water/nvt-langevin/input_skipmd.xml), unchanged, so the columns of md.out are theirs
PROPERTIES = "[ step, time{picosecond}, conserved, temperature{kelvin}, kinetic_md, potential, pressure_md, kinetic_md(O), kinetic_md(H) ]"


def on_off(text):
    if text not in ("on", "off"):
        raise argparse.ArgumentTypeError("on or off")
    return text == "on"


def run_name(kind, step_fs, thermostat, fix):
    """The folder name of a run: m16_Toff_Foff (16 fs model, thermostat off, energy fix off), ref_Ton (ordinary simulation)."""
    t = "Ton" if thermostat else "Toff"
    if kind == "reference":
        return f"ref_{t}"
    return f"m{int(step_fs)}_{t}_{'Fon' if fix else 'Foff'}"


def plan(kind, step_fs, length_ps, check_every_fs=64.0, traj_every_fs=16.0):
    """How many steps, and how often things are written. Returns a dict:
    n_steps   whole steps that fit in the length (the authors' rule: 100000 // 16 = 6250 steps for 100 ps);
    chunk     steps between two looks at the state (every check_every_fs, at least every step);
    traj      steps between two saved frames of positions and velocities (every traj_every_fs);
    props     steps between two lines of md.out: every step for a model; every 1 fs for the ordinary simulation,
              the shortest model step, so that every model line has a matching line."""
    if kind not in ("flashmd", "reference"):
        raise ValueError(f"kind is flashmd or reference, got {kind!r}")
    if not (isinstance(step_fs, (int, float)) and math.isfinite(step_fs) and step_fs > 0):
        raise ValueError(f"the step has to be a positive number of fs, got {step_fs!r}")
    if kind == "flashmd" and step_fs not in MODEL_STEPS_FS:
        raise ValueError(f"published models exist for steps of {MODEL_STEPS_FS} fs, got {step_fs}")
    if not (math.isfinite(length_ps) and length_ps > 0):
        raise ValueError(f"the length has to be a positive number of ps, got {length_ps!r}")
    n_steps = int(math.floor(length_ps * 1000.0 / step_fs + 1e-9))
    if n_steps < 1:
        raise ValueError(f"{length_ps} ps is shorter than one step of {step_fs} fs")
    every = lambda fs: max(1, int(round(fs / step_fs)))      # noqa: E731
    props = 1 if kind == "flashmd" else every(1.0)
    return {"n_steps": n_steps, "chunk": every(check_every_fs), "traj": every(traj_every_fs), "props": props}


def _plain_path(path, what):
    """i-PI reads the potential's settings as {key:value,key:value}; a path with one of these characters would be cut."""
    bad = [c for c in ",:{} \t\n'\"<>&" if c in path]
    if bad or not os.path.isabs(path):
        raise ValueError(f"the path of {what} has to be absolute and free of , : {{ }} quotes, <, >, & and spaces: {path!r}")
    return path


def make_xml(*, start, potential, extensions, step_fs, thermostat, temperature, tau_fs, seed, traj, props):
    """The i-PI input: the authors' input_skipmd.xml with the step, the thermostat (present or not), the strides, the
    name of the potential interface in i-PI 3.3 (metatomic; theirs is its older name, metatensor) and the paths filled in."""
    for value, what in ((start, "the start file"), (potential, "the potential file")):
        _plain_path(value, what)
    parameters = f"template:{start},model:{potential},device:cuda"
    if extensions:
        parameters += f",extensions:{_plain_path(extensions, 'the extensions folder')}"
    if thermostat:
        dynamics = (f"<dynamics mode='nvt'>\n"
                    f"            <timestep units='femtosecond'> {step_fs:g} </timestep>\n"
                    f"            <thermostat mode='langevin'><tau units='femtosecond'> {tau_fs:g} </tau></thermostat>\n"
                    f"         </dynamics>")
    else:
        dynamics = (f"<dynamics mode='nve'>\n"
                    f"            <timestep units='femtosecond'> {step_fs:g} </timestep>\n"
                    f"         </dynamics>")
    xml = f"""<simulation verbosity='low' threading='false'>
   <total_steps>10000000000</total_steps>
   <output prefix='md'>
      <trajectory stride='{int(traj)}' filename='pos' format='ase'> positions </trajectory>
      <trajectory stride='{int(traj)}' filename='vel' format='xyz'> velocities </trajectory>
      <properties stride='{int(props)}'> {PROPERTIES} </properties>
   </output>
   <prng>
      <seed>{int(seed)}</seed>
   </prng>
   <ffdirect name='driver' pbc="false">
      <pes>metatomic</pes>
      <parameters>{{{parameters}}} </parameters>
   </ffdirect>
   <system>
      <forces>
          <force forcefield='driver'></force>
      </forces>
      <initialize nbeads='1'>
        <file mode='ase'> {start} </file>
        <velocities mode='thermal' units='kelvin'> {temperature:g} </velocities>
      </initialize>
      <ensemble>
         <temperature units='kelvin'> {temperature:g} </temperature>
      </ensemble>
      <motion mode='dynamics'>
         {dynamics}
      </motion>
  </system>
</simulation>
"""
    ET.fromstring(xml)                       # stops here if the text is not well-formed
    return xml


def temperature_K(kinetic_eV, n_atoms):
    """Kinetic energy as a temperature: 2 E / (3 N kB). (i-PI's own temperature column leaves out the three motions of
    the box as a whole; for 192 atoms the two differ by half a percent.)"""
    return 2.0 * kinetic_eV / (3.0 * n_atoms * KB_EV)


def K_per_atom(energy_eV, n_atoms):
    """An energy as kelvin per atom, energy / (1.5 kB N), the unit of the earlier experiments."""
    return energy_eV / (1.5 * KB_EV * n_atoms)


def apart(a, b, cell):
    """The largest distance (A) between matching atoms of two sets of positions in a periodic box, whole boxes not
    counted (an atom moved by one box length is the same atom in the same place)."""
    frac = np.linalg.solve(np.asarray(cell, float).T, (np.asarray(a, float) - np.asarray(b, float)).T).T
    frac -= np.round(frac)
    return float(np.linalg.norm(frac @ np.asarray(cell, float), axis=1).max())


def advance(run_steps, look, n_steps, chunk, limit_K, n_atoms, log=print):
    """Take n_steps steps, `chunk` at a time. After every chunk look() gives (kinetic eV, potential eV); the run ends
    early when either is not a number, when the temperature is above limit_K, or when stepping raises an error.
    Returns (steps done, reason, looks) with looks a list of (steps done, kinetic eV, potential eV), the start first."""
    assert n_steps >= 1 and chunk >= 1 and limit_K > 0
    kin, pot = look()
    looks = [(0, float(kin), float(pot))]
    if not (math.isfinite(kin) and math.isfinite(pot)):
        return 0, "the start state has an energy that is not a number", looks
    done, t0 = 0, time.time()
    while done < n_steps:
        k = min(chunk, n_steps - done)
        try:
            run_steps(k)
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as err:                    # i-PI ends a broken run with sys.exit
            return done, f"error while stepping after {done} steps: {type(err).__name__}: {err}", looks
        done += k
        try:
            kin, pot = look()
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as err:
            return done, f"error while reading the state after {done} steps: {type(err).__name__}: {err}", looks
        looks.append((done, float(kin), float(pot)))
        if not (math.isfinite(kin) and math.isfinite(pot)):
            return done, f"an energy is not a number after {done} steps", looks
        T = temperature_K(kin, n_atoms)
        if T > limit_K:
            return done, f"temperature {T:.0f} K is above the stop limit of {limit_K:.0f} K after {done} steps", looks
        if len(looks) % 50 == 2:
            log(f"  {done} of {n_steps} steps, {T:.1f} K, {(time.time() - t0) / done:.4f} s per step")
    return done, "reached the planned length", looks


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_start(path):
    """The start file as an ASE Atoms object, after checks: it is the authors' file, 192 atoms, with stored momenta."""
    import ase.io
    got = sha256_of(path)
    if got != START_SHA256:
        raise ValueError(f"{path} is not the authors' start file (sha256 {got}, expected {START_SHA256})")
    atoms = ase.io.read(path)
    if len(atoms) != N_ATOMS or "momenta" not in atoms.arrays:
        raise ValueError(f"{path}: expected {N_ATOMS} atoms with stored momenta")
    return atoms


def check_settings(args):
    """Refusals before anything is started. Returns the plan."""
    if args.kind == "reference":
        if args.fix:
            raise ValueError("the energy fix belongs to the model runs; an ordinary simulation has none (leave --fix off)")
        if args.model:
            raise ValueError("an ordinary simulation takes no model file")
        step = REFERENCE_STEP_FS if args.step_fs is None else args.step_fs
    else:
        if not args.model:
            raise ValueError("--kind flashmd needs --model, the published model file for this step")
        if args.step_fs is None:
            raise ValueError("--kind flashmd needs --step_fs")
        step = args.step_fs
    if args.velocities is None:
        args.velocities = "thermal" if args.thermostat else "file"
    if args.velocities not in ("file", "thermal"):
        raise ValueError("--velocities is file or thermal")
    if not (args.temperature > 0 and args.tau_fs > 0):
        raise ValueError("temperature and thermostat time have to be positive")
    args.step_fs = step
    args.stop_above_K = 10.0 * args.temperature if args.stop_above_K is None else args.stop_above_K
    return plan(args.kind, step, args.length_ps, args.check_every_fs, args.traj_every_fs)


def export_potential(version, out_dir):
    """Write PET-MAD as a file i-PI can load, with the authors' own function (pet_mad 1.4.3). For version 1.0.0 that
    function also writes a folder "extensions" next to the file, which i-PI needs. Nothing existing is replaced."""
    os.makedirs(out_dir, exist_ok=True)
    name = f"pet-mad-{version}.pt"
    target = os.path.join(out_dir, name)
    for existing in (target, os.path.join(out_dir, "extensions")):
        if os.path.exists(existing):
            print(f"{existing} exists; nothing is overwritten")
            return 1
    from pet_mad._models import save_pet_mad
    back = os.getcwd()
    os.chdir(out_dir)                                   # save_pet_mad writes "extensions" in the working directory
    try:
        save_pet_mad(version=version, output=name)
    finally:
        os.chdir(back)
    if not os.path.isfile(target):
        print(f"{target} was not written")
        return 1
    note = {"pet_mad_version": version, "file": name, "sha256": sha256_of(target),
            "extensions_folder": os.path.isdir(os.path.join(out_dir, "extensions")), "written": time.strftime("%F %T")}
    with open(os.path.join(out_dir, f"pet-mad-{version}.json"), "x") as f:
        json.dump(note, f, indent=1)
    print(json.dumps(note, indent=1))
    return 0


def run(args, p):
    """One simulation. Heavy libraries are imported here, so the built-in tests need none of them."""
    start_path = os.path.abspath(args.start)
    start_atoms = read_start(start_path)
    potential = os.path.abspath(args.potential)
    extensions = os.path.abspath(args.extensions) if args.extensions else ""
    for path, what in ((potential, "the potential file"),) + (((os.path.abspath(args.model), "the model file"),) if args.model else ()):
        if not os.path.isfile(path):
            print(f"missing {what}: {path}")
            return 1
    if extensions and not os.path.isdir(extensions):
        print(f"missing the extensions folder: {extensions}")
        return 1
    out_dir = os.path.abspath(args.out_dir)
    if os.path.exists(out_dir):
        print(f"{out_dir} exists; nothing is overwritten")
        return 1
    xml = make_xml(start=start_path, potential=potential, extensions=extensions, step_fs=args.step_fs,
                   thermostat=args.thermostat, temperature=args.temperature, tau_fs=args.tau_fs, seed=args.seed,
                   traj=p["traj"], props=p["props"])
    model_path = os.path.abspath(args.model) if args.model else None

    import torch
    if not torch.cuda.is_available():
        print("no graphics card is visible to this program; nothing is run")
        return 1
    torch.set_num_threads(2)
    import ase
    import ipi
    from ipi.utils.scripting import InteractiveSimulation

    os.makedirs(out_dir)
    os.chdir(out_dir)                                   # i-PI writes md.out, the trajectories and RESTART here
    with open("input.xml", "x") as f:
        f.write(xml)
    settings = {
        "name": run_name(args.kind, args.step_fs, args.thermostat, args.fix), "kind": args.kind, "step_fs": args.step_fs,
        "thermostat": args.thermostat, "energy_fix": bool(args.fix) if args.kind == "flashmd" else None,
        "random_rotation": bool(args.rotation) if args.kind == "flashmd" else None, "velocities": args.velocities,
        "seed": args.seed, "temperature_K": args.temperature, "thermostat_time_fs": args.tau_fs if args.thermostat else None,
        "length_ps": args.length_ps, "plan": p, "stop_above_K": args.stop_above_K, "start_file": start_path,
        "potential_file": potential, "potential_sha256": sha256_of(potential), "extensions": extensions or None,
        "model_file": model_path, "model_sha256": sha256_of(model_path) if model_path else None,
        "code_version": args.code_version, "host": os.uname().nodename, "card": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "versions": {"ipi": getattr(ipi, "__version__", "?"), "torch": torch.__version__, "ase": ase.__version__},
    }
    print(json.dumps(settings, indent=1), flush=True)

    sim = InteractiveSimulation(xml)
    if args.kind == "flashmd":
        import flashmd.ipi
        from metatomic.torch import load_atomistic_model
        from importlib.metadata import version as package_version
        settings["versions"]["flashmd"] = package_version("flashmd")
        model = load_atomistic_model(model_path)
        make = flashmd.ipi.get_nvt_stepper if args.thermostat else flashmd.ipi.get_nve_stepper
        sim.set_motion_step(make(sim, model, "cuda", rescale_energy=bool(args.fix), random_rotation=bool(args.rotation)))

    checks = {}
    if args.velocities == "file":                       # the momenta stored in the start file, as in the authors' own no-thermostat test
        atoms = sim.get_structures()
        if list(atoms.numbers) != list(start_atoms.numbers) or apart(atoms.positions, start_atoms.positions, start_atoms.cell.array) > 1e-6:
            print("i-PI's atoms are not those of the start file; nothing is run")
            return 1
        atoms.set_momenta(start_atoms.get_momenta())
        sim.set_structures(atoms)

    def look():
        return float(sim.properties("kinetic_md")), float(sim.properties("potential"))

    kin0, pot0 = look()
    if args.velocities == "file":
        checks["1 start state"] = {"kinetic_eV": kin0, "expected_eV": START_KINETIC_EV, "passed": abs(kin0 - START_KINETIC_EV) < 1e-3}
    checks["2 potential"] = {"potential_eV": pot0, "authors_value_eV": PAPER_START_POTENTIAL_EV,
                             "difference_eV": pot0 - PAPER_START_POTENTIAL_EV, "same_potential": abs(pot0 - PAPER_START_POTENTIAL_EV) < 0.05}
    print(json.dumps(checks, indent=1), flush=True)

    t0 = time.time()
    done, reason, looks = advance(lambda k: sim.run(k), look, p["n_steps"], p["chunk"], args.stop_above_K, N_ATOMS)
    seconds = time.time() - t0
    last = looks[-1]
    total = lambda entry: entry[1] + entry[2]                  # noqa: E731
    if args.kind == "reference" and not args.thermostat:
        checks["3 energy kept by the ordinary simulation"] = {"total_energy_change_K_per_atom": K_per_atom(total(last) - total(looks[0]), N_ATOMS)}
    summary = dict(settings)
    summary.update({
        "steps_done": done, "steps_planned": p["n_steps"], "simulated_ps": done * args.step_fs / 1000.0, "ended": reason,
        "seconds": seconds, "seconds_per_step": seconds / done if done else None, "checks": checks,
        "start": {"temperature_K": temperature_K(looks[0][1], N_ATOMS), "kinetic_eV": looks[0][1], "potential_eV": looks[0][2]},
        "last_look": {"steps": last[0], "temperature_K": temperature_K(last[1], N_ATOMS), "kinetic_eV": last[1], "potential_eV": last[2],
                      "total_energy_change_K_per_atom": K_per_atom(total(last) - total(looks[0]), N_ATOMS)},
    })
    np.save("looks.npy", np.array(looks, dtype=float))  # steps done, kinetic eV, potential eV at every look
    with open("summary.json", "x") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("name", "steps_done", "steps_planned", "ended", "seconds_per_step", "checks", "start", "last_look")}, indent=1), flush=True)
    return 0 if reason == "reached the planned length" else 2


# ---------------------------------------------------------------- built-in tests (no graphics card, no i-PI, no model)

def selftest():
    n = [0]

    def ok(cond, what):
        n[0] += 1
        if not cond:
            print(f"FAILED: {what}")
            sys.exit(1)

    def refuses(fn, what):
        try:
            fn()
        except (ValueError, argparse.ArgumentTypeError):
            ok(True, what)
        else:
            ok(False, what + " (was not refused)")

    # plan
    ok(plan("flashmd", 16, 100.0) == {"n_steps": 6250, "chunk": 4, "traj": 1, "props": 1}, "plan 16 fs")
    ok(plan("flashmd", 1, 100.0) == {"n_steps": 100000, "chunk": 64, "traj": 16, "props": 1}, "plan 1 fs")
    ok(plan("flashmd", 64, 100.0) == {"n_steps": 1562, "chunk": 1, "traj": 1, "props": 1}, "plan 64 fs: the authors' 100000 // 64")
    ok(plan("flashmd", 32, 100.0)["n_steps"] == 3125 and plan("flashmd", 8, 100.0)["traj"] == 2, "plan 32 and 8 fs")
    ok(plan("reference", 0.25, 100.0) == {"n_steps": 400000, "chunk": 256, "traj": 64, "props": 4}, "plan ordinary simulation")
    ok(plan("flashmd", 4, 0.004)["n_steps"] == 1, "one step")
    refuses(lambda: plan("flashmd", 2, 100.0), "a step with no published model")
    refuses(lambda: plan("flashmd", 16, 0.001), "a length below one step")
    refuses(lambda: plan("other", 16, 1.0), "an unknown kind")
    refuses(lambda: plan("reference", 0.0, 1.0), "a zero step")
    refuses(lambda: plan("flashmd", 16, float("nan")), "a length that is not a number")

    # names
    ok(run_name("flashmd", 16, False, False) == "m16_Toff_Foff" and run_name("flashmd", 1.0, True, True) == "m1_Ton_Fon", "names of model runs")
    ok(run_name("reference", 0.25, True, False) == "ref_Ton" and run_name("reference", 0.25, False, False) == "ref_Toff", "names of ordinary runs")

    # the i-PI input
    kw = dict(start="/a/water.xyz", potential="/a/pet-mad-1.0.0.pt", extensions="/a/extensions", step_fs=16, thermostat=True,
              temperature=450.0, tau_fs=100.0, seed=32123, traj=1, props=1)
    root = ET.fromstring(make_xml(**kw))
    dyn = root.find("system/motion/dynamics")
    ok(dyn.get("mode") == "nvt" and float(dyn.find("timestep").text) == 16 and dyn.find("timestep").get("units") == "femtosecond", "thermostat on: nvt, 16 fs")
    th = dyn.find("thermostat")
    ok(th is not None and th.get("mode") == "langevin" and float(th.find("tau").text) == 100 and th.find("tau").get("units") == "femtosecond", "Langevin, 100 fs")
    ok(root.find("ffdirect/pes").text.strip() == "metatomic", "potential interface")
    ok(root.find("ffdirect/parameters").text.strip() == "{template:/a/water.xyz,model:/a/pet-mad-1.0.0.pt,device:cuda,extensions:/a/extensions}", "potential settings")
    ok(root.find("output/properties").text.strip() == PROPERTIES and root.find("output/properties").get("stride") == "1", "the authors' recorded quantities, every step")
    ok([t.get("stride") for t in root.findall("output/trajectory")] == ["1", "1"] and [t.text.strip() for t in root.findall("output/trajectory")] == ["positions", "velocities"], "trajectories")
    ok(root.find("prng/seed").text.strip() == "32123", "seed")
    ok(root.find("system/initialize/file").text.strip() == "/a/water.xyz" and float(root.find("system/initialize/velocities").text) == 450, "start file and thermal velocities")
    ok(float(root.find("system/ensemble/temperature").text) == 450, "target temperature")
    kw2 = dict(kw, thermostat=False, step_fs=0.25, traj=64, props=4, extensions="")
    root = ET.fromstring(make_xml(**kw2))
    dyn = root.find("system/motion/dynamics")
    ok(dyn.get("mode") == "nve" and dyn.find("thermostat") is None and float(dyn.find("timestep").text) == 0.25, "thermostat off: nve, no thermostat")
    ok("extensions" not in root.find("ffdirect/parameters").text and root.find("output/properties").get("stride") == "4", "no extensions folder; md.out every 1 fs")
    ok([t.get("stride") for t in root.findall("output/trajectory")] == ["64", "64"], "trajectories every 16 fs")
    refuses(lambda: make_xml(**dict(kw, potential="/a/b,c.pt")), "a path with a comma")
    refuses(lambda: make_xml(**dict(kw, start="water.xyz")), "a path that is not absolute")
    refuses(lambda: make_xml(**dict(kw, extensions="/a b/ext")), "a path with a space")

    # temperature and energy units
    ok(abs(temperature_K(START_KINETIC_EV, N_ATOMS) - 479.6) < 0.1, "11.9038 eV in 192 atoms is 479.6 K")
    ok(abs(K_per_atom(1.5 * KB_EV * 192 * 7.0, 192) - 7.0) < 1e-12, "kelvin per atom")

    # the stepping loop, with a made-up simulation
    class Fake:
        def __init__(self, kin_of=lambda s: 11.0, fail_at=None):
            self.steps, self.kin_of, self.fail_at, self.calls = 0, kin_of, fail_at, []

        def run(self, k):
            if self.fail_at is not None and self.steps + k > self.fail_at:
                raise SystemExit("softexit")
            self.steps += k
            self.calls.append(k)

        def look(self):
            return self.kin_of(self.steps), -950.0

    quiet = lambda *a, **k: None                                # noqa: E731
    f = Fake()
    done, why, looks = advance(f.run, f.look, 10, 4, 4500.0, 192, quiet)
    ok(done == 10 and why == "reached the planned length" and f.calls == [4, 4, 2] and [e[0] for e in looks] == [0, 4, 8, 10], "chunks of 4, 4, 2")
    f = Fake(kin_of=lambda s: 11.0 * (1 + s))                   # heats: 443 K x (1 + steps)
    done, why, looks = advance(f.run, f.look, 100, 5, 4500.0, 192, quiet)
    ok(done == 10 and "above the stop limit" in why and len(looks) == 3, "stops when hotter than the limit")
    f = Fake(kin_of=lambda s: 11.0 / (1 + s))                   # cools: not stopped
    done, why, looks = advance(f.run, f.look, 20, 5, 4500.0, 192, quiet)
    ok(done == 20 and why == "reached the planned length", "a run that cools goes to the end")
    f = Fake(kin_of=lambda s: float("nan") if s >= 6 else 11.0)
    done, why, looks = advance(f.run, f.look, 20, 3, 4500.0, 192, quiet)
    ok(done == 6 and "not a number" in why, "stops on a value that is not a number")
    f = Fake(fail_at=7)
    done, why, looks = advance(f.run, f.look, 20, 3, 4500.0, 192, quiet)
    ok(done == 6 and why.startswith("error while stepping after 6 steps: SystemExit"), "an error while stepping ends the run and is reported")
    f = Fake(kin_of=lambda s: float("inf"))
    done, why, looks = advance(f.run, f.look, 20, 3, 4500.0, 192, quiet)
    ok(done == 0 and "start state" in why and f.calls == [], "a start state that is not a number: no step is taken")

    # settings
    def ns(**k):
        base = dict(kind="flashmd", model="/m.pt", step_fs=16, thermostat=False, fix=False, rotation=True, velocities=None, temperature=450.0,
                    tau_fs=100.0, length_ps=100.0, check_every_fs=64.0, traj_every_fs=16.0, stop_above_K=None)
        base.update(k)
        return argparse.Namespace(**base)

    a = ns()
    ok(check_settings(a)["n_steps"] == 6250 and a.velocities == "file" and a.stop_above_K == 4500.0, "thermostat off: stored momenta; stop limit 10 times the target")
    a = ns(thermostat=True)
    check_settings(a)
    ok(a.velocities == "thermal", "thermostat on: thermal velocities, as in the paper")
    a = ns(kind="reference", model=None, step_fs=None)
    ok(check_settings(a)["n_steps"] == 400000 and a.step_fs == 0.25, "ordinary simulation: 0.25 fs")
    refuses(lambda: check_settings(ns(kind="reference", model=None, step_fs=None, fix=True)), "energy fix with an ordinary simulation")
    refuses(lambda: check_settings(ns(kind="reference", step_fs=None)), "a model file with an ordinary simulation")
    refuses(lambda: check_settings(ns(model=None)), "a model run without a model file")
    refuses(lambda: check_settings(ns(step_fs=None)), "a model run without a step")
    refuses(lambda: check_settings(ns(velocities="other")), "an unknown choice of velocities")
    refuses(lambda: on_off("yes"), "on/off spelled otherwise")
    ok(on_off("on") is True and on_off("off") is False, "on and off")

    # the start file (needs ASE, which both environments have)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(here, START_FILE)
    atoms = read_start(path)
    ok(len(atoms) == 192 and int((atoms.numbers == 8).sum()) == 64 and int((atoms.numbers == 1).sum()) == 128, "192 atoms: 64 O, 128 H")
    ok(abs(atoms.get_kinetic_energy() - START_KINETIC_EV) < 1e-4, "stored momenta: 11.9038 eV")
    ok(np.allclose(atoms.cell.array, np.eye(3) * 12.4244) and bool(atoms.pbc.all()), "the box")
    moved = atoms.positions.copy()
    moved[3] += atoms.cell.array[1]                              # one atom shifted by a whole box: the same place
    ok(apart(moved, atoms.positions, atoms.cell.array) < 1e-9, "a whole box is not a difference")
    moved[5, 0] += 0.01
    ok(abs(apart(moved, atoms.positions, atoms.cell.array) - 0.01) < 1e-9, "0.01 A is a difference")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        other = os.path.join(d, "water.xyz")
        with open(path) as src, open(other, "w") as dst:
            dst.write(src.read().replace("12.4244", "12.4245", 1))
        refuses(lambda: read_start(other), "a start file that is not the authors'")
        ok(len(sha256_of(other)) == 64 and sha256_of(path) == START_SHA256, "file fingerprints")
    print(f"ALL PASS ({n[0]} checks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--export_potential", metavar="VERSION", help="write PET-MAD of this version as a file for i-PI into --out_dir")
    ap.add_argument("--kind", choices=("flashmd", "reference"))
    ap.add_argument("--model")
    ap.add_argument("--step_fs", type=float)
    ap.add_argument("--thermostat", type=on_off)
    ap.add_argument("--fix", type=on_off, default=False)
    ap.add_argument("--rotation", type=on_off, default=True)
    ap.add_argument("--velocities", choices=("file", "thermal"), help="default: thermal with the thermostat on (as in the paper), the start file's own momenta with it off")
    ap.add_argument("--seed", type=int, default=32123, help="the authors' seed")
    ap.add_argument("--temperature", type=float, default=450.0)
    ap.add_argument("--tau_fs", type=float, default=100.0)
    ap.add_argument("--length_ps", type=float, default=100.0)
    ap.add_argument("--check_every_fs", type=float, default=64.0)
    ap.add_argument("--traj_every_fs", type=float, default=16.0)
    ap.add_argument("--stop_above_K", type=float)
    ap.add_argument("--start", default=START_FILE)
    ap.add_argument("--potential")
    ap.add_argument("--extensions", default="")
    ap.add_argument("--out_dir")
    ap.add_argument("--code_version", default="unknown")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return 0
    if args.export_potential:
        if not args.out_dir:
            print("--export_potential needs --out_dir")
            return 1
        return export_potential(args.export_potential, args.out_dir)
    if not (args.kind and args.thermostat is not None and args.potential and args.out_dir):
        print("a run needs --kind, --thermostat, --potential and --out_dir (see the top of this file)")
        return 1
    try:
        p = check_settings(args)
    except ValueError as err:
        print(f"refused: {err}")
        return 1
    return run(args, p)


if __name__ == "__main__":
    sys.exit(main())
