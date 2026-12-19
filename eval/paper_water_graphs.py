#!/usr/bin/env python3
"""Graphs and the temperature table of the paper-water runs (experiments/paper_water/card.md).

What it reads
    Every run of scripts/run_paper_water.sh has a folder named after its settings (m16_Toff_Foff, ref_Ton, ...; the
    naming rule is run_name in eval/paper_water.py). In that folder i-PI wrote the record file md.out, one line per
    recorded step, with the nine columns of the authors' own input file:
        1 step   2 time (ps)   3 conserved quantity   4 temperature (K)   5 kinetic energy   6 potential energy
        7 pressure   8 kinetic energy of the oxygen atoms   9 kinetic energy of the hydrogen atoms
    Energies are in Hartree for the whole box of 192 atoms. This script only reads; it writes nothing into the folder
    of the runs. A run that is still going (no summary.json yet) is read as far as its record file reaches.

The unit "K per atom"
    Energies are shown per atom and in kelvin: an energy E of the whole box becomes E / (1.5 * 192 * Boltzmann's
    constant). With this choice the kinetic energy per atom IS the temperature, and a change of the potential or total
    energy of "1 K per atom" is the energy that would change the temperature by 1 K if all of it became motion.

What it shows
    kinetic       the kinetic energy as temperature (column 5), in K
    potential     the potential energy (column 6), as its change since the first line of the run, in K per atom
    total         kinetic plus potential, as its change since the first line, in K per atom
    conserved     column 3, as its change since the first line, in K per atom. i-PI adds to kinetic plus potential
                  the heat that the thermostat has taken out so far. So with the thermostat on and the energy fix off,
                  a change of this column is energy that the model's own steps put in (or took out).

The temperature table, done as in the authors' script (plotting/table.py of their archive, read 19 Dec 2026)
    Only for runs with the thermostat on. Mean over the whole run, nothing left out at the start, of
        all atoms   column 4 as i-PI wrote it
        oxygen      column 8 * 315774.66 / 1.5 / (64 - 16/18)
        hydrogen    column 9 * 315774.66 / 1.5 / (128 - 2/18)
    minus the target of 450 K. (The odd divisors are theirs: they take off each kind of atom's share of the three
    directions of whole-box motion that i-PI removes. With the removal of whole-box motion off they do not apply, and
    the plain numbers of atoms are used; column 4 is then the plain temperature too.)
    The uncertainty is ours and simpler than theirs: the run is cut into blocks of 5 ps, and the uncertainty of the
    mean is the spread of the block means divided by the square root of the number of blocks. The authors' numbers
    are read from a copy of their file, experiments/paper_water/authors_table.txt.

Commands
    python eval/paper_water_graphs.py --selftest
    python eval/paper_water_graphs.py table <folder of the set> [--paper experiments/paper_water/authors_table.txt]
    python eval/paper_water_graphs.py draw  <folder of the set> <folder for the pictures> [--until_ps 100]

Needs numpy; the pictures need matplotlib.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

K_PER_HARTREE = 315774.66                    # kelvin per Hartree, the value in the authors' plotting/table.py
N_ATOMS, N_O, N_H = 192, 64, 128             # the paper's water box: 64 molecules
TARGET_K = 450.0                             # the thermostat's temperature in every run
PER_ATOM = K_PER_HARTREE / (1.5 * N_ATOMS)   # Hartree of the whole box -> K per atom
STEP_LENGTHS = (1, 4, 8, 16, 32, 64)         # the six published models, in fs
BLOCK_PS = 5.0                               # block length for the uncertainty of a mean
N_COLUMNS = 9

# colours for the six step lengths: an ordered ramp from dark (1 fs) to light (64 fs), each with a contrast of more
# than 3 to 1 on white (matplotlib's "plasma" between 0 and 0.62); the ordinary simulation is grey
STEP_COLOURS = {1: "#0d0887", 4: "#4b03a1", 8: "#7d03a8", 16: "#a82296", 32: "#ca457a", 64: "#e56a5d"}
ORDINARY_COLOUR = "#6B6B6B"

NAME = re.compile(r"^(?:ref|m(?P<S>[0-9]+))_T(?P<T>on|off)(?:_F(?P<F>on|off))?(?P<R>_Roff)?(?P<D>_Doff)?$")


# ---------------------------------------------------------------- reading

def settings_from_name(name):
    """The settings a folder name stands for, or None if it is not the name of a run."""
    m = NAME.match(name)
    if m is None:
        return None
    reference = name.startswith("ref_")
    if reference and (m["F"] is not None or m["R"] is not None):
        return None
    if not reference and (m["F"] is None or int(m["S"]) not in STEP_LENGTHS):
        return None
    return {
        "kind": "reference" if reference else "flashmd",
        "step_fs": 0.25 if reference else float(m["S"]),
        "thermostat": m["T"] == "on",
        "energy_fix": None if reference else m["F"] == "on",
        "random_rotation": None if reference else m["R"] is None,
        "drift_removal": m["D"] is None,
    }


def read_records(path):
    """The recorded lines of a record file as an array with nine columns, and whether the file ends in a line that is
    not complete (the run is still writing; that line is left out). Any other line that does not hold nine numbers
    is an error."""
    with open(path) as f:
        lines = f.read().split("\n")
    unfinished = lines[-1].strip() != ""          # text after the last line break
    rows, bad = [], []
    for number, line in enumerate(lines[:-1], start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        try:
            if len(parts) != N_COLUMNS:
                raise ValueError
            rows.append([float(p) for p in parts])
        except ValueError:
            bad.append(number)
    if bad:
        raise ValueError(f"{path}: {len(bad)} line(s) do not hold {N_COLUMNS} numbers (first: line {bad[0]})")
    return np.array(rows, dtype=float).reshape(-1, N_COLUMNS), unfinished


def read_run(folder):
    """One run: its settings (from the folder name, compared with summary.json when that exists) and its curves."""
    name = os.path.basename(os.path.normpath(folder))
    settings = settings_from_name(name)
    if settings is None:
        raise ValueError(f"{name} is not the name of a run")
    a, unfinished_line = read_records(os.path.join(folder, "md.out"))
    if len(a) < 2:
        raise ValueError(f"{name}: fewer than two recorded steps")
    finite = np.isfinite(a).all(axis=1)
    n_not_finite = int((~finite).sum())
    if n_not_finite and finite[np.argmin(finite):].any():
        raise ValueError(f"{name}: lines that are not numbers are followed by lines that are")
    a = a[finite]                                 # a run that ended on values that are not numbers: those lines go
    if len(a) < 2:
        raise ValueError(f"{name}: fewer than two recorded steps that are numbers")
    step, time_ps = a[:, 0], a[:, 1]
    if step[0] != 0 or time_ps[0] != 0:
        raise ValueError(f"{name}: the record file does not begin at step 0 and time 0")
    d_step, d_time_fs = np.diff(step), np.diff(time_ps) * 1000.0
    if not (np.all(d_step == d_step[0]) and d_step[0] > 0):
        raise ValueError(f"{name}: the recorded steps are not evenly spaced")
    per_step_fs = float(np.median(d_time_fs) / d_step[0])
    if np.abs(d_time_fs / d_step[0] - settings["step_fs"]).max() > 1e-3 * settings["step_fs"]:
        raise ValueError(f"{name}: the record file advances {per_step_fs:g} fs per step, the name says {settings['step_fs']:g} fs")

    summary, state = None, "still running, or ended without a record"
    if os.path.exists(os.path.join(folder, "summary.json")):
        with open(os.path.join(folder, "summary.json")) as f:
            summary = json.load(f)
        state = {"planned": "reached the planned length", "stopped": "ended by the stop rule"}.get(summary.get("how_it_ended"), str(summary.get("how_it_ended")))
        if summary.get("name") != name:
            raise ValueError(f"{name}: its summary is that of {summary.get('name')}")
        for key, value in settings.items():
            if value is not None and key in summary and summary[key] != value:
                raise ValueError(f"{name}: the summary says {key} = {summary[key]}, the name says {value}")
    elif os.path.exists(os.path.join(folder, "ended_by_error.json")):
        state = "ended by an error or an interruption"

    kinetic, potential, conserved = a[:, 4], a[:, 5], a[:, 2]
    total = kinetic + potential
    drift = settings["drift_removal"]
    return {
        "name": name, **settings, "state": state, "summary": summary,
        "n_records": int(len(a)), "n_records_not_numbers": n_not_finite, "last_line_unfinished": bool(unfinished_line),
        "recorded_every_fs": float(np.median(d_time_fs)),
        "time_ps": time_ps,
        "kinetic": kinetic * PER_ATOM,                              # the temperature, K
        "potential": (potential - potential[0]) * PER_ATOM,         # K per atom, change since the first line
        "total": (total - total[0]) * PER_ATOM,
        "conserved": (conserved - conserved[0]) * PER_ATOM,
        "oxygen": a[:, 7] * K_PER_HARTREE / (1.5 * N_O),            # plain temperatures of the two kinds of atom, K
        "hydrogen": a[:, 8] * K_PER_HARTREE / (1.5 * N_H),
        # for the table, as in the authors' script (see the top of this file)
        "table_all": a[:, 3],
        "table_oxygen": a[:, 7] * K_PER_HARTREE / 1.5 / ((N_O - 16.0 / 18.0) if drift else N_O),
        "table_hydrogen": a[:, 8] * K_PER_HARTREE / 1.5 / ((N_H - 2.0 / 18.0) if drift else N_H),
    }


def collect(set_folder):
    """Every run found in the folder of a set (or of a trial): {name: run}, and a list of what could not be read."""
    runs, problems = {}, []
    for name in sorted(os.listdir(set_folder)):
        folder = os.path.join(set_folder, name)
        if not os.path.isdir(folder) or settings_from_name(name) is None:
            continue
        if not os.path.exists(os.path.join(folder, "md.out")):
            problems.append(f"{name}: no record file yet")
            continue
        try:
            runs[name] = read_run(folder)
        except (ValueError, OSError) as e:
            problems.append(str(e))
    return runs, problems


# ---------------------------------------------------------------- numbers

def block_means(time_ps, y, width_ps, complete_only=False, with_counts=False):
    """Means of y over consecutive windows of width_ps that begin at time 0: (mean time of the records in each
    window, their mean). With complete_only, a window that reaches past the last recorded time is left out. With
    with_counts, the number of records in each window is returned as a third array."""
    time_ps, y = np.asarray(time_ps, float), np.asarray(y, float)
    k = np.floor(time_ps / width_ps + 1e-9).astype(int)
    n = int(k.max()) + 1
    if complete_only:
        n = int(np.floor(time_ps[-1] / width_ps + 1e-9))        # windows that end at or before the last record
    keep = k < n
    counts = np.bincount(k[keep], minlength=n)
    sums = np.bincount(k[keep], weights=y[keep], minlength=n)
    times = np.bincount(k[keep], weights=time_ps[keep], minlength=n)
    filled = counts > 0
    if with_counts:
        return times[filled] / counts[filled], sums[filled] / counts[filled], counts[filled]
    return times[filled] / counts[filled], sums[filled] / counts[filled]


def mean_and_error(time_ps, y, block_ps=BLOCK_PS):
    """The mean of all recorded values, its uncertainty from the spread of the means of complete blocks of block_ps
    (not a number with fewer than four blocks), and the number of blocks."""
    y = np.asarray(y, float)
    _, means = block_means(time_ps, y, block_ps, complete_only=True)
    error = float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) >= 4 else float("nan")
    return float(np.mean(y)), error, int(len(means))


def temperature_table(runs, block_ps=BLOCK_PS):
    """One row for every run with the thermostat on: mean temperature minus the target, for all atoms, oxygen and
    hydrogen, as in the authors' table."""
    rows = []
    for name in sorted(runs, key=lambda n: (runs[n]["kind"] != "reference", runs[n]["step_fs"], n)):
        r = runs[name]
        if not r["thermostat"]:
            continue
        row = {"name": name, "kind": r["kind"], "step_fs": r["step_fs"], "energy_fix": r["energy_fix"],
               "random_rotation": r["random_rotation"], "drift_removal": r["drift_removal"], "state": r["state"],
               "simulated_ps": float(r["time_ps"][-1])}
        for which in ("all", "oxygen", "hydrogen"):
            mean, error, n_blocks = mean_and_error(r["time_ps"], r["table_" + which], block_ps)
            row[which] = mean - TARGET_K
            row[which + "_error"] = error
            row["n_blocks"] = n_blocks
        rows.append(row)
    return rows


def paper_table(path):
    """The authors' table as their script printed it: {(thermostat, model, step length in fs, energy fix, atoms):
    (mean temperature minus 450 K, their uncertainty)}; atoms is "all", "O" or "H"."""
    out, key = {}, None
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 5 and p[0] in ("langevin", "svr") and p[1] in ("water", "universal") and p[3] in ("True", "False"):
                key = (p[0], p[1], int(p[2]), p[3] == "True", p[4])
            elif key is not None and len(p) == 2:
                out[key] = (float(p[0]), float(p[1]))
                key = None
            elif "Something went wrong" in line:
                raise ValueError(f"{path}: the authors' script reported a failure")
    return out


def print_table(rows, paper=None, out=sys.stdout):
    """The table as text, with the paper's numbers beside ours where the paper has them (its universal models with
    the Langevin thermostat, the settings of our runs as in the paper)."""
    print("mean temperature minus 450 K (K), thermostat on; ours: mean of the whole run, +/- from blocks of "
          f"{BLOCK_PS:g} ps", file=out)
    print(f"{'run':26s} {'ps':>6s}  {'all atoms':>16s}  {'oxygen':>16s}  {'hydrogen':>16s}   paper (all, O, H)", file=out)
    for row in rows:
        cells = "  ".join(f"{row[w]:+8.1f} +/- {row[w + '_error']:4.1f}" for w in ("all", "oxygen", "hydrogen"))
        theirs = ""
        if paper and row["kind"] == "flashmd" and row["random_rotation"] and row["drift_removal"]:
            keys = [("langevin", "universal", int(row["step_fs"]), row["energy_fix"], w) for w in ("all", "O", "H")]
            if all(k in paper for k in keys):
                theirs = "   " + ", ".join(f"{paper[k][0]:+.1f}" for k in keys)
        print(f"{row['name']:26s} {row['simulated_ps']:6.1f}  {cells}{theirs}   ({row['state']})", file=out)


# ---------------------------------------------------------------- pictures

def plain_style():
    """Settings for pictures made by this script on its own (sizes for a page-wide picture)."""
    import matplotlib
    matplotlib.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "axes.titleweight": "normal", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def spread(wanted, gap):
    """Heights for labels: in the order of the wanted heights, neighbours at least gap apart, the group as a whole
    centred where the wanted heights are."""
    wanted = np.asarray(wanted, float)
    order = np.argsort(wanted, kind="stable")
    out = wanted.copy()
    for lower, upper in zip(order[:-1], order[1:]):
        if out[upper] - out[lower] < gap:
            out[upper] = out[lower] + gap
    return out - (out - wanted).mean()


def pick(runs, thermostat, energy_fix, random_rotation=True, drift_removal=True):
    """The model runs with these settings, by step length, and the ordinary simulation that goes with them (same
    thermostat setting; the ordinary simulation exists with the removal of whole-box motion on only)."""
    models = {int(r["step_fs"]): r for r in runs.values()
              if r["kind"] == "flashmd" and r["thermostat"] == thermostat and r["energy_fix"] == energy_fix
              and r["random_rotation"] == random_rotation and r["drift_removal"] == drift_removal}
    ordinary = [r for r in runs.values() if r["kind"] == "reference" and r["thermostat"] == thermostat]
    ordinary.sort(key=lambda r: r["drift_removal"] != drift_removal)
    return dict(sorted(models.items())), (ordinary[0] if ordinary else None)


def curve(run, quantity, until_ps, width_ps):
    """A run's curve for drawing: block means over width_ps (never narrower than the run's own recording interval).
    A last window that holds fewer than half the records of a usual one is left out: a mean of one or two records
    at the end of a line would look like a jump."""
    keep = run["time_ps"] <= until_ps + 1e-9
    width = max(width_ps, run["recorded_every_fs"] / 1000.0)
    x, y, counts = block_means(run["time_ps"][keep], run[quantity][keep], width, with_counts=True)
    if len(x) > 1 and counts[-1] < 0.5 * np.median(counts):
        x, y = x[:-1], y[:-1]
    return x, y


def describe(thermostat, energy_fix, random_rotation=True, drift_removal=True):
    text = f"thermostat {'on' if thermostat else 'off'}, energy fix {'on' if energy_fix else 'off'}"
    if not (random_rotation and drift_removal):
        text += f", rotation {'on' if random_rotation else 'off'}, drift removal {'on' if drift_removal else 'off'}"
    return text


def draw_lines(ax, models, ordinary, quantity, until_ps, width_ps):
    """One panel: a line for every step length and one for the ordinary simulation; a cross where a run ended before
    until_ps although it is not still running."""
    if ordinary is not None:
        x, y = curve(ordinary, quantity, until_ps, width_ps)
        ax.plot(x, y, color=ORDINARY_COLOUR, lw=2.0, zorder=1)
    for step, run in models.items():
        x, y = curve(run, quantity, until_ps, width_ps)
        ax.plot(x, y, color=STEP_COLOURS[step], lw=1.1, zorder=2)
        if run["time_ps"][-1] < until_ps - 1e-6 and not run["state"].startswith("still running"):
            ax.plot([x[-1]], [y[-1]], marker="x", ms=5, mew=1.2, color=STEP_COLOURS[step], zorder=3)


def draw_energies(runs, path, thermostat, energy_fix, random_rotation=True, drift_removal=True, until_ps=None,
                  width_ps=None, figsize=(7.2, 6.6)):
    """Kinetic, potential and total energy against time for one setting: three panels on one time axis."""
    import matplotlib.pyplot as plt
    models, ordinary = pick(runs, thermostat, energy_fix, random_rotation, drift_removal)
    shown = list(models.values()) + ([ordinary] if ordinary is not None else [])
    if not shown:
        raise ValueError("no run with these settings")
    until_ps = float(until_ps) if until_ps else max(float(r["time_ps"][-1]) for r in shown)
    width_ps = float(width_ps) if width_ps else max(until_ps / 300.0, 0.004)
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    panels = (("kinetic", "Kinetic energy, shown as temperature", "temperature (K)"),
              ("potential", "Potential energy, change since the start", "K per atom"),
              ("total", "Total energy (kinetic plus potential), change since the start", "K per atom"))
    for ax, (quantity, title, ylabel) in zip(axes, panels):
        draw_lines(ax, models, ordinary, quantity, until_ps, width_ps)
        ax.margins(x=0.0, y=0.06)
        ax.set_xlim(0.0, until_ps)
        draw_end_labels(ax, models, ordinary, quantity, until_ps, width_ps)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    if thermostat:
        axes[0].axhline(TARGET_K, color="black", lw=0.6, ls=(0, (4, 3)), zorder=0)
        axes[0].set_title("Kinetic energy, shown as temperature (dashed line: the thermostat's target, 450 K)")
    axes[-1].set_xlabel("time (ps)")
    fig.suptitle("Water box, " + describe(thermostat, energy_fix, random_rotation, drift_removal), x=0.01, ha="left")
    fig.subplots_adjust(hspace=0.32, right=0.9, top=0.92)
    fig.savefig(path)
    return fig


def draw_end_labels(ax, models, ordinary, quantity, until_ps, width_ps):
    """The step length at the end of every line of a panel that draw_lines has drawn (after the limits are set).
    Labels of lines that reach the right edge are moved apart where they would lie on each other; the label of a
    line that ends earlier stays at its end."""
    ends = []
    if ordinary is not None:
        x, y = curve(ordinary, quantity, until_ps, width_ps)
        ends.append([x[-1], y[-1], "ordinary", ORDINARY_COLOUR])
    for step, run in models.items():
        x, y = curve(run, quantity, until_ps, width_ps)
        ends.append([x[-1], y[-1], f"{step} fs", STEP_COLOURS[step]])
    low, high = ax.get_ylim()
    at_edge = [e for e in ends if e[0] >= 0.9 * until_ps]
    for e, height in zip(at_edge, spread([e[1] for e in at_edge], 0.075 * (high - low)) if at_edge else []):
        e[1] = float(height)
    from matplotlib import patheffects
    for x, height, text, colour in ends:
        ax.annotate(text, (x, height), xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                    color=colour, fontsize="small", annotation_clip=False,
                    path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")])


def draw_switches(runs, path, thermostat=False, energy_fix=False, quantity="total", until_ps=None, width_ps=None,
                  figsize=(7.2, 5.4)):
    """One quantity against time in four panels: random rotation on or off (columns), removal of whole-box motion on
    or off (rows)."""
    import matplotlib.pyplot as plt
    picked = {(rotation, drift): pick(runs, thermostat, energy_fix, rotation, drift)
              for rotation in (True, False) for drift in (True, False)}
    shown = [r for models, ordinary in picked.values() for r in list(models.values()) + ([ordinary] if ordinary else [])]
    if not any(models for models, _ in picked.values()):
        raise ValueError("no model run with these settings")
    until_ps = float(until_ps) if until_ps else max(float(r["time_ps"][-1]) for r in shown)
    width_ps = float(width_ps) if width_ps else max(until_ps / 300.0, 0.004)
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True, sharey=True)
    for row, drift in enumerate((True, False)):
        for column, rotation in enumerate((True, False)):
            ax = axes[row, column]
            models, ordinary = picked[(rotation, drift)]
            draw_lines(ax, models, ordinary, quantity, until_ps, width_ps)
            ax.set_title(f"rotation {'on' if rotation else 'off'}, drift removal {'on' if drift else 'off'}")
    for ax in axes.ravel():
        ax.margins(x=0.0, y=0.06)
        ax.set_xlim(0.0, until_ps)
    for row, drift in enumerate((True, False)):
        for column, rotation in enumerate((True, False)):
            models, ordinary = picked[(rotation, drift)]
            if models or ordinary:
                draw_end_labels(axes[row, column], models, ordinary, quantity, until_ps, width_ps)
    names = {"total": "change of the total energy (K per atom)", "potential": "change of the potential energy (K per atom)",
             "kinetic": "temperature (K)", "conserved": "change of the conserved quantity (K per atom)"}
    fig.supylabel(names[quantity], fontsize=plt.rcParams["axes.labelsize"])
    for ax in axes[-1, :]:
        ax.set_xlabel("time (ps)")
    fig.suptitle("Water box, " + describe(thermostat, energy_fix) + ": random rotation and drift removal on and off", x=0.01, ha="left")
    fig.subplots_adjust(hspace=0.3, wspace=0.28, left=0.1, right=0.92, top=0.88)
    fig.savefig(path)
    return fig


def draw_table(rows, paper, path, figsize=(7.2, 3.0)):
    """The temperature table as a picture: mean temperature minus 450 K against the step length, with the thermostat
    only (left) and with thermostat and energy fix (right); our runs with the settings of the paper as filled circles
    with their uncertainty, the paper's own numbers as open diamonds."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    position = {step: i for i, step in enumerate(STEP_LENGTHS)}
    ours = [r for r in rows if r["kind"] == "flashmd" and r["random_rotation"] and r["drift_removal"]]
    ordinary = [r for r in rows if r["kind"] == "reference" and r["drift_removal"]]
    for ax, fix in zip(axes, (False, True)):
        ax.axhline(0.0, color="black", lw=0.6, zorder=0)
        if ordinary:
            ax.axhline(ordinary[0]["all"], color=ORDINARY_COLOUR, lw=1.2, ls=(0, (4, 3)), zorder=1,
                       label="ordinary simulation, our run")
        mine = [r for r in ours if r["energy_fix"] == fix]
        if mine:
            ax.errorbar([position[int(r["step_fs"])] + 0.1 for r in mine], [r["all"] for r in mine],
                        yerr=[0.0 if np.isnan(r["all_error"]) else r["all_error"] for r in mine],
                        fmt="o", ms=5, color="#0d0887", capsize=2, lw=1.0, zorder=3, label="our runs")
        theirs = [(step, paper[("langevin", "universal", step, fix, "all")]) for step in STEP_LENGTHS
                  if paper and ("langevin", "universal", step, fix, "all") in paper]
        if theirs:
            ax.errorbar([position[s] - 0.1 for s, _ in theirs], [v[0] for _, v in theirs], yerr=[v[1] for _, v in theirs],
                        fmt="D", ms=5, mfc="white", color="#ca457a", capsize=2, lw=1.0, zorder=2, label="paper, their table")
        ax.set_xticks(range(len(STEP_LENGTHS)))
        ax.set_xticklabels([str(s) for s in STEP_LENGTHS])
        ax.set_xlim(-0.5, len(STEP_LENGTHS) - 0.5)
        ax.margins(y=0.12)
        ax.set_xlabel("step length of the model (fs)")
        ax.set_title("Thermostat and energy fix" if fix else "Thermostat only")
    axes[0].set_ylabel("mean temperature minus 450 K (K)")
    axes[1].legend(loc="best")
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(path)
    return fig


# ---------------------------------------------------------------- built-in tests

def write_fake_run(folder, name, n_records, kinetic_K=None, potential_K=None, summary=True, tail=""):
    """A run folder for the tests: n_records lines at the recording interval of the name, with chosen temperature and
    potential energy (K per atom) at every record."""
    s = settings_from_name(name)
    os.makedirs(os.path.join(folder, name))
    stride = 4 if s["kind"] == "reference" else 1
    i = np.arange(n_records)
    time_ps = i * stride * s["step_fs"] / 1000.0
    kinetic_K = np.full(n_records, 450.0) if kinetic_K is None else np.asarray(kinetic_K, float)
    potential_K = np.zeros(n_records) if potential_K is None else np.asarray(potential_K, float)
    kinetic = kinetic_K / PER_ATOM
    potential = -34.9 + potential_K / PER_ATOM
    column4 = kinetic_K + (TARGET_K / N_ATOMS if s["drift_removal"] else 0.0)
    with open(os.path.join(folder, name, "md.out"), "w") as f:
        f.write("# column   1     --> step : The current simulation time step.\n")
        for j in range(n_records):
            f.write(" ".join(f"{v:18.10e}" for v in (i[j] * stride, time_ps[j], kinetic[j] + potential[j], column4[j], kinetic[j],
                                                    potential[j], 1e-5, kinetic[j] / 3.0, kinetic[j] * 2.0 / 3.0)) + "\n")
        f.write(tail)
    if summary:
        with open(os.path.join(folder, name, "summary.json"), "w") as f:
            json.dump({"name": name, **{k: v for k, v in s.items() if v is not None}, "how_it_ended": "planned"}, f)


def selftest():
    import tempfile
    n = [0, 0]

    def ok(condition, what):
        n[0] += 1
        if not condition:
            n[1] += 1
            print("FAILED:", what)

    def raises(function, what):
        try:
            function()
        except ValueError:
            ok(True, what)
        else:
            ok(False, what)

    # names
    s = settings_from_name("m16_Toff_Foff_Roff_Doff")
    ok(s == {"kind": "flashmd", "step_fs": 16.0, "thermostat": False, "energy_fix": False, "random_rotation": False, "drift_removal": False}, "name of a model run with both switches off")
    s = settings_from_name("m1_Ton_Fon")
    ok(s["step_fs"] == 1.0 and s["thermostat"] and s["energy_fix"] and s["random_rotation"] and s["drift_removal"], "name of a run as in the paper")
    s = settings_from_name("ref_Ton")
    ok(s == {"kind": "reference", "step_fs": 0.25, "thermostat": True, "energy_fix": None, "random_rotation": None, "drift_removal": True}, "name of an ordinary simulation")
    ok(settings_from_name("m16_Ton_Foff_Doff")["drift_removal"] is False and settings_from_name("m16_Ton_Foff_Doff")["random_rotation"] is True, "name with one switch off")
    for wrong in ("claims", "logs", "m16_Toff", "ref_Ton_Fon", "ref_Toff_Roff", "m5_Toff_Foff", "m16_Toff_Foff_Doff_Roff", "m16_Toff_Foff_x", "trial_1"):
        ok(settings_from_name(wrong) is None, f"{wrong} is not the name of a run")
    try:                                            # the same rule as the program that makes the runs, if it can be loaded here
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from paper_water import run_name
    except Exception:
        run_name = None
    finally:
        sys.path.pop(0)
    if run_name is not None:
        names = set()
        for step in STEP_LENGTHS:
            for t in (False, True):
                for f in (False, True):
                    for r in (False, True):
                        for d in (False, True):
                            name = run_name("flashmd", step, t, f, r, d)
                            names.add(name)
                            ok(settings_from_name(name) == {"kind": "flashmd", "step_fs": float(step), "thermostat": t, "energy_fix": f, "random_rotation": r, "drift_removal": d}, f"round trip of {name}")
        ok(len(names) == 96, "96 different names of model runs")
        for t in (False, True):
            got = settings_from_name(run_name("reference", 0.25, t, False))
            ok(got is not None and got["kind"] == "reference" and got["thermostat"] == t and got["drift_removal"], "round trip of an ordinary simulation's name")

    # units, on numbers of the trial of 19 Dec (card): 0.437458 Hartree of kinetic energy is 479.65 K; a change of the
    # conserved quantity from -34.517768 to -34.832961 Hartree is -345.59 K per atom
    ok(abs(0.437458 * PER_ATOM - 479.65) < 0.01, "kinetic energy of the start file as temperature")
    ok(abs((-34.832961 + 34.517768) * PER_ATOM + 345.59) < 0.01, "an energy change in K per atom")

    with tempfile.TemporaryDirectory() as tmp:
        # reading a run, and what the columns become
        ramp = np.linspace(450.0, 470.0, 101)
        write_fake_run(tmp, "m16_Toff_Foff", 101, kinetic_K=ramp, potential_K=-2.0 * (ramp - 450.0))
        r = read_run(os.path.join(tmp, "m16_Toff_Foff"))
        ok(r["n_records"] == 101 and abs(r["time_ps"][-1] - 1.6) < 1e-9 and abs(r["recorded_every_fs"] - 16.0) < 1e-6, "records and times of a 16 fs run")
        ok(np.allclose(r["kinetic"], ramp, atol=1e-6) and np.allclose(r["potential"], -2.0 * (ramp - 450.0), atol=1e-6), "kinetic and potential curves")
        ok(np.allclose(r["total"], -(ramp - 450.0), atol=1e-6) and np.allclose(r["conserved"], r["total"], atol=1e-6), "total energy is kinetic plus potential, as change since the start")
        ok(np.allclose(r["table_all"], ramp + 450.0 / 192.0, atol=1e-6), "column 4 is passed on as written")
        ok(np.allclose(r["oxygen"], ramp, atol=1e-6) and np.allclose(r["hydrogen"], ramp, atol=1e-6), "plain temperatures of oxygen and hydrogen (the test file shares the energy by numbers of atoms)")
        ok(np.allclose(r["table_oxygen"], ramp * 64.0 / (64.0 - 16.0 / 18.0), atol=1e-6) and np.allclose(r["table_hydrogen"], ramp * 128.0 / (128.0 - 2.0 / 18.0), atol=1e-6), "oxygen and hydrogen with the authors' divisors")
        ok(r["state"] == "reached the planned length", "state from the summary")
        write_fake_run(tmp, "m16_Toff_Foff_Doff", 11)
        r = read_run(os.path.join(tmp, "m16_Toff_Foff_Doff"))
        ok(np.allclose(r["table_oxygen"], 450.0) and np.allclose(r["table_all"], 450.0), "with the removal of whole-box motion off the plain numbers of atoms are used")
        write_fake_run(tmp, "ref_Ton", 201)
        r = read_run(os.path.join(tmp, "ref_Ton"))
        ok(abs(r["time_ps"][-1] - 0.2) < 1e-9 and abs(r["recorded_every_fs"] - 1.0) < 1e-6, "an ordinary simulation records every 1 fs")

        # a run that is still writing; lines that are no numbers
        write_fake_run(tmp, "m4_Ton_Foff", 50, summary=False, tail="   5.00000000e+01     2.0000")
        r = read_run(os.path.join(tmp, "m4_Ton_Foff"))
        ok(r["n_records"] == 50 and r["last_line_unfinished"] and r["state"].startswith("still running"), "an unfinished last line is left out")
        write_fake_run(tmp, "m8_Ton_Foff", 20, summary=False, tail=" ".join(["nan"] * 9) + "\n")
        r = read_run(os.path.join(tmp, "m8_Ton_Foff"))
        ok(r["n_records"] == 20 and r["n_records_not_numbers"] == 1, "closing lines that are not numbers are left out and counted")
        write_fake_run(tmp, "m32_Ton_Foff", 20, summary=False)
        with open(os.path.join(tmp, "m32_Ton_Foff", "md.out")) as f:
            text = f.read().split("\n")
        text[5] = "1 2 3"
        with open(os.path.join(tmp, "m32_Ton_Foff", "md.out"), "w") as f:
            f.write("\n".join(text))
        raises(lambda: read_run(os.path.join(tmp, "m32_Ton_Foff")), "a broken line in the middle is an error")
        # a folder whose records do not fit its name; a summary of another run
        write_fake_run(tmp, "m64_Ton_Foff", 20)
        os.rename(os.path.join(tmp, "m64_Ton_Foff"), os.path.join(tmp, "m1_Ton_Foff"))
        raises(lambda: read_run(os.path.join(tmp, "m1_Ton_Foff")), "records of another step length (and a summary of another run) are refused")
        write_fake_run(tmp, "m64_Toff_Fon", 20)
        with open(os.path.join(tmp, "m64_Toff_Fon", "summary.json"), "w") as f:
            json.dump({"name": "m64_Toff_Fon", "energy_fix": False, "how_it_ended": "stopped"}, f)
        raises(lambda: read_run(os.path.join(tmp, "m64_Toff_Fon")), "a summary that contradicts the name is refused")

        runs, problems = collect(tmp)
        ok(set(runs) == {"m16_Toff_Foff", "m16_Toff_Foff_Doff", "ref_Ton", "m4_Ton_Foff", "m8_Ton_Foff"} and len(problems) == 3, "collect keeps the readable runs and names the others")

    # block means and the uncertainty of a mean
    t = np.arange(0, 2001) * 0.05                                   # 0 to 100 ps, every 0.05 ps
    y = np.floor(t / 5.0 + 1e-9) + 1.0                              # block k (5 ps) holds the value k + 1
    centres, means = block_means(t, y, 5.0, complete_only=True)
    ok(len(means) == 20 and np.allclose(means, np.arange(1, 21)) and np.allclose(centres, np.arange(20) * 5.0 + 2.475), "complete blocks of 5 ps")
    ok(np.array_equal(block_means(t, y, 5.0, with_counts=True)[2], [100] * 20 + [1]), "numbers of records in the windows")
    fake = {"time_ps": t, "total": y, "recorded_every_fs": 50.0}
    ok(len(curve(fake, "total", 100.0, 5.0)[0]) == 20 and len(curve(fake, "total", 50.0, 5.0)[0]) == 10, "a curve leaves out a last window with a single record")
    ok(len(curve(fake, "total", 100.0, 0.01)[0]) == 2001, "a curve is never finer than the recording interval")
    centres, means = block_means(np.arange(5) * 0.064, np.arange(5.0), 0.064)
    ok(np.allclose(centres, np.arange(5) * 0.064) and np.allclose(means, np.arange(5.0)), "a window with one record sits at that record")
    centres, means = block_means(t, y, 5.0)
    ok(len(means) == 21 and means[-1] == 21.0 and centres[-1] == 100.0, "without complete_only the window of the last record is kept")
    mean, error, n_blocks = mean_and_error(t, y, 5.0)
    ok(n_blocks == 20 and abs(error - np.std(np.arange(1, 21), ddof=1) / np.sqrt(20)) < 1e-12 and abs(error - 1.3229) < 1e-4, "uncertainty of the mean from 20 blocks")
    ok(abs(mean - y.mean()) < 1e-12, "the mean is that of all recorded values")
    ok(np.isnan(mean_and_error(t[:250], y[:250], 5.0)[1]), "fewer than four blocks: no uncertainty")
    ok(np.allclose(spread([0.0, 0.1, 5.0], 1.0), [-0.3, 0.7, 4.7]) and np.all(np.diff(np.sort(spread([0.0, 0.1, 0.2, 5.0], 1.0))) >= 1.0 - 1e-12), "labels are moved at least the gap apart")
    ok(np.allclose(spread([3.0, 1.0, 2.0], 0.5), [3.0, 1.0, 2.0]), "labels that are far enough apart stay")

    # the table, and the paper's table
    with tempfile.TemporaryDirectory() as tmp:
        steps = np.arange(0, 6251)                                   # 100 ps of a 16 fs model
        write_fake_run(tmp, "m16_Ton_Foff", 6251, kinetic_K=430.0 + 4.0 * np.sin(steps / 7.0))
        write_fake_run(tmp, "m16_Toff_Foff", 11)
        runs, problems = collect(tmp)
        rows = temperature_table(runs)
        ok(len(rows) == 1 and rows[0]["name"] == "m16_Ton_Foff" and rows[0]["n_blocks"] == 20, "the table holds the runs with the thermostat on")
        ok(abs(rows[0]["all"] - (430.0 + 450.0 / 192.0 - 450.0)) < 0.05 and abs(rows[0]["oxygen"] - (430.0 * 64 / (64 - 16 / 18) - 450.0)) < 0.05, "table values of a run at 430 K")
        ok(rows[0]["all_error"] < 0.05, "a steady run has a small uncertainty")
        text = os.path.join(tmp, "paper.txt")
        with open(text, "w") as f:
            f.write("\nlangevin universal 16 False all\nRECOMPUTED: maxlag (100) > 30 * ac_time (30.4)\n-22.5 1.0\n\nsvr water 1 True H\n0.25 0.5\n")
        p = paper_table(text)
        ok(p == {("langevin", "universal", 16, False, "all"): (-22.5, 1.0), ("svr", "water", 1, True, "H"): (0.25, 0.5)}, "the paper's table is read")
        import io
        out = io.StringIO()
        print_table(rows, None, out)
        ok("m16_Ton_Foff" in out.getvalue(), "the table prints")
    authors = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "paper_water", "authors_table.txt")
    if os.path.exists(authors):
        p = paper_table(authors)
        ok(len(p) == 72, "the copy of the authors' table holds 72 entries")
        got = [round(p[("langevin", "universal", s, False, "all")][0], 1) for s in (1, 4, 16)]
        ok(got == [33.8, 10.7, -22.5], f"the paper's thermostat-only offsets of the universal models (read: {got})")

    # the pictures (only where matplotlib is installed)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        print("matplotlib is not installed here: the pictures were not tested")
    if plt is not None:
        with tempfile.TemporaryDirectory() as tmp:
            sets = os.path.join(tmp, "set")
            os.makedirs(sets)
            rng = np.random.default_rng(0)
            for i, step in enumerate(STEP_LENGTHS):
                n_rec = int(20000 // step) + 1
                x = np.arange(n_rec) * step / 1000.0
                for rotation in ("", "_Roff"):
                    for drift in ("", "_Doff"):
                        write_fake_run(sets, f"m{step}_Toff_Foff{rotation}{drift}", n_rec if step != 64 else n_rec // 3,
                                       kinetic_K=(450.0 + (i - 2) * 6.0 * x + rng.normal(0, 3, n_rec))[: n_rec if step != 64 else n_rec // 3],
                                       potential_K=((i - 2) * 3.0 * x)[: n_rec if step != 64 else n_rec // 3])
                for fix in ("Foff", "Fon"):
                    write_fake_run(sets, f"m{step}_Ton_{fix}", n_rec, kinetic_K=450.0 + (0.0 if fix == "Fon" else (2 - i) * 8.0) + rng.normal(0, 3, n_rec))
            for name in ("ref_Toff", "ref_Ton"):
                write_fake_run(sets, name, 20001, kinetic_K=450.0 + rng.normal(0, 3, 20001))
            runs, problems = collect(sets)
            ok(len(runs) == 38 and not problems, "the test set is read")
            plain_style()
            pictures = os.path.join(tmp, "pictures")
            os.makedirs(pictures)
            fig = draw_energies(runs, os.path.join(pictures, "a.png"), thermostat=False, energy_fix=False)
            ok(len(fig.axes) == 3 and len(fig.axes[0].lines) == 8, "energies: six lines, the ordinary simulation and the cross of the run that ended early")
            plt.close(fig)
            fig = draw_energies(runs, os.path.join(pictures, "b.png"), thermostat=True, energy_fix=False, until_ps=5.0)
            ok(fig.axes[0].get_xlim() == (0.0, 5.0), "energies up to a chosen time")
            plt.close(fig)
            fig = draw_switches(runs, os.path.join(pictures, "c.png"))
            ok(len(fig.axes) == 4, "the four panels of the two smaller steps")
            plt.close(fig)
            rows = temperature_table(runs)
            ok(len(rows) == 13, "table rows of the test set")
            fig = draw_table(rows, {("langevin", "universal", 16, False, "all"): (-22.5, 1.0)}, os.path.join(pictures, "d.png"))
            ok(len(fig.axes) == 2, "the table as a picture")
            plt.close(fig)
            ok(all(os.path.getsize(os.path.join(pictures, f)) > 10000 for f in ("a.png", "b.png", "c.png", "d.png")), "four pictures were written")
            raises(lambda: draw_energies({}, os.path.join(pictures, "e.png"), thermostat=False, energy_fix=False), "no runs, no picture")

    print("ALL PASS" if n[1] == 0 else f"{n[1]} FAILED", f"({n[0]} checks)")
    return n[1] == 0


# ---------------------------------------------------------------- commands

def report(runs, problems, out=sys.stdout):
    for name, r in runs.items():
        extra = ""
        if r["n_records_not_numbers"]:
            extra += f"; {r['n_records_not_numbers']} closing line(s) were not numbers"
        print(f"{name:26s} {r['n_records']:7d} records, {r['time_ps'][-1]:8.3f} ps, {r['state']}{extra}", file=out)
    for p in problems:
        print("NOT READ:", p, file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("command", nargs="?", choices=("table", "draw"))
    parser.add_argument("set_folder", nargs="?")
    parser.add_argument("picture_folder", nargs="?")
    parser.add_argument("--paper", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "paper_water", "authors_table.txt"))
    parser.add_argument("--until_ps", type=float, default=None)
    args = parser.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.command is None or args.set_folder is None:
        parser.error("a command and the folder of the set are needed")
    runs, problems = collect(args.set_folder)
    report(runs, problems)
    paper = paper_table(args.paper) if os.path.exists(args.paper) else None
    rows = temperature_table(runs)
    if args.command == "table":
        print_table(rows, paper)
        return
    if args.picture_folder is None:
        parser.error("draw needs a folder for the pictures")
    here, there = os.path.realpath(args.set_folder), os.path.realpath(args.picture_folder)
    if there == here or there.startswith(here + os.sep):
        parser.error("the pictures do not go into the folder of the runs")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plain_style()
    os.makedirs(args.picture_folder, exist_ok=True)
    for thermostat in (False, True):
        for fix in (False, True):
            if any(pick(runs, thermostat, fix)[0]):
                target = os.path.join(args.picture_folder, f"energies_T{'on' if thermostat else 'off'}_F{'on' if fix else 'off'}.png")
                plt.close(draw_energies(runs, target, thermostat, fix, until_ps=args.until_ps))
                print("wrote", target)
    if any(pick(runs, False, False, rotation, drift)[0] for rotation in (True, False) for drift in (True, False)):
        target = os.path.join(args.picture_folder, "switches_Toff_Foff.png")
        plt.close(draw_switches(runs, target, until_ps=args.until_ps))
        print("wrote", target)
    if rows:
        target = os.path.join(args.picture_folder, "temperature_table.png")
        plt.close(draw_table(rows, paper, target))
        print("wrote", target)


if __name__ == "__main__":
    main()
