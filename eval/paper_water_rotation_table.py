"""Table and picture of the paper_water rotation tests (experiments/paper_water/card.md, "Rotation tests").

Question: which part of the random rotation that FlashMD applies before every step makes the published models heat
the water box? Five versions of the rotation are compared for the 1, 4 and 16 fs models, all with the thermostat on,
the energy fix off and drift removal on:

    off     no rotation                                   (the 100 ps set's run  m<S>_Ton_Foff_Roff, first 5 ps)
    fixed   one rotation, the same at every step          (rotation test)
    proper  a new rotation at every step, no mirror image (rotation test)
    mirror  no rotation; mirror image on half the steps   (rotation test)
    both    a new rotation and mirror image, as published (the 100 ps set's run  m<S>_Ton_Foff, first 5 ps)

For each run two numbers are taken from its record file (read with the reviewed reader of eval/paper_water_graphs.py):

    temperature   mean of the simulation program's temperature column from 1 ps to 5 ps, minus 450 K; also for the
                  oxygen and the hydrogen atoms alone, as in the authors' table script. The first picosecond is left
                  out while the thermostat settles (the runs start from freshly drawn velocities and read 415.5 K
                  at step 0). Its uncertainty is the standard error of the means of the eight 0.5 ps blocks between
                  1 and 5 ps; that is on the low side: 4 ps means inside the 100 ps runs scatter by about 5 K.
    energy put in the fitted slope of column 3 of the record file ("conserved") over 0 to 5 ps, in K per atom per fs.
                  With the energy fix off, the change of that column is the energy the model's own steps put in.

Usage, from the repository's root:
    python eval/paper_water_rotation_table.py <the 100 ps set's folder> <the rotation tests' folder> <folder for the results>
    python eval/paper_water_rotation_table.py --selftest
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_water_graphs as g  # noqa: E402

STEPS = (1, 4, 16)
FROM_PS, UNTIL_PS, BLOCK_PS = 1.0, 5.0, 0.5
ROWS = [  # key, label in the picture, longer description, where the run comes from
    ("off", "no turning", "no rotation", "set"),
    ("fixed", "turned once, then kept", "one rotation, the same at every step", "test"),
    ("proper", "new turn every step", "a new rotation at every step, no mirror image", "test"),
    ("mirror", "mirror image on half the steps", "no rotation, mirror image on half the steps", "test"),
    ("both", "new turn and mirror (published)", "a new rotation and mirror image at every step, as published", "set"),
]
SAME, CHANGES = "#3B6FB6", "#C8510A"
CHANGING = ("proper", "mirror", "both")


def window_mean(time_ps, y):
    """Mean of y over FROM_PS <= time < UNTIL_PS and the standard error from the means of the 0.5 ps blocks in it."""
    time_ps, y = np.asarray(time_ps, float), np.asarray(y, float)
    keep = (time_ps >= FROM_PS - 1e-9) & (time_ps < UNTIL_PS - 1e-9)
    if keep.sum() < 2:
        raise ValueError("fewer than two records between %g and %g ps" % (FROM_PS, UNTIL_PS))
    block = np.floor((time_ps[keep] - FROM_PS) / BLOCK_PS + 1e-9).astype(int)
    n_blocks = int(round((UNTIL_PS - FROM_PS) / BLOCK_PS))
    counts = np.bincount(block, minlength=n_blocks)
    if len(counts) != n_blocks or counts.min() < 0.5 * counts.max():
        raise ValueError("the records do not fill the %d blocks between %g and %g ps evenly: %s" % (n_blocks, FROM_PS, UNTIL_PS, counts))
    means = np.bincount(block, weights=y[keep], minlength=n_blocks) / counts
    return float(y[keep].mean()), float(means.std(ddof=1) / np.sqrt(n_blocks)), int(keep.sum())


def slope_per_fs(time_ps, y):
    """Fitted slope of y against time over 0 <= time <= UNTIL_PS, per fs."""
    time_ps, y = np.asarray(time_ps, float), np.asarray(y, float)
    keep = time_ps <= UNTIL_PS + 1e-9
    return float(np.polyfit(time_ps[keep] * 1000.0, y[keep], 1)[0])


def measures(run):
    """The numbers of one run (see the top of this file)."""
    if run["time_ps"][-1] < UNTIL_PS - 1.5 * run["recorded_every_fs"] / 1000.0:
        raise ValueError(f"{run['name']}: the run ends at {run['time_ps'][-1]:g} ps, before {UNTIL_PS:g} ps")
    if not (run["thermostat"] and not run["energy_fix"] and run["drift_removal"]):
        raise ValueError(f"{run['name']}: not a run with the thermostat on, the energy fix off and drift removal on")
    out = {}
    for column, name in (("table_all", "all"), ("table_oxygen", "oxygen"), ("table_hydrogen", "hydrogen")):
        mean, error, n = window_mean(run["time_ps"], run[column])
        out[name], out[name + "_error"], out["records"] = mean - g.TARGET_K, error, n
    out["energy_put_in"] = slope_per_fs(run["time_ps"], run["conserved"])
    return out


def check_rotation_record(run, folder, kind, set_run):
    """The record the rotation program wrote beside a test run: the kind asked for, one matrix for every step, mirror
    images only where they belong, the model file of the set's run."""
    with open(os.path.join(folder, "rotation_kind.json")) as f:
        record = json.load(f)
    steps = run["n_records"] - 1
    problems = []
    if run["state"] != "reached the planned length":
        problems.append(f"state is '{run['state']}'")
    if record.get("rotation_kind") != kind:
        problems.append(f"rotation kind recorded as {record.get('rotation_kind')}")
    if not (record.get("matrices_handed_out") == record.get("steps_done") == steps):
        problems.append(f"{record.get('matrices_handed_out')} matrices, {record.get('steps_done')} steps done, {steps} steps in the record file")
    if record.get("exit_code_of_paper_water") != 0:
        problems.append(f"exit code {record.get('exit_code_of_paper_water')}")
    mirrors = record.get("of_them_mirror_images")
    if kind == "mirror":
        if not 0.4 * steps < mirrors < 0.6 * steps:
            problems.append(f"{mirrors} mirror images in {steps} steps")
    elif mirrors != 0:
        problems.append(f"{mirrors} mirror images in a run that should have none")
    if not record.get("largest_deviation_from_orthogonal", 1.0) < 1e-10:
        problems.append("a matrix that is not a rotation or a mirror image")
    if (kind == "fixed") != (record.get("fixed_matrix") is not None):
        problems.append("the fixed matrix is recorded for the wrong kind")
    if not (run["random_rotation"] and run["summary"] and run["summary"].get("model_sha256") == set_run["summary"].get("model_sha256")):
        problems.append("rotation not on in the runner, or the model file is not the set's")
    if problems:
        raise ValueError(f"{kind}/{run['name']}: " + "; ".join(problems))
    return record


def collect(set_folder, rotation_folder):
    """{(step length in fs, key): numbers of the run} for the fifteen runs, and the fixed rotation of the tests."""
    table, fixed = {}, []
    for step in STEPS:
        set_runs = {"off": g.read_run(os.path.join(set_folder, f"m{step}_Ton_Foff_Roff")),
                    "both": g.read_run(os.path.join(set_folder, f"m{step}_Ton_Foff"))}
        if set_runs["off"]["random_rotation"] or not set_runs["both"]["random_rotation"]:
            raise ValueError("the set's runs are not the ones with the rotation off and on")
        for key, run in set_runs.items():
            table[(step, key)] = measures(run)
        for kind in ("fixed", "proper", "mirror"):
            folder = os.path.join(rotation_folder, kind, f"m{step}_Ton_Foff")
            run = g.read_run(folder)
            record = check_rotation_record(run, folder, kind, set_runs["both"])
            table[(step, kind)] = measures(run)
            table[(step, kind)]["mirror_images"] = record["of_them_mirror_images"]
            table[(step, kind)]["steps"] = record["steps_done"]
            if kind == "fixed":
                fixed.append(np.array(record["fixed_matrix"], float))
    if not all(np.array_equal(fixed[0], m) for m in fixed):
        raise ValueError("the fixed rotation is not the same in the three runs")
    return table, fixed[0]


def print_table(table, paper, out=sys.stdout):
    print(f"thermostat on, energy fix off, drift removal on. Temperature: mean from {FROM_PS:g} to {UNTIL_PS:g} ps minus 450 K, "
          f"+/- from {BLOCK_PS:g} ps blocks. Energy put in: slope of column 3 over 0 to {UNTIL_PS:g} ps, K per atom per fs.", file=out)
    for step in STEPS:
        theirs = paper.get(("langevin", "universal", step, False, "all")) if paper else None
        extra = f"   paper, 100 ps: {theirs[0]:+.1f} +/- {theirs[1]:.1f} K, which implies {theirs[0] * 2 / 100:+.3f} K per atom per fs" if theirs else ""
        print(f"--- {step} fs model{extra}", file=out)
        for key, _, description, source in ROWS:
            m = table[(step, key)]
            print(f"  {description:<60s} ({source:<4s}): all {m['all']:+7.1f} +/- {m['all_error']:4.1f}   oxygen {m['oxygen']:+7.1f} +/- {m['oxygen_error']:4.1f}"
                  f"   hydrogen {m['hydrogen']:+7.1f} +/- {m['hydrogen_error']:4.1f}   energy put in {m['energy_put_in']:+.3f}", file=out)


def write_csv(table, paper, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_step_fs", "rotation", "run_from", "temperature_minus_450_K", "plus_minus_K", "oxygen_minus_450_K", "oxygen_plus_minus_K",
                    "hydrogen_minus_450_K", "hydrogen_plus_minus_K", "energy_put_in_K_per_atom_per_fs", "paper_temperature_minus_450_K_100ps"])
        for step in STEPS:
            theirs = paper.get(("langevin", "universal", step, False, "all")) if paper else None
            for key, _, description, source in ROWS:
                m = table[(step, key)]
                w.writerow([step, description, "100 ps set, first 5 ps" if source == "set" else "rotation test, 5 ps",
                            f"{m['all']:.1f}", f"{m['all_error']:.1f}", f"{m['oxygen']:.1f}", f"{m['oxygen_error']:.1f}", f"{m['hydrogen']:.1f}",
                            f"{m['hydrogen_error']:.1f}", f"{m['energy_put_in']:.3f}", f"{theirs[0]:.1f}" if theirs else ""])


def signed(value):
    return f"{value:+.0f}".replace("-", "\u2212")


def draw(table, paper, path):
    """One panel for each model: the temperature of the five versions as dots on a line from 0 (the thermostat's
    temperature), the paper's value as a dashed line. Returns the figure, saved and still open."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    g.plain_style()
    fig, axes = plt.subplots(1, len(STEPS), figsize=(7.0, 2.9), sharey=True)
    rows = np.arange(len(ROWS))
    for ax, step in zip(axes, STEPS):
        values = [table[(step, key)]["all"] for key, *_ in ROWS]
        errors = [table[(step, key)]["all_error"] for key, *_ in ROWS]
        theirs = paper[("langevin", "universal", step, False, "all")][0]
        low = min([v - e for v, e in zip(values, errors)] + [theirs, 0.0])
        high = max([v + e for v, e in zip(values, errors)] + [theirs, 0.0])
        left, right = low - 0.17 * (high - low), high + 0.42 * (high - low)       # room at the right for the numbers
        ax.set_xlim(left, right)
        ax.axvline(0.0, color="#8A8A8A", lw=0.8, zorder=1)
        ax.plot([theirs, theirs], [-0.55, len(ROWS) - 0.45], color="#3D3D3D", lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.text(theirs, -0.62, "paper " + signed(theirs), ha="left" if theirs - left < 0.3 * (right - left) else "center", va="bottom",
                fontsize=8, color="#3D3D3D")
        for row, (key, *_), value, error in zip(rows, ROWS, values, errors):
            changing = key in CHANGING
            ax.plot([0.0, value], [row, row], color="#9A9A9A", lw=1.0, zorder=2)
            ax.errorbar(value, row, xerr=error, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=3)
            ax.plot(value, row, "s" if changing else "o", color=CHANGES if changing else SAME, ms=6.5, mec="white", mew=0.6, zorder=4)
            ax.annotate(signed(value), (1.0, row), xycoords=("axes fraction", "data"), xytext=(-2, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8)
        ax.set_title(f"{step} fs model", fontsize=9)
        ax.set_ylim(len(ROWS) - 0.45, -1.35)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(rows)
    axes[0].set_yticklabels([label for _, label, *_ in ROWS])
    fig.supxlabel(f"mean temperature minus 450 K  (K, from {FROM_PS:g} to {UNTIL_PS:g} ps)", fontsize=9, x=0.645, y=0.085)
    handles = [Line2D([], [], marker="o", ls="none", color=SAME, ms=6.5, label="same direction at every step"),
               Line2D([], [], marker="s", ls="none", color=CHANGES, ms=6.5, label="direction changes between steps")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.645, -0.035), handletextpad=0.3,
               columnspacing=1.6)
    fig.suptitle("Thermostat only: the extra heat appears whenever the direction changes between steps", x=0.012, ha="left", fontsize=9, y=0.995)
    fig.subplots_adjust(left=0.30, right=0.985, top=0.84, bottom=0.235, wspace=0.10)
    fig.savefig(path)
    return fig


def selftest():
    checks = []

    def check(what, ok):
        checks.append(bool(ok))
        if not ok:
            print("FAILED:", what)

    # a line of slope 2 per ps on top of 450, recorded every 4 fs up to 5 ps
    t = np.arange(1251) * 0.004
    mean, error, n = window_mean(t, 450.0 + 2.0 * t)
    check("window mean of a line", abs(mean - (450.0 + 2.0 * t[(t >= 1 - 1e-9) & (t < 5 - 1e-9)].mean())) < 1e-9 and n == 1000)
    check("the record at exactly 5 ps is not in the window", abs(mean - (450.0 + 2.0 * 2.998)) < 1e-9)
    check("standard error of a line: blocks 1 K apart", abs(error - np.std(np.arange(8.0), ddof=1) / np.sqrt(8)) < 1e-9)
    mean, error, n = window_mean(t, np.full_like(t, 3.0))
    check("constant: no error", mean == 3.0 and error == 0.0)
    # recorded every 16 fs: the last record is at 4.992 ps, 250 records in the window
    t16 = np.arange(313) * 0.016
    mean, error, n = window_mean(t16, t16)
    check("16 fs records", n == 250 and abs(mean - t16[(t16 >= 1 - 1e-9) & (t16 < 5 - 1e-9)].mean()) < 1e-12)
    check("slope per fs", abs(slope_per_fs(t, 7.0 + 0.25 * t * 1000.0) - 0.25) < 1e-12)
    check("slope uses 0 to 5 ps only", abs(slope_per_fs(np.arange(2001) * 0.004, np.where(np.arange(2001) <= 1250, 1.0, 99.0)) - 0.0) < 1e-12)
    try:
        window_mean(np.arange(100) * 0.016, np.zeros(100))
        check("a run that ends before 5 ps is refused", False)
    except ValueError:
        check("a run that ends before 5 ps is refused", True)
    check("minus sign", signed(-19.3) == "\u221219" and signed(3.5) in ("+4", "+3") and signed(199.6) == "+200")
    print(f"selftest: {sum(checks)} of {len(checks)} checks passed")
    return all(checks)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set_folder", nargs="?")
    p.add_argument("rotation_folder", nargs="?")
    p.add_argument("out_folder", nargs="?")
    p.add_argument("--paper", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "paper_water", "authors_table.txt"))
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not (a.set_folder and a.rotation_folder and a.out_folder):
        p.error("three folders are needed: the set's, the rotation tests', and one for the results")
    paper = g.paper_table(a.paper)
    table, fixed = collect(a.set_folder, a.rotation_folder)
    print_table(table, paper)
    print("the fixed rotation of the tests (the same in the three runs), a turn of "
          f"{np.degrees(np.arccos((np.trace(fixed) - 1) / 2)):.1f} degrees:\n{np.round(fixed, 4)}")
    os.makedirs(a.out_folder, exist_ok=True)
    write_csv(table, paper, os.path.join(a.out_folder, "water_rotation_tests_table.csv"))
    import matplotlib.pyplot as plt
    plt.close(draw(table, paper, os.path.join(a.out_folder, "water_rotation_tests.png")))
    print("written:", os.path.join(a.out_folder, "water_rotation_tests_table.csv"), "and", os.path.join(a.out_folder, "water_rotation_tests.png"))


if __name__ == "__main__":
    main()
