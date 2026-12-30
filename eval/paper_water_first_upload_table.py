"""Table and picture of the runs with the first-upload model files (experiments/paper_water/card.md, "First-upload
files").

Question: do the model files first uploaded to the authors' page (25 May 2025) give the paper's thermostat-only
temperatures, which the replaced files (1 June 2025, used by all runs of the set) do not?

For the 1, 4 and 16 fs models four runs are compared, all with the thermostat on, the energy fix off and drift
removal on:

    replaced file, rotation off     the 100 ps set's run  m<S>_Ton_Foff_Roff
    replaced file, rotation on      the 100 ps set's run  m<S>_Ton_Foff
    first-upload file, rotation off <runs folder>/first_upload/m<S>_Ton_Foff_Roff
    first-upload file, rotation on  <runs folder>/first_upload/m<S>_Ton_Foff

For each run two numbers are taken from its record file (read with the reviewed reader of eval/paper_water_graphs.py),
over the same stretch of time for all four (from 1 ps to the end of the shortest of the first-upload runs, at most the
planned length):

    temperature   mean of the simulation program's temperature column from 1 ps on, minus 450 K; also for the oxygen
                  and the hydrogen atoms alone, as in the authors' table script. The first picosecond is left out
                  while the thermostat settles. Its uncertainty is the standard error of the means of 1 ps blocks,
                  which is on the low side when neighbouring blocks are alike.
    energy put in the fitted slope of column 3 of the record file ("conserved") from 0 on, in K per atom per fs.
                  With the energy fix off, the change of that column is the energy the model's own steps put in.

The paper's numbers are the authors' own table file (universal models, Langevin thermostat, energy fix off, 100 ps).

Usage, from the repository's root:
    python eval/paper_water_first_upload_table.py <the 100 ps set's folder> <the first-upload runs' folder> <folder for the results>
    python eval/paper_water_first_upload_table.py --selftest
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
FROM_PS, BLOCK_PS = 1.0, 1.0
FIRST_UPLOAD_SHA256 = {
    1: "dbf5de6dfda2a40795219c39bae10039ee320c9a042cc64a330febc2c1afdbf0",
    4: "43ea6e4be037116820d5086907aa6c7074f048cc4bf1ff01ae77dd04a8148541",
    16: "711f873fa4e9286e26e8dbf1f9ca2cf131e178504c3c1387d1df0ac3e1c5fe99",
}
ROWS = [  # key, label in the picture, longer description
    ("replaced_off", "replaced file, no turning", "replaced file (1 June 2025), rotation off"),
    ("replaced_on", "replaced file, turning", "replaced file (1 June 2025), rotation on, as published"),
    ("first_off", "original file, no turning", "first-upload file (25 May 2025), rotation off"),
    ("first_on", "original file, turning", "first-upload file (25 May 2025), rotation on, as published"),
]
REPLACED, FIRST = "#C8510A", "#3B6FB6"


def window_mean(time_ps, y, until_ps):
    """Mean of y over FROM_PS <= time < until_ps, the standard error from the means of the 1 ps blocks in it, the
    number of records and of blocks."""
    time_ps, y = np.asarray(time_ps, float), np.asarray(y, float)
    keep = (time_ps >= FROM_PS - 1e-9) & (time_ps < until_ps - 1e-9)
    n_blocks = int(np.floor((until_ps - FROM_PS) / BLOCK_PS + 1e-9))
    if n_blocks < 4:
        raise ValueError(f"fewer than four blocks of {BLOCK_PS:g} ps between {FROM_PS:g} and {until_ps:g} ps")
    block = np.floor((time_ps[keep] - FROM_PS) / BLOCK_PS + 1e-9).astype(int)
    in_blocks = block < n_blocks                                  # a last stretch shorter than a block is in the mean, not in the error
    counts = np.bincount(block[in_blocks], minlength=n_blocks)
    if counts.min() < 0.5 * counts.max():
        raise ValueError(f"the records do not fill the {n_blocks} blocks evenly: {counts}")
    means = np.bincount(block[in_blocks], weights=y[keep][in_blocks], minlength=n_blocks) / counts
    return float(y[keep].mean()), float(means.std(ddof=1) / np.sqrt(n_blocks)), int(keep.sum()), n_blocks


def slope_per_fs(time_ps, y, until_ps):
    """Fitted slope of y against time over 0 <= time < until_ps, per fs."""
    time_ps, y = np.asarray(time_ps, float), np.asarray(y, float)
    keep = time_ps < until_ps - 1e-9
    return float(np.polyfit(time_ps[keep] * 1000.0, y[keep], 1)[0])


def measures(run, until_ps):
    """The numbers of one run over the stretch that ends at until_ps (see the top of this file)."""
    if run["time_ps"][-1] < until_ps - 1.5 * run["recorded_every_fs"] / 1000.0:
        raise ValueError(f"{run['name']}: the run ends at {run['time_ps'][-1]:g} ps, before {until_ps:g} ps")
    if not (run["thermostat"] and not run["energy_fix"] and run["drift_removal"]):
        raise ValueError(f"{run['name']}: not a run with the thermostat on, the energy fix off and drift removal on")
    out = {"state": run["state"], "ends_ps": float(run["time_ps"][-1])}
    for column, name in (("table_all", "all"), ("table_oxygen", "oxygen"), ("table_hydrogen", "hydrogen")):
        mean, error, n, blocks = window_mean(run["time_ps"], run[column], until_ps)
        out[name], out[name + "_error"], out["records"], out["blocks"] = mean - g.TARGET_K, error, n, blocks
    out["energy_put_in"] = slope_per_fs(run["time_ps"], run["conserved"], until_ps)
    return out


def check_record(run, folder, step):
    """The record eval/paper_water_older_format.py wrote beside a first-upload run."""
    with open(os.path.join(folder, "older_format.json")) as f:
        record = json.load(f)
    steps = run["n_records"] - 1
    problems = []
    if record.get("model_sha256") != FIRST_UPLOAD_SHA256[step] or (run["summary"] or {}).get("model_sha256") != FIRST_UPLOAD_SHA256[step]:
        problems.append("the model file is not the first-upload file")
    if record.get("exported_for") != "metatensor":
        problems.append(f"exported for {record.get('exported_for')}")
    if record.get("label") != "first_upload":
        problems.append(f"label {record.get('label')}")
    if not (record.get("model_calls") == record.get("steps_done") == steps):
        problems.append(f"{record.get('model_calls')} model calls, {record.get('steps_done')} steps done, {steps} steps in the record file")
    if record.get("exit_code_of_paper_water") not in (0, 2):
        problems.append(f"exit code {record.get('exit_code_of_paper_water')}")
    if problems:
        raise ValueError(f"first_upload/{run['name']}: " + "; ".join(problems))
    return record


def collect(set_folder, runs_folder):
    """{(step length in fs, key): numbers of the run}, the stretch used for each model, and notes."""
    table, until, notes = {}, {}, []
    for step in STEPS:
        runs = {}
        for key, rotation in (("first_off", False), ("first_on", True)):
            folder = os.path.join(runs_folder, "first_upload", f"m{step}_Ton_Foff" + ("" if rotation else "_Roff"))
            run = g.read_run(folder)
            if run["random_rotation"] != rotation:
                raise ValueError(f"{folder}: the rotation setting is not the one its place says")
            record = check_record(run, folder, step)
            runs[key] = run
            if run["state"] != "reached the planned length":
                notes.append(f"{step} fs, first-upload file, rotation {'on' if rotation else 'off'}: {run['state']} at {run['time_ps'][-1]:.2f} ps")
            runs[key]["whole_box_handling"] = record.get("whole_box_handling_of_the_stored_code")
        for key, name in (("replaced_off", f"m{step}_Ton_Foff_Roff"), ("replaced_on", f"m{step}_Ton_Foff")):
            runs[key] = g.read_run(os.path.join(set_folder, name))
            if (runs[key]["summary"] or {}).get("model_sha256") == FIRST_UPLOAD_SHA256[step]:
                raise ValueError(f"{name} of the set used the first-upload file")
        # the same stretch for the four runs: whole picoseconds up to the end of the shortest first-upload run
        shortest = min(runs["first_off"]["time_ps"][-1], runs["first_on"]["time_ps"][-1])
        until[step] = float(np.floor(shortest + 1.5 * max(r["recorded_every_fs"] for r in runs.values()) / 1000.0))
        for key, run in runs.items():
            table[(step, key)] = measures(run, until[step])
        whole = g.mean_and_error(runs["replaced_on"]["time_ps"], runs["replaced_on"]["table_all"])
        table[(step, "replaced_on")]["whole_run"] = float(whole[0] - g.TARGET_K)
    return table, until, notes


def print_table(table, until, paper, notes, out=sys.stdout):
    print(f"thermostat on, energy fix off, drift removal on. Temperature: mean from {FROM_PS:g} ps to the end of the stretch minus 450 K, "
          f"+/- from {BLOCK_PS:g} ps blocks. Energy put in: slope of column 3 from 0 to the end of the stretch, K per atom per fs.", file=out)
    for step in STEPS:
        theirs = {w: paper.get(("langevin", "universal", step, False, w)) for w in ("all", "O", "H")} if paper else {}
        extra = (f"   paper, 100 ps: all {theirs['all'][0]:+.1f} +/- {theirs['all'][1]:.1f}, oxygen {theirs['O'][0]:+.1f}, hydrogen {theirs['H'][0]:+.1f} K"
                 if theirs.get("all") else "")
        print(f"--- {step} fs model, stretch 0 to {until[step]:g} ps{extra}", file=out)
        for key, _, description in ROWS:
            m = table[(step, key)]
            print(f"  {description:<58s}: all {m['all']:+7.1f} +/- {m['all_error']:4.1f}   oxygen {m['oxygen']:+7.1f} +/- {m['oxygen_error']:4.1f}"
                  f"   hydrogen {m['hydrogen']:+7.1f} +/- {m['hydrogen_error']:4.1f}   energy put in {m['energy_put_in']:+.3f}", file=out)
    for note in notes:
        print("note:", note, file=out)


def write_csv(table, until, paper, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_step_fs", "run", "stretch_until_ps", "temperature_minus_450_K", "plus_minus_K", "oxygen_minus_450_K", "oxygen_plus_minus_K",
                    "hydrogen_minus_450_K", "hydrogen_plus_minus_K", "energy_put_in_K_per_atom_per_fs", "run_ended", "paper_temperature_minus_450_K_100ps",
                    "paper_oxygen", "paper_hydrogen"])
        for step in STEPS:
            theirs = [paper.get(("langevin", "universal", step, False, w)) for w in ("all", "O", "H")] if paper else [None] * 3
            for key, _, description in ROWS:
                m = table[(step, key)]
                w.writerow([step, description, f"{until[step]:g}", f"{m['all']:.1f}", f"{m['all_error']:.1f}", f"{m['oxygen']:.1f}", f"{m['oxygen_error']:.1f}",
                            f"{m['hydrogen']:.1f}", f"{m['hydrogen_error']:.1f}", f"{m['energy_put_in']:.3f}", m["state"]] + [f"{t[0]:.1f}" if t else "" for t in theirs])


def signed(value):
    return f"{value:+.0f}".replace("-", "\u2212")


def draw(table, until, paper, path):
    """One panel for each model: the temperature of the four runs as dots on a line from 0 (the thermostat's
    temperature), the paper's value as a dashed line. Returns the figure, saved and still open."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    g.plain_style()
    fig, axes = plt.subplots(1, len(STEPS), figsize=(7.0, 2.7), sharey=True)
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
            first = key.startswith("first")
            ax.plot([0.0, value], [row, row], color="#9A9A9A", lw=1.0, zorder=2)
            ax.errorbar(value, row, xerr=error, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=3)
            ax.plot(value, row, "o" if first else "s", color=FIRST if first else REPLACED, ms=6.5, mec="white", mew=0.6, zorder=4)
            ax.annotate(signed(value), (1.0, row), xycoords=("axes fraction", "data"), xytext=(-2, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8)
        ax.set_title(f"{step} fs model (0 to {until[step]:g} ps)", fontsize=9)
        ax.set_ylim(len(ROWS) - 0.45, -1.35)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(rows)
    axes[0].set_yticklabels([label for _, label, _ in ROWS])
    fig.supxlabel(f"mean temperature minus 450 K  (K, from {FROM_PS:g} ps on)", fontsize=9, x=0.635, y=0.09)
    handles = [Line2D([], [], marker="s", ls="none", color=REPLACED, ms=6.5, label="file on the authors' page since 1 June 2025"),
               Line2D([], [], marker="o", ls="none", color=FIRST, ms=6.5, label="file first uploaded with the paper")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.635, -0.04), handletextpad=0.3,
               columnspacing=1.6)
    fig.suptitle("Thermostat only: the paper's water temperatures, with the replaced and with the original model files", x=0.012, ha="left", fontsize=9, y=0.995)
    fig.subplots_adjust(left=0.27, right=0.985, top=0.83, bottom=0.25, wspace=0.10)
    fig.savefig(path)
    return fig


def selftest():
    checks = []

    def check(what, ok):
        checks.append(bool(ok))
        if not ok:
            print("FAILED:", what)

    t = np.arange(5001) * 0.004                                   # recorded every 4 fs up to 20 ps
    mean, error, n, blocks = window_mean(t, 450.0 + 2.0 * t, 20.0)
    inside = (t >= 1 - 1e-9) & (t < 20 - 1e-9)
    check("window mean of a line", abs(mean - (450.0 + 2.0 * t[inside].mean())) < 1e-9 and n == int(inside.sum()) == 4750 and blocks == 19)
    check("standard error of a line: blocks 2 K apart", abs(error - 2.0 * np.std(np.arange(19.0), ddof=1) / np.sqrt(19)) < 1e-9)
    mean, error, n, blocks = window_mean(t, np.full_like(t, 3.0), 20.0)
    check("constant: no error", mean == 3.0 and error == 0.0)
    mean, error, n, blocks = window_mean(t, t, 7.0)
    check("a shorter stretch", blocks == 6 and abs(mean - t[(t >= 1 - 1e-9) & (t < 7 - 1e-9)].mean()) < 1e-12)
    t16 = np.arange(1251) * 0.016                                 # recorded every 16 fs: the last record is at 20.0 ps
    mean, error, n, blocks = window_mean(t16, t16, 20.0)
    check("16 fs records", blocks == 19 and n == int(((t16 >= 1 - 1e-9) & (t16 < 20 - 1e-9)).sum()))
    try:
        window_mean(t, t, 4.0)
        check("fewer than four blocks are refused", False)
    except ValueError:
        check("fewer than four blocks are refused", True)
    check("slope per fs", abs(slope_per_fs(t, 7.0 + 0.25 * t * 1000.0, 20.0) - 0.25) < 1e-12)
    check("slope uses the stretch only", abs(slope_per_fs(t, np.where(t < 10 - 1e-9, 1.0, 99.0), 10.0)) < 1e-12)
    check("minus sign", signed(-19.3) == "\u221219" and signed(199.6) == "+200")
    print(f"selftest: {sum(checks)} of {len(checks)} checks passed")
    return all(checks)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set_folder", nargs="?")
    p.add_argument("runs_folder", nargs="?")
    p.add_argument("out_folder", nargs="?")
    p.add_argument("--paper", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "paper_water", "authors_table.txt"))
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not (a.set_folder and a.runs_folder and a.out_folder):
        p.error("three folders are needed: the set's, the first-upload runs', and one for the results")
    paper = g.paper_table(a.paper)
    table, until, notes = collect(a.set_folder, a.runs_folder)
    print_table(table, until, paper, notes)
    os.makedirs(a.out_folder, exist_ok=True)
    write_csv(table, until, paper, os.path.join(a.out_folder, "water_first_upload_table.csv"))
    import matplotlib.pyplot as plt
    plt.close(draw(table, until, paper, os.path.join(a.out_folder, "water_first_upload.png")))
    print("written:", os.path.join(a.out_folder, "water_first_upload_table.csv"), "and", os.path.join(a.out_folder, "water_first_upload.png"))


if __name__ == "__main__":
    main()
