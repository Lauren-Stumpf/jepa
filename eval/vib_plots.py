"""
R14: pictures from the JSON files written by eval/vib_analyse_water.py and eval/vib_analyse_organic.py.
See experiments/R14/card.md. Needs only numpy and matplotlib; runs anywhere.

  python eval/vib_plots.py results/eval/r14/water.json --out_dir results/eval/r14/figures

Pictures (one set per model in the file):
  g1_<system>_<model>.png           graph 1: the error of one model step against where the coordinate was in
                                    its cycle when the step started. Rows: value, swing size, timing.
  g2_<system>_<model>_examples.png  graph 2: single coordinates through a rollout: true path, the model's dots,
                                    and two perfect springs started from the true start state.
  g2_<system>_<model>_summary.png   graph 2 for all coordinates: average swing size of model and truth against
                                    time, and the share of coordinates more than a quarter of a cycle out.
  baselines_<system>.png            one-step value error of each model against three predictors that need no network.
"""

import argparse
import json
import os

import numpy as np

TRUTH, MODEL, SPRING, SPRING2, POINT = "#444441", "#D85A30", "#534AB7", "#AFA9EC", "#B4B2A9"
SIZES = (9, 8, 7)            # titles and axis labels, legend and notes, tick labels (points)
PAGE_W = 7.2                 # inches: a full page width


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": SIZES[0], "axes.titlesize": SIZES[0], "axes.labelsize": SIZES[0], "legend.fontsize": SIZES[1],
        "xtick.labelsize": SIZES[2], "ytick.labelsize": SIZES[2], "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "legend.frameon": False, "xtick.direction": "out",
        "ytick.direction": "out", "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4})
    return plt


def arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def is_bond(kind):
    return kind.count("-") == 1


def scale_and_unit(kind):
    """Bond lengths are shown in thousandths of an Angstrom, angles in degrees."""
    return (1000.0, "thousandths of an Å") if is_bond(kind) else (1.0, "degrees")


def cycle_ticks(ax, kind):
    ends = ("longest", "shortest") if is_bond(kind) else ("widest", "narrowest")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([ends[0], "", ends[1], "", ends[0]])


def kind_title(kind, info, step_fs):
    what = "bond length" if is_bond(kind) else "angle"
    c = info["cycle_time_fs"]
    return f"{kind} {what}\none cycle {c:.1f} fs; one step of {step_fs:g} fs = {step_fs / c:.2f} of a cycle"


def choose_kinds(res, model, limit=3):
    """The kinds to draw: those with the most one-step samples, bonds first."""
    g = res["models"][model]["one_step"]
    ks = sorted(g, key=lambda k: (not is_bond(k), -g[k]["samples"]))
    bonds = [k for k in ks if is_bond(k)][:limit]
    angles = [k for k in ks if not is_bond(k)][:max(1, limit - 1)]
    return bonds + angles


# ---------------------------------------------------------------- graph 1
def graph1(res, model, kinds=None):
    plt = style()
    m = res["models"][model]
    kinds = kinds or choose_kinds(res, model)
    # The swing row shows the plain difference of swing sizes (main line) and, as a second line, the part of the error
    # along the swing, which is never above it: random error raises the first, a timing error lowers the second.
    has_along = all("swing_change_along" in m["one_step"][k] for k in kinds)
    rows = (("value_error", "Model minus truth:\nvalue", True), ("swing_error", "Model minus truth:\nswing size", True),
            ("timing_error_fs", "Model ahead (+) or behind (−)\nin its cycle (fs)", False))
    fig, axes = plt.subplots(len(rows), len(kinds), figsize=(PAGE_W, 1.9 * len(rows) + 0.5), squeeze=False, sharex="col")
    for j, kd in enumerate(kinds):
        g = m["one_step"][kd]
        sc, unit = scale_and_unit(kd)
        for i, (key, label, scaled) in enumerate(rows):
            ax = axes[i, j]
            f = sc if scaled else 1.0
            b = g[key]["binned"]
            x = arr(b["centre"])
            mean = arr(b["mean"]) * f
            px, py = arr(g["points"]["position"]), arr(g["points"][key]) * f
            lo, hi = arr(b["quarter"]) * f, arr(b["three_quarters"]) * f
            ax.scatter(px, py, s=2, color=POINT, alpha=0.35, linewidths=0, rasterized=True, zorder=1)
            ax.fill_between(x, lo, hi, color=MODEL, alpha=0.18, linewidth=0, zorder=2)
            if g[key].get("binned_mean_uncertainty") is not None:
                u = 2.0 * arr(g[key]["binned_mean_uncertainty"]) * f
                ax.fill_between(x, mean - u, mean + u, color=MODEL, alpha=0.55, linewidth=0, zorder=3)
            ax.plot(x, mean, color=MODEL, marker="o", markersize=2.2, linewidth=1.0, zorder=4)
            if key == "swing_error" and has_along:
                ax.plot(x, arr(g["swing_change_along"]["binned"]["mean"]) * f, color=SPRING, linewidth=1.0, linestyle=(0, (3, 2)), zorder=5)
            ax.axhline(0.0, color=TRUTH, linewidth=0.6, linestyle=(0, (4, 3)), zorder=0)
            # limits from the middle half of the points, so that a few far points do not flatten the picture
            extra = arr(g["swing_change_along"]["binned"]["mean"]) * f if (key == "swing_error" and has_along) else np.array([])
            span = np.nanmax(np.abs(np.concatenate([lo, hi, mean, 1.15 * extra / 2.6])))          # the second line stays inside the panel
            if np.isfinite(span) and span > 0:
                ax.set_ylim(-2.6 * span, 2.6 * span)
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(kind_title(kd, res["kinds"][kd], m["step_fs"]))
            if scaled:
                ax.text(0.99, 0.97, unit, transform=ax.transAxes, ha="right", va="top", fontsize=SIZES[1], color=TRUTH)
            if i == len(rows) - 1:
                cycle_ticks(ax, kd)
                ax.set_xlabel("Where it was in its cycle when the step started")
    handles = [plt.Line2D([], [], color=MODEL, marker="o", markersize=2.2, linewidth=1.0, label="average"),
               plt.Rectangle((0, 0), 1, 1, color=MODEL, alpha=0.55, linewidth=0, label="how well the average is known (2 standard errors)"),
               plt.Rectangle((0, 0), 1, 1, color=MODEL, alpha=0.18, linewidth=0, label="middle half of the points"),
               plt.Line2D([], [], color=POINT, marker="o", markersize=2.5, linestyle="", label="one coordinate, one step")]
    if has_along:
        handles.append(plt.Line2D([], [], color=SPRING, linewidth=1.0, linestyle=(0, (3, 2)),
                                  label="middle row: part of the error along the swing\n(a timing error alone lowers it)"))
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    return fig


# ---------------------------------------------------------------- graph 2: single coordinates
def graph2_examples(res, model, kinds=None, cycles_shown=6.0):
    """Single coordinates through a rollout. The model's dots are joined by a line only where there are at least
    four dots per cycle; with fewer, a line through the dots would draw a slow movement that is not there."""
    plt = style()
    m = res["models"][model]
    kinds = kinds or choose_kinds(res, model)
    n_ex = max(len(m["rollout"][k]["examples"]) for k in kinds)
    fig, axes = plt.subplots(len(kinds), n_ex, figsize=(PAGE_W, 1.75 * len(kinds) + 1.0), squeeze=False)
    any_unjoined = False
    for i, kd in enumerate(kinds):
        cycle = res["kinds"][kd]["cycle_time_fs"]
        join = m["step_fs"] <= 0.25 * cycle
        any_unjoined |= not join
        show = cycles_shown * cycle
        for j in range(n_ex):
            ax = axes[i, j]
            ex = m["rollout"][kd]["examples"]
            if j >= len(ex):
                ax.axis("off")
                continue
            e = ex[j]
            tt, tv = arr(e["true_time_fs"]), arr(e["true_value"])
            mt, mv = arr(e["model_time_fs"]), arr(e["model_value"])
            show_j = min(show, tt[-1])
            a, b = tt <= show_j, mt <= show_j
            ax.plot(tt[a], arr(e["kind_spring_value"])[a], color=SPRING2, linewidth=1.0, linestyle=(0, (1, 1.5)), zorder=1)
            ax.plot(tt[a], arr(e["own_spring_value"])[a], color=SPRING, linewidth=1.0, linestyle=(0, (4, 2)), zorder=2)
            ax.plot(tt[a], tv[a], color=TRUTH, linewidth=1.6, zorder=3)
            ax.plot(mt[b], mv[b], color=MODEL, linewidth=0.7 if join else 0.0, marker="o", markersize=3.2, zorder=4)
            ax.margins(x=0.02, y=0.08)
            if j == 0:
                ax.set_ylabel(f"{kd}\n({'Å' if is_bond(kd) else 'degrees'})")
            if i == len(kinds) - 1:
                ax.set_xlabel("Time since the start (fs)")
    handles = [plt.Line2D([], [], color=TRUTH, linewidth=1.6, label="truth"),
               plt.Line2D([], [], color=MODEL, linewidth=0.7, marker="o", markersize=3.2,
                          label=f"model, one dot per {m['step_fs']:g} fs step" + (" (dots not joined where fewer than 4 per cycle)" if any_unjoined else "")),
               plt.Line2D([], [], color=SPRING, linewidth=1.0, linestyle=(0, (4, 2)), label="perfect spring: this coordinate's own resting value and cycle time"),
               plt.Line2D([], [], color=SPRING2, linewidth=1.0, linestyle=(0, (1, 1.5)), label="perfect spring: one resting value and cycle time for the whole kind")]
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.02))
    return fig


# ---------------------------------------------------------------- graph 2: all coordinates
def graph2_summary(res, model, kinds=None):
    """Top row: average swing size against time. "about the true resting value" measures the model's swing from the
    resting value of the TRUE bond at that time; the control line is the true path from another start time measured
    the same way (a motion with nothing wrong with it and no relation to the truth): where the model's line is
    no higher than the control, a rise is produced by the measurement and not by the model. "about its own resting
    value" (only where there are at least four dots per cycle) does not have that problem.
    Bottom row: out of every 100 coordinates, how many are more than a quarter of a cycle out; 50 means no relation."""
    plt = style()
    m = res["models"][model]
    kinds = kinds or choose_kinds(res, model)
    control = m.get("rollout_control", {})
    fig, axes = plt.subplots(2, len(kinds), figsize=(PAGE_W, 5.0), squeeze=False, sharex="col")
    have_own = have_control = False
    for j, kd in enumerate(kinds):
        g = m["rollout"][kd]
        sc, unit = scale_and_unit(kd)
        t = arr(g["time_fs"])
        ax = axes[0, j]
        ax.plot(t, arr(g["swing_true_mean"]) * sc, color=TRUTH, linewidth=1.6)
        if kd in control:
            have_control = True
            ax.plot(arr(control[kd]["time_fs"]), arr(control[kd]["swing_model_mean"]) * sc, color=POINT, linewidth=1.2, linestyle=(0, (4, 2)))
        ax.plot(t, arr(g["swing_model_mean"]) * sc, color=MODEL, marker="o", markersize=2.0, linewidth=0.9)
        own = g.get("own_resting_value")
        if own is not None:
            have_own = True
            ax.plot(t, arr(own["swing_model_mean"]) * sc, color=SPRING, linewidth=1.3)
            ax.plot(t, arr(own["swing_true_mean"]) * sc, color=TRUTH, linewidth=0.9, linestyle=(0, (1, 1.5)))
        ax.set_ylim(bottom=0)
        ax.set_title(f"{kd} {'bond length' if is_bond(kd) else 'angle'}\none cycle {res['kinds'][kd]['cycle_time_fs']:.1f} fs")
        ax.text(0.99, 0.04, unit, transform=ax.transAxes, ha="right", va="bottom", fontsize=SIZES[1], color=TRUTH)
        if j == 0:
            ax.set_ylabel("Average swing size")
        ax = axes[1, j]
        ax.axhline(50.0, color=TRUTH, linewidth=0.6, linestyle=(0, (4, 3)))
        if kd in control:
            ax.plot(arr(control[kd]["time_fs"]), 100.0 * arr(control[kd]["share_more_than_a_quarter_cycle_out"]), color=POINT, linewidth=1.2, linestyle=(0, (4, 2)))
        ax.plot(t, 100.0 * arr(g["share_more_than_a_quarter_cycle_out"]), color=MODEL, marker="o", markersize=2.0, linewidth=0.9)
        ax.set_ylim(0, 100)
        if j == len(kinds) - 1:
            ax.text(0.99, 52.0, "50: no relation to the truth left", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=SIZES[1], color=TRUTH)
        if j == 0:
            ax.set_ylabel("Per 100: more than a\nquarter of a cycle out")
        ax.set_xlabel("Time since the start (fs)")
    handles = [plt.Line2D([], [], color=TRUTH, linewidth=1.6, label="truth"),
               plt.Line2D([], [], color=MODEL, marker="o", markersize=2.0, linewidth=0.9, label="model (swing about the true resting value)")]
    if have_control:
        handles.append(plt.Line2D([], [], color=POINT, linewidth=1.2, linestyle=(0, (4, 2)), label="control: the true path from another start time, measured the same way"))
    if have_own:
        handles.append(plt.Line2D([], [], color=SPRING, linewidth=1.3, label="model, swing about its own resting value"))
        handles.append(plt.Line2D([], [], color=TRUTH, linewidth=0.9, linestyle=(0, (1, 1.5)), label="truth, swing about its own resting value (same method)"))
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.04 * len(handles), 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.02))
    return fig


# ---------------------------------------------------------------- one-step error against predictors with no network
def baselines(res, kinds=None):
    plt = style()
    models = sorted(res["models"], key=lambda k: res["models"][k]["step_fs"])
    kinds = kinds or choose_kinds(res, models[0])
    rows = (("change_during_the_step", "change during the step (do nothing)", TRUTH, "s"), ("straight_line", "atoms keep their velocity", POINT, "D"),
            ("kind_spring", "perfect spring: one resting value and cycle time for the whole kind", SPRING2, "^"),
            ("own_spring", "perfect spring: the coordinate's own resting value and cycle time", SPRING, "v"),
            ("model", "model", MODEL, "o"))
    fig, axes = plt.subplots(1, len(kinds), figsize=(PAGE_W, 0.5 + 0.42 * len(models) * 1.6 + 1.6), squeeze=False, sharey=True)
    for j, kd in enumerate(kinds):
        ax = axes[0, j]
        sc, unit = scale_and_unit(kd)
        for i, mo in enumerate(models):
            rm = res["models"][mo]["one_step"][kd]["root_mean_square"]
            for key, label, color, marker in rows:
                ax.plot([rm[key] * sc], [i], marker=marker, color=color, markersize=5.5, linestyle="", label=label if (i == 0 and j == 0) else None,
                        markeredgecolor="white", markeredgewidth=0.4, zorder=3 if key == "model" else 2)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))      # 0.1, 1, 10 instead of powers of ten
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([f"{res['models'][mo]['step_fs']:g} fs step" for mo in models])
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.set_title(f"{kd} {'bond length' if is_bond(kd) else 'angle'}")
        ax.set_xlabel(f"Typical error after one step ({unit})")
        ax.grid(axis="x", color="#D3D1C7", linewidth=0.4, zorder=0)
    fig.tight_layout(rect=(0, 0.30, 1, 1))
    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    return fig


def make_all(res, out_dir, log=print):
    """Draw and save every picture. Returns {file name: figure}."""
    os.makedirs(out_dir, exist_ok=True)
    system = res["system"]
    figs = {}
    for model in sorted(res["models"], key=lambda k: res["models"][k]["step_fs"]):
        figs[f"g1_{system}_{model}.png"] = graph1(res, model)
        figs[f"g2_{system}_{model}_examples.png"] = graph2_examples(res, model)
        figs[f"g2_{system}_{model}_summary.png"] = graph2_summary(res, model)
    figs[f"baselines_{system}.png"] = baselines(res)
    for name, fig in figs.items():
        fig.savefig(os.path.join(out_dir, name))
        log("wrote", os.path.join(out_dir, name))
    return figs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_file")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    make_all(json.load(open(args.json_file)), args.out_dir)


if __name__ == "__main__":
    main()
