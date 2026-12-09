"""
R14, organic molecules: the numbers behind the two graphs. See experiments/R14/card.md.

Reads the true paths written by `eval/vib_run_organic.py truth` (every 1 fs, from 60 fs before each of R04's
126 starts to 260 fs after it) and the files written by `eval/vib_run_organic.py model` (one per published
model), and writes one JSON file with the same layout as eval/vib_analyse_water.py, so that eval/vib_plots.py
draws both.

What differs from water:
  - Bonds are found per molecule (pairs whose mean true distance is below 1.3 x the sum of their covalent
    radii, the rule of eval/breakdown_organic.py); angles are all pairs of bonds that share an atom. A kind is
    named by its elements: C-H, C-C, N-H, ..., H-C-H, C-C-H, ...
  - A kind is analysed only if its main cycle time is at most --max_cycle_fs (default 40 fs) and it has at
    least --min_coordinates coordinates. Slower kinds (skeleton bending, twisting) would need a longer true
    path than was computed; they are listed in the file as not analysed.
  - The local mean is taken over 4 cycle times, but never over more than 120 fs (the true path starts 60 fs
    before the start, so the window stays centred at every time that is used).
  - Masses are ASE's standard masses, with which the organic data were made.
  - How well an average is known is taken from the spread across molecules (the three starts of one
    molecule are not independent of each other).
  - The control of graph 2 (see eval/vib_analyse_water.py) is the true path of another start of the SAME
    molecule, measured as if it were the model.

  python eval/vib_analyse_organic.py --truth results/eval/r14/organic_truth.npz \
      --models results/eval/r14/organic_1fs.npz results/eval/r14/organic_4fs.npz --out results/eval/r14/organic.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval import vibrations as vb  # noqa: E402
from eval.vib_analyse_water import PERIOD_BAND, UNIT, WINDOW_CYCLES, clean_json, nums, reduce_one_step, reduce_rollout  # noqa: E402

MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}          # ASE standard masses (amu), as eval/breakdown_organic.py
MAX_WINDOW_FS = 120.0


def prepare_truth(times, Tq, Tp, numbers, mass_table, max_cycle_fs, min_coordinates, log=print):
    """times [T] (fs, 1 fs apart, 0 = the start); Tq, Tp [T, S, nmax, 3]; numbers [S, nmax] (0 = no atom).
    Returns (per start: dict with bonds, angles, names, masses, X, V, L, period, clean) and the kinds."""
    dt = float(times[1] - times[0])
    S = numbers.shape[0]
    mols = []
    for s in range(S):
        n = int((numbers[s] > 0).sum())
        z = numbers[s, :n]
        q, p = Tq[:, s, :n], Tp[:, s, :n]
        assert np.isfinite(q).all() and np.isfinite(p).all(), f"start {s}: the true path has values that are not numbers"
        m = np.array([mass_table[int(v)] for v in z])
        bonds = vb.find_bonds(q, z)
        angles = vb.find_angles(bonds, n)
        names = np.array(vb.kinds(z, bonds, angles))
        X = vb.values(q, bonds, angles); V = vb.rates(q, p, m, bonds, angles)
        mols.append({"n": n, "numbers": z, "masses": m, "bonds": bonds, "angles": angles, "names": names, "is_bond": np.arange(len(names)) < len(bonds),
                     "X": X, "V": V, "L": np.tile(X.mean(0), (X.shape[0], 1)), "period": np.full(len(names), np.nan), "clean": np.zeros(len(names))})
    kind = {}
    all_names = sorted({n for mo in mols for n in mo["names"].tolist()})
    for kd in all_names:
        series = [mo["X"][:, mo["names"] == kd] for mo in mols if (mo["names"] == kd).any()]
        count = int(sum(x.shape[1] for x in series))
        Tk = vb.main_period(series, dt)
        analysed = bool(Tk <= max_cycle_fs and count >= min_coordinates)
        first = next(mo for mo in mols if (mo["names"] == kd).any())
        unit = UNIT["bond" if first["is_bond"][np.where(first["names"] == kd)[0][0]] else "angle"]
        kind[kd] = {"cycle_time_fs": Tk, "mean": float(np.concatenate([x.ravel() for x in series]).mean()), "unit": unit, "coordinates": count,
                    "analysed": analysed, "window_fs": float(min(WINDOW_CYCLES * Tk, MAX_WINDOW_FS))}
        if not analysed:
            continue
        for mo in mols:
            sel = np.where(mo["names"] == kd)[0]
            if len(sel) == 0:
                continue
            mo["L"][:, sel] = vb.local_mean(mo["X"][:, sel], dt, kind[kd]["window_fs"])
            _, mo["period"][sel], mo["clean"][sel] = vb.mean_and_period(mo["X"][:, sel] - mo["L"][:, sel], dt, PERIOD_BAND[0] * Tk, PERIOD_BAND[1] * Tk, pad=4)
        log(f"{kd}: main cycle time {Tk:.2f} fs, overall mean {kind[kd]['mean']:.4f} {unit}, {count} coordinates")
    skipped = {k: v for k, v in kind.items() if not v["analysed"]}
    if skipped:
        log("not analysed (cycle time above the limit, or too few): " + ", ".join(f"{k} ({v['cycle_time_fs']:.0f} fs, {v['coordinates']})" for k, v in skipped.items()))
    return mols, kind, dt


def one_step_arrays(mols, kind, times, mf, dt, group_of_start):
    """Per kind: flat arrays over (time, start, coordinate) of the one-step quantities, with the clean share and the
    group (molecule) of every value."""
    i0 = int(np.argmin(np.abs(times)))
    step = float(mf["step_fs"]); per = int(round(step / dt))
    T = len(times)
    keys = ("pos0", "err", "err_swing", "err_along", "err_time", "err_line", "err_own", "err_kind", "moved", "swing_true", "clean", "group")
    acc = {kd: {k: [] for k in keys} for kd, v in kind.items() if v["analysed"]}
    S = int(mf["starts"])
    hmax = int(round(0.5 * max(v["window_fs"] for v in kind.values() if v["analysed"]) / dt))
    used = []
    for ti, t in enumerate(np.asarray(mf["one_times_fs"], float)):
        f0 = i0 + int(round(t / dt)); f1 = f0 + per
        if f0 - hmax < 0 or f1 + hmax > T - 1:
            continue
        used.append(float(t))
        for s in range(S):
            mo = mols[s]; n = mo["n"]
            x0, v0, m0 = mo["X"][f0], mo["V"][f0], mo["L"][f0]
            xt, vt, m1 = mo["X"][f1], mo["V"][f1], mo["L"][f1]
            qm, pm = mf["one_q"][ti, s, :n], mf["one_p"][ti, s, :n]
            xm = vb.values(qm, mo["bonds"], mo["angles"]); vm = vb.rates(qm, pm, mo["masses"], mo["bonds"], mo["angles"])
            Tc = mo["period"]
            sw_t = vb.swing_size(xt, vt, m1, Tc)
            q0, p0 = mo["q_of"](f0)
            line = vb.values(vb.straight_line(q0, p0, mo["masses"], step), mo["bonds"], mo["angles"]) - xt
            vals = {"pos0": vb.cycle_position(x0, v0, m0, Tc), "err": xm - xt, "swing_true": sw_t, "err_swing": vb.swing_size(xm, vm, m1, Tc) - sw_t,
                    "err_along": vb.swing_change_along(xm, vm, xt, vt, m1, Tc),
                    "err_time": vb.cycle_difference(vb.cycle_position(xm, vm, m1, Tc), vb.cycle_position(xt, vt, m1, Tc)) * Tc,
                    "err_line": line, "err_own": vb.spring(x0, v0, m0, Tc, step)[0] - xt, "err_kind": vb.spring(x0, v0, mo["kind_mean"], mo["kind_cycle"], step)[0] - xt,
                    "moved": xt - x0, "clean": mo["clean"], "group": np.full(len(Tc), group_of_start[s])}
            for kd in acc:
                sel = mo["names"] == kd
                if sel.any():
                    for kk in keys:
                        acc[kd][kk].append(vals[kk][sel])
    return {kd: {kk: np.concatenate(v) for kk, v in a.items()} for kd, a in acc.items() if a["pos0"]}, used


def graph1(mols, kind, times, mf, dt, min_clean, rng, group_of_start, sample=2500):
    flat_all, used = one_step_arrays(mols, kind, times, mf, dt, group_of_start)
    step = float(mf["step_fs"])
    out = {}
    for kd, f in flat_all.items():
        keep = f["clean"] >= min_clean
        if int((keep & np.isfinite(f["err"])).sum()) < 50:
            continue
        flat = {kk: v[keep] for kk, v in f.items() if kk not in ("clean", "group")}
        out[kd] = reduce_one_step(flat, f["group"][keep], kind[kd], step, rng, sample)
        out[kd]["samples_before_the_clean_rule"] = int(len(keep))
    return out, used


def graph2(mols, kind, times, mf, dt, min_clean, rng, n_examples=3):
    """The rollout numbers of one model file (or of the control). A start whose rollout holds no numbers at all
    (the control has none for a molecule with a single start) is left out."""
    i0 = int(np.argmin(np.abs(times)))
    step = float(mf["step_fs"]); per = int(round(step / dt))
    S = int(mf["starts"])
    q_all = np.asarray(mf["roll_dq"], float) + np.asarray(mf["roll_q0"], float)[None]      # [n + 1, S, nmax, 3]
    p_all = np.asarray(mf["roll_p"], float)
    n1 = q_all.shape[0]
    frames = i0 + per * np.arange(n1)
    hmax = int(round(0.5 * max(v["window_fs"] for v in kind.values() if v["analysed"]) / dt))
    assert frames[0] - hmax >= 0 and frames[-1] + hmax <= len(times) - 1, "a rollout reaches a time where the local mean of the truth is not centred"
    time_fs = step * np.arange(n1)
    keys = ("sw_m", "sw_t", "d", "e", "T", "own_m", "own_t")
    per_kind = {kd: {**{kk: [] for kk in keys}, "where": []} for kd, v in kind.items() if v["analysed"]}
    own_for = {kd: step <= 0.25 * kind[kd]["cycle_time_fs"] for kd in per_kind}
    cache = {}
    start_gap = 0.0
    for s in range(S):
        mo = mols[s]; n = mo["n"]
        if not np.isfinite(q_all[0, s, :n]).all():
            continue
        xm = vb.values(q_all[:, s, :n], mo["bonds"], mo["angles"]); vm = vb.rates(q_all[:, s, :n], p_all[:, s, :n], mo["masses"], mo["bonds"], mo["angles"])
        xt, vt, mt = mo["X"][frames], mo["V"][frames], mo["L"][frames]
        Tc = np.broadcast_to(mo["period"][None], xm.shape)
        sw_m, sw_t = vb.swing_size(xm, vm, mt, Tc), vb.swing_size(xt, vt, mt, Tc)
        d = vb.cycle_difference(vb.cycle_position(xm, vm, mt, Tc), vb.cycle_position(xt, vt, mt, Tc))
        start_gap = max(start_gap, float(np.abs(xm[0] - xt[0]).max()))
        cache[s] = xm
        for kd, g in per_kind.items():
            sel = np.where((mo["names"] == kd) & (mo["clean"] >= min_clean))[0]
            if len(sel) == 0:
                continue
            g["sw_m"].append(sw_m[:, sel]); g["sw_t"].append(sw_t[:, sel]); g["d"].append(d[:, sel]); g["e"].append((xm - xt)[:, sel]); g["T"].append(Tc[:, sel])
            if own_for[kd]:
                window = WINDOW_CYCLES * kind[kd]["cycle_time_fs"]
                g["own_m"].append(vb.swing_size(xm[:, sel], vm[:, sel], vb.local_mean(xm[:, sel], step, window), Tc[:, sel]))
                g["own_t"].append(vb.swing_size(xt[:, sel], vt[:, sel], vb.local_mean(xt[:, sel], step, window), Tc[:, sel]))
            g["where"].extend((s, int(c)) for c in sel)
    out = {}
    for kd, g in per_kind.items():
        if not g["where"]:
            continue
        a_m, a_t, d, e, Tc = (np.concatenate(g[kk], 1) for kk in ("sw_m", "sw_t", "d", "e", "T"))
        a_own = np.concatenate(g["own_m"], 1) if own_for[kd] else None
        a_own_t = np.concatenate(g["own_t"], 1) if own_for[kd] else None
        r = reduce_rollout(time_fs, kind[kd]["unit"], a_m, a_t, d, e, Tc, a_own, a_own_t, 0.5 * WINDOW_CYCLES * kind[kd]["cycle_time_fs"] if own_for[kd] else None)
        r["coordinates"] = int(sum(int((mo["names"] == kd).sum()) for mo in mols[:S]))
        examples = []
        for j in (rng.choice(len(g["where"]), min(n_examples, len(g["where"])), replace=False) if n_examples else []):
            s, c = g["where"][j]
            mo = mols[s]
            f_end = frames[-1]
            t_fine = dt * np.arange(f_end - i0 + 1)
            x0, v0 = mo["X"][i0, c], mo["V"][i0, c]
            examples.append({
                "start": int(s), "coordinate": int(c), "cycle_time_fs": float(mo["period"][c]), "clean_share": float(mo["clean"][c]),
                "local_mean_at_start": float(mo["L"][i0, c]),
                "true_time_fs": nums(t_fine), "true_value": nums(mo["X"][i0:f_end + 1, c], 7),
                "model_time_fs": nums(time_fs), "model_value": nums(cache[s][:, c], 7),
                "own_spring_value": nums(vb.spring(x0, v0, mo["L"][i0, c], mo["period"][c], t_fine)[0], 7),
                "kind_spring_value": nums(vb.spring(x0, v0, kind[kd]["mean"], kind[kd]["cycle_time_fs"], t_fine)[0], 7),
            })
        r["examples"] = examples
        out[kd] = r
    return out, start_gap


def unrelated_truth(times, Tq, Tp, numbers, mf, dt, group_of_start):
    """For the control of graph 2: a stand-in for a model file in which the "rollout" of every start is the TRUE path
    of ANOTHER start of the same molecule (the next one, in a ring), at the same times after its own start. Its motion
    is exactly right and has no relation to the truth it is compared with. A molecule with a single start gets none."""
    i0 = int(np.argmin(np.abs(times)))
    step = float(mf["step_fs"]); per = int(round(step / dt))
    S = int(mf["starts"]); n1 = np.asarray(mf["roll_dq"]).shape[0]
    frames = i0 + per * np.arange(n1)
    qc = np.full((n1, S) + Tq.shape[2:], np.nan); pc = np.full_like(qc, np.nan)
    for g in np.unique(group_of_start[:S]):
        idx = np.where(group_of_start[:S] == g)[0]
        if len(idx) < 2:
            continue
        for a, b in zip(idx, np.roll(idx, -1)):
            assert (numbers[a] == numbers[b]).all(), "two starts of one molecule do not have the same atoms in the same order"
            qc[:, a], pc[:, a] = Tq[frames, b], Tp[frames, b]
    return {"step_fs": mf["step_fs"], "starts": S, "roll_q0": qc[0], "roll_dq": qc - qc[0][None], "roll_p": pc}


def peaks_check(mols, kind, times, dt, min_clean, rng, n=400):
    i0 = int(np.argmin(np.abs(times)))
    T = len(times)
    diffs = []
    for _ in range(n):
        mo = mols[int(rng.integers(len(mols)))]
        c = int(rng.integers(len(mo["names"])))
        kd = mo["names"][c]
        if not kind[kd]["analysed"] or mo["clean"][c] < min_clean:
            continue
        f = int(rng.integers(i0, T - int(round(60.0 / dt))))
        a = vb.cycle_position(mo["X"][f, c], mo["V"][f, c], mo["L"][f, c], mo["period"][c])
        b = vb.cycle_position_from_peaks(mo["X"][:, c] - mo["L"][:, c], dt, f)
        if np.isfinite(b):
            diffs.append(abs(float(vb.cycle_difference(a, b))))
    d = np.array(diffs)
    if len(d) == 0:
        return {"samples": 0, "median_difference_cycles": None, "share_within_a_tenth_of_a_cycle": None}
    return {"samples": int(len(d)), "median_difference_cycles": float(np.median(d)), "share_within_a_tenth_of_a_cycle": float((d < 0.1).mean())}


def analyse(times, Tq, Tp, numbers, model_files, min_clean=0.5, seed=0, max_cycle_fs=40.0, min_coordinates=30, mass_table=None, molecule=None, log=print):
    """molecule [S]: a label per start saying which molecule it is (starts of one molecule form one group for the
    uncertainties and are used for each other's control). Without it every start is its own group."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    S_all = numbers.shape[0]
    labels = np.arange(S_all) if molecule is None else np.unique(np.asarray(molecule).astype(str), return_inverse=True)[1]
    mols, kind, dt = prepare_truth(times, Tq, Tp, numbers, mass_table or MASS, max_cycle_fs, min_coordinates, log)
    for s, mo in enumerate(mols):
        mo["q_of"] = (lambda f, s=s, n=mo["n"]: (Tq[f, s, :n], Tp[f, s, :n]))       # the true state at a frame, for the straight-line predictor
        mo["kind_mean"] = np.array([kind[k]["mean"] for k in mo["names"]]); mo["kind_cycle"] = np.array([kind[k]["cycle_time_fs"] for k in mo["names"]])
    log(f"truth prepared in {time.time() - t0:.0f} s")
    res = {"system": "organic", "starts": int(S_all), "molecules": int(len(np.unique(labels))), "spacing_fs": dt, "minimum_clean_share": min_clean,
           "local_mean_window_cycles": WINDOW_CYCLES, "longest_window_fs": MAX_WINDOW_FS, "kinds": {}, "kinds_not_analysed": {}, "models": {},
           "rollout_control_is": ("the true path of another start of the same molecule, measured as if it were the model: a motion with nothing wrong "
                                  "with it and no relation to the truth at the compared time")}
    for kd, info in kind.items():
        if not info["analysed"]:
            res["kinds_not_analysed"][kd] = {"cycle_time_fs": info["cycle_time_fs"], "coordinates": info["coordinates"], "unit": info["unit"]}
            continue
        per = np.concatenate([mo["period"][mo["names"] == kd] for mo in mols]); cl = np.concatenate([mo["clean"][mo["names"] == kd] for mo in mols])
        ok = cl >= min_clean
        res["kinds"][kd] = {"cycle_time_fs": info["cycle_time_fs"], "mean": info["mean"], "unit": info["unit"], "coordinates": info["coordinates"],
                            "own_cycle_time_fs_tenth_median_nine_tenths": nums(np.percentile(per[ok], [10, 50, 90]), 4) if ok.any() else None,
                            "clean_share_tenth_median_nine_tenths": nums(np.percentile(cl, [10, 50, 90]), 3),
                            "share_of_coordinates_kept": float(ok.mean())}
    res["check_position_from_peaks"] = peaks_check(mols, kind, times, dt, min_clean, rng)
    log(f"check, position in the cycle from the state against from the peaks of the true path: {res['check_position_from_peaks']}")
    for label, mf in model_files.items():
        g1, used = graph1(mols, kind, times, mf, dt, min_clean, rng, labels)
        g2, gap = graph2(mols, kind, times, mf, dt, min_clean, rng)
        control, _ = graph2(mols, kind, times, unrelated_truth(times, Tq, Tp, numbers, mf, dt, labels), dt, min_clean, rng, n_examples=0)
        for v in control.values():
            v.pop("examples", None)
        res["models"][label] = {"step_fs": float(mf["step_fs"]), "momentum_as_difference": None, "one_step_times_used_fs": used,
                                "one_step": g1, "rollout": g2, "rollout_control": control, "rollout_start_differs_from_truth_by": gap}
        for kd in g1:
            w = g1[kd]["swing_change_along"]["waves_by_group"]; rm = g1[kd]["root_mean_square"]
            fmt = lambda a, b: "no value" if w[a] is None else f"{w[a]:.3g} +- {w[b]:.2g}"          # noqa: E731
            log(f"{label}, {kd}: value error {rm['model']:.3g} {g1[kd]['unit']} (straight line {rm['straight_line']:.3g}, own spring {rm['own_spring']:.3g}, "
                f"kind spring {rm['kind_spring']:.3g}; change during the step {rm['change_during_the_step']:.3g}); change of swing size along the swing: "
                f"average {fmt('average', 'average_uncertainty')}, once per cycle {fmt('once', 'once_uncertainty')}, twice per cycle {fmt('twice', 'twice_uncertainty')}")
    # only kinds that every model has in both graphs, so that the pictures line up
    common = set(res["kinds"])
    for m in res["models"].values():
        common &= set(m["one_step"]) & set(m["rollout"])
    res["kinds_with_too_few_clean_coordinates"] = sorted(set(res["kinds"]) - common)
    res["kinds"] = {kk: v for kk, v in res["kinds"].items() if kk in common}
    for m in res["models"].values():
        for part in ("one_step", "rollout", "rollout_control"):
            m[part] = {kk: v for kk, v in m[part].items() if kk in common}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--min_clean", type=float, default=0.5)
    ap.add_argument("--max_cycle_fs", type=float, default=40.0)
    ap.add_argument("--min_coordinates", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with np.load(args.truth, allow_pickle=False) as f:
        z = {kk: f[kk] for kk in f.files}
    files = {}
    for path in args.models:
        with np.load(path, allow_pickle=False) as f:
            d = {kk: f[kk] for kk in f.files}
        files[f"{float(d['step_fs']):g}fs"] = d
    S = min(int(d["starts"]) for d in files.values())
    assert all(int(d["starts"]) == S for d in files.values()), "the model files are not on the same starts"
    res = analyse(z["times_fs"], z["q"][:, :S], z["p"][:, :S], z["numbers"][:S], files, args.min_clean, args.seed, args.max_cycle_fs, args.min_coordinates,
                  molecule=z["molecule"][:S])
    res["truth_checks"] = json.loads(str(z["checks"]))
    res["model_checks"] = {label: json.loads(str(d["checks"])) for label, d in files.items()}
    res["model_files"] = {label: json.loads(str(d["model"])) for label, d in files.items()}
    res["tested_on"] = ("R04's 126 starts: 63 states of 21 molecules our own 8 fs model was trained on and 63 states of 21 molecules it never saw; "
                        "the published models were trained by their authors on all 42 molecules")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w") as f:
        json.dump(clean_json(res), f, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
