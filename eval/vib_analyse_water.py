"""
R14, water: the numbers behind the two graphs. See experiments/R14/card.md.

Reads (a) the 28 stored water test runs, which are the truth every 0.25 fs, and (b) the files written
by eval/vib_run_water.py, one per model. Needs no model and no graphics card. Writes one JSON file
that eval/vib_plots.py turns into pictures.

Coordinates: every O-H bond length (128 per run) and every H-O-H angle (64 per run).

From the truth alone, for every coordinate:
  - the kind's main cycle time (peak of the spectrum averaged over all coordinates of the kind);
  - the coordinate's local mean at every time: its average over the 4 cycle times around that time,
    so that a slow drift of the resting value does not count as part of the swing;
  - the coordinate's own cycle time and "clean share" (eval/vibrations.py). Coordinates with a clean
    share below --min_clean are left out of the graphs and counted.

Graph 1 (one model step). For every single step saved by vib_run_water.py and every coordinate:
  where the coordinate was in its cycle when the step started (from the TRUE start state), and, at
  the end of the step, the model's value minus the true value, the model's swing size minus the
  true swing size, and how far ahead (+) or behind (-) of the truth the model is in the cycle
  (in fs). These are averaged in 24 parts of the cycle. The same value error is computed for three
  predictors that need no network: atoms keep their velocity (straight line); a perfect spring with
  the coordinate's own local mean and cycle time ("own spring": it uses knowledge of that bond's
  true path, so it is an upper limit for a spring); a perfect spring with the kind's overall mean
  and cycle time ("kind spring": the same numbers for every bond, known in advance).

Graph 2 (rollouts). For every saved rollout step and coordinate: value, swing size and position in
  the cycle of the model's state and of the true state at the same time. Per kind and time: the
  average swing size of model and truth, the timing error, the share of coordinates that are more
  than a quarter of a cycle out, and the value error. A few single coordinates (chosen by a fixed
  random seed among the clean ones, not by looking) are saved in full for plotting: true path every
  0.25 fs, the model's dots, and the two springs started from the true start state.

  python eval/vib_analyse_water.py --models results/eval/r14/water_1fs.npz results/eval/r14/water_4fs.npz \
      results/eval/r14/water_16fs.npz --out results/eval/r14/water.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import vibrations as vb  # noqa: E402

DT_FS = 0.25
UNIT = {"bond": "A", "angle": "degrees"}
WINDOW_CYCLES = 4.0          # the local mean is taken over this many cycle times
N_BINS = 24
PERIOD_BAND = (0.7, 1.4)     # a coordinate's own cycle time is searched within this range of its kind's


def frame_of(t_fs, dt_fs=DT_FS):
    f = t_fs / dt_fs
    assert abs(f - round(f)) < 1e-6, f"{t_fs} fs is not a multiple of {dt_fs} fs"
    return int(round(f))


def nums(a, digits=6):
    """A list of rounded numbers for the JSON file (values that are not numbers become None)."""
    a = np.asarray(a, float).ravel()
    return [None if not np.isfinite(v) else float(f"{v:.{digits}g}") for v in a]


def prepare_truth(Q, P, numbers, cell, masses, bonds, angles, dt_fs=DT_FS, log=print):
    """Q, P [R, T, N, 3]. Returns a dict: X, V (values and rates [R, T, K]), L (local mean [R, T, K]),
    period, clean [R, K], names [K] (kind of each coordinate), is_bond [K], and per kind: cycle time,
    half window (frames), overall mean."""
    R, T = Q.shape[:2]
    names = np.array(vb.kinds(numbers, bonds, angles))
    K = len(names)
    is_bond = np.arange(K) < len(bonds)
    X = np.empty((R, T, K)); V = np.empty((R, T, K))
    for r in range(R):
        X[r] = vb.values(Q[r], bonds, angles, cell)
        V[r] = vb.rates(Q[r], P[r], masses, bonds, angles, cell)
    L = np.empty_like(X); period = np.empty((R, K)); clean = np.empty((R, K))
    kind = {}
    for kd in dict.fromkeys(names.tolist()):
        sel = np.where(names == kd)[0]
        Tk = vb.main_period([X[r][:, sel] for r in range(R)], dt_fs)
        window = WINDOW_CYCLES * Tk
        for r in range(R):
            L[r][:, sel] = vb.local_mean(X[r][:, sel], dt_fs, window)
            _, period[r, sel], clean[r, sel] = vb.mean_and_period(X[r][:, sel] - L[r][:, sel], dt_fs, PERIOD_BAND[0] * Tk, PERIOD_BAND[1] * Tk, pad=2)
        kind[kd] = {"cycle_time_fs": Tk, "half_window_frames": max(1, int(round(0.5 * window / dt_fs))), "mean": float(X[:, :, sel].mean()),
                    "unit": UNIT["bond" if is_bond[sel[0]] else "angle"], "coordinates": int(R * len(sel))}
        log(f"{kd}: main cycle time {Tk:.2f} fs, overall mean {kind[kd]['mean']:.4f} {kind[kd]['unit']}, {kind[kd]['coordinates']} coordinates")
    return {"X": X, "V": V, "L": L, "period": period, "clean": clean, "names": names, "is_bond": is_bond, "kind": kind}


def peaks_check(tr, dt_fs, rng, n=400):
    """Position in the cycle from the state (used everywhere) against position from the peaks of the true path
    (an independent definition), on random clean coordinates and times away from the ends of the runs."""
    R, T, K = tr["X"].shape
    diffs = []
    for _ in range(n):
        r, c = int(rng.integers(R)), int(rng.integers(K))
        if tr["clean"][r, c] < 0.5:
            continue
        h = tr["kind"][tr["names"][c]]["half_window_frames"]
        f = int(rng.integers(4 * h, T - 4 * h))
        a = vb.cycle_position(tr["X"][r, f, c], tr["V"][r, f, c], tr["L"][r, f, c], tr["period"][r, c])
        lo = f - 4 * h
        b = vb.cycle_position_from_peaks(tr["X"][r, lo:f + 4 * h, c] - tr["L"][r, lo:f + 4 * h, c], dt_fs, f - lo)
        if np.isfinite(b):
            diffs.append(abs(float(vb.cycle_difference(a, b))))
    d = np.array(diffs)
    if len(d) == 0:
        return {"samples": 0, "median_difference_cycles": None, "share_within_a_tenth_of_a_cycle": None}
    return {"samples": int(len(d)), "median_difference_cycles": float(np.median(d)), "share_within_a_tenth_of_a_cycle": float((d < 0.1).mean())}


def graph1(tr, Q, P, masses, bonds, angles, cell, mf, min_clean, rng, dt_fs=DT_FS, sample=2500):
    """The one-step numbers of one model file (a dict of its arrays). Returns {kind: {...}} and the times used."""
    R, T, K = tr["X"].shape
    step = float(mf["step_fs"]); per = frame_of(step, dt_fs)
    hmax = max(k["half_window_frames"] for k in tr["kind"].values())
    acc = {k: [] for k in ("pos0", "err", "err_swing", "err_time", "err_line", "err_own", "err_kind", "moved", "swing_true")}
    used = []
    for ti, t in enumerate(np.asarray(mf["one_times_fs"], float)):
        f0 = frame_of(t, dt_fs); f1 = f0 + per
        if f0 < hmax or f1 > T - 1 - hmax:
            continue                                   # the local mean would not be centred there
        used.append(float(t))
        x0, v0, m0 = tr["X"][:, f0], tr["V"][:, f0], tr["L"][:, f0]                    # [R, K]
        xt, vt, m1 = tr["X"][:, f1], tr["V"][:, f1], tr["L"][:, f1]
        xm = vb.values(mf["one_q"][ti], bonds, angles, cell)
        vm = vb.rates(mf["one_q"][ti], mf["one_p"][ti], masses, bonds, angles, cell)
        Tc = tr["period"]
        acc["pos0"].append(vb.cycle_position(x0, v0, m0, Tc))
        acc["err"].append(xm - xt)
        acc["swing_true"].append(vb.swing_size(xt, vt, m1, Tc))
        acc["err_swing"].append(vb.swing_size(xm, vm, m1, Tc) - acc["swing_true"][-1])
        acc["err_time"].append(vb.cycle_difference(vb.cycle_position(xm, vm, m1, Tc), vb.cycle_position(xt, vt, m1, Tc)) * Tc)
        acc["err_line"].append(vb.values(vb.straight_line(Q[:, f0], P[:, f0], masses, step), bonds, angles, cell) - xt)
        acc["err_own"].append(vb.spring(x0, v0, m0, Tc, step)[0] - xt)
        kmean = np.array([tr["kind"][n]["mean"] for n in tr["names"]]); kT = np.array([tr["kind"][n]["cycle_time_fs"] for n in tr["names"]])
        acc["err_kind"].append(vb.spring(x0, v0, kmean[None], kT[None], step)[0] - xt)
        acc["moved"].append(xt - x0)
    A = {k: np.stack(v) for k, v in acc.items()}                                       # [times, R, K]
    out = {}
    for kd, info in tr["kind"].items():
        sel = np.where(tr["names"] == kd)[0]
        keep = tr["clean"][:, sel] >= min_clean                                         # [R, k]
        g = {k: v[:, :, sel][:, keep] for k, v in A.items()}                            # [times, kept]
        flat = {k: v.ravel() for k, v in g.items()}
        n = len(flat["pos0"])
        pick = rng.choice(n, min(sample, n), replace=False)
        rmsv = lambda a: float(np.sqrt(np.mean(a ** 2)))                               # noqa: E731
        out[kd] = {
            "unit": info["unit"], "samples": int(n), "coordinates_kept": int(keep.sum()), "coordinates": int(keep.size),
            "cycles_per_step": step / info["cycle_time_fs"],
            "value_error": {"binned": vb.binned(flat["pos0"], flat["err"], N_BINS), "waves": vb.first_two_waves(flat["pos0"], flat["err"])},
            "swing_error": {"binned": vb.binned(flat["pos0"], flat["err_swing"], N_BINS), "waves": vb.first_two_waves(flat["pos0"], flat["err_swing"])},
            "timing_error_fs": {"binned": vb.binned(flat["pos0"], flat["err_time"], N_BINS), "waves": vb.first_two_waves(flat["pos0"], flat["err_time"])},
            "typical_true_swing": float(np.median(flat["swing_true"])),
            "root_mean_square": {"model": rmsv(flat["err"]), "straight_line": rmsv(flat["err_line"]), "own_spring": rmsv(flat["err_own"]),
                                 "kind_spring": rmsv(flat["err_kind"]), "change_during_the_step": rmsv(flat["moved"])},
            "points": {"position": nums(flat["pos0"][pick], 4), "value_error": nums(flat["err"][pick], 4),
                       "swing_error": nums(flat["err_swing"][pick], 4), "timing_error_fs": nums(flat["err_time"][pick], 4)},
        }
    return out, used


def graph2(tr, mf, bonds, angles, cell, masses, min_clean, rng, dt_fs=DT_FS, n_examples=3):
    """The rollout numbers of one model file. Returns {kind: {...}}."""
    R, T, K = tr["X"].shape
    step = float(mf["step_fs"]); per = frame_of(step, dt_fs)
    run = np.asarray(mf["roll_run"], int); start = np.asarray(mf["roll_start_fs"], float)
    q = np.asarray(mf["roll_dq"], float) + np.asarray(mf["roll_q0"], float)[None]       # [n + 1, S, N, 3]
    p = np.asarray(mf["roll_p"], float)
    n1, S = q.shape[:2]
    f_start = np.array([frame_of(s, dt_fs) for s in start])
    frames = f_start[None, :] + per * np.arange(n1)[:, None]                             # [n + 1, S]
    assert frames.max() <= T - 1
    xm = vb.values(q, bonds, angles, cell); vm = vb.rates(q, p, masses, bonds, angles, cell)        # [n + 1, S, K]
    xt, vt, mt = tr["X"][run[None, :], frames], tr["V"][run[None, :], frames], tr["L"][run[None, :], frames]
    Tc = tr["period"][run][None]                                                          # [1, S, K]
    sw_m, sw_t = vb.swing_size(xm, vm, mt, Tc), vb.swing_size(xt, vt, mt, Tc)
    dpos = vb.cycle_difference(vb.cycle_position(xm, vm, mt, Tc), vb.cycle_position(xt, vt, mt, Tc))
    time_fs = step * np.arange(n1)
    start_gap = float(np.abs(xm[0] - xt[0]).max())                                       # the rollout starts on the truth
    out = {}
    for kd, info in tr["kind"].items():
        sel = np.where(tr["names"] == kd)[0]
        keep = tr["clean"][run][:, sel] >= min_clean                                      # [S, k]
        take = lambda a: a[:, :, sel][:, keep]                                           # noqa: E731  -> [n + 1, kept]
        a_m, a_t, d, e = take(sw_m), take(sw_t), take(dpos), take(xm - xt)
        with np.errstate(invalid="ignore"):
            g = {
                "unit": info["unit"], "time_fs": nums(time_fs), "coordinates_kept": int(keep.sum()), "coordinates": int(keep.size),
                "followed": [int(np.isfinite(row).sum()) for row in a_m],
                "swing_true_mean": nums(np.nanmean(a_t, 1)), "swing_model_mean": nums(np.nanmean(a_m, 1)),
                "timing_error_fs_median": nums(np.nanmedian(d * take(np.broadcast_to(Tc, dpos.shape)), 1)),
                "timing_error_cycles_quarter": nums(np.nanpercentile(d, 25, axis=1)), "timing_error_cycles_three_quarters": nums(np.nanpercentile(d, 75, axis=1)),
                "timing_error_cycles_median_size": nums(np.nanmedian(np.abs(d), 1)),
                "share_more_than_a_quarter_cycle_out": nums(np.nanmean(np.where(np.isfinite(d), np.abs(d) > 0.25, np.nan), 1)),
                "value_error_root_mean_square": nums(np.sqrt(np.nanmean(e ** 2, 1))),
            }
        # single coordinates, chosen by the random seed among the clean ones
        cand = np.argwhere(keep)
        examples = []
        for s, j in cand[rng.choice(len(cand), min(n_examples, len(cand)), replace=False)]:
            c = sel[j]; r = run[s]; f0 = f_start[s]; f_end = f0 + per * (n1 - 1)
            t_fine = dt_fs * np.arange(f_end - f0 + 1)
            x0, v0 = tr["X"][r, f0, c], tr["V"][r, f0, c]
            examples.append({
                "run": int(r), "start_fs": float(start[s]), "coordinate": int(c), "cycle_time_fs": float(tr["period"][r, c]),
                "clean_share": float(tr["clean"][r, c]), "local_mean_at_start": float(tr["L"][r, f0, c]),
                "true_time_fs": nums(t_fine), "true_value": nums(tr["X"][r, f0:f_end + 1, c], 7),
                "model_time_fs": nums(time_fs), "model_value": nums(xm[:, s, c], 7),
                "own_spring_value": nums(vb.spring(x0, v0, tr["L"][r, f0, c], tr["period"][r, c], t_fine)[0], 7),
                "kind_spring_value": nums(vb.spring(x0, v0, info["mean"], info["cycle_time_fs"], t_fine)[0], 7),
            })
        g["examples"] = examples
        out[kd] = g
    return out, start_gap


def analyse(Q, P, numbers, cell, masses, model_files, min_clean=0.5, seed=0, dt_fs=DT_FS, log=print):
    """Everything, from arrays. model_files: {label: dict of the arrays of a vib_run_water.py file}."""
    rng = np.random.default_rng(seed)
    bonds, angles = vb.water_coordinates(len(numbers))
    t0 = time.time()
    tr = prepare_truth(Q, P, numbers, cell, masses, bonds, angles, dt_fs, log)
    log(f"truth prepared in {time.time() - t0:.0f} s")
    res = {"system": "water", "runs": int(Q.shape[0]), "frames_per_run": int(Q.shape[1]), "spacing_fs": dt_fs,
           "minimum_clean_share": min_clean, "local_mean_window_cycles": WINDOW_CYCLES, "kinds": {}, "models": {}}
    for kd, info in tr["kind"].items():
        sel = tr["names"] == kd
        per, cl = tr["period"][:, sel].ravel(), tr["clean"][:, sel].ravel()
        res["kinds"][kd] = {**{k: v for k, v in info.items() if k != "half_window_frames"},
                            "own_cycle_time_fs_tenth_median_nine_tenths": nums(np.percentile(per[cl >= min_clean], [10, 50, 90]), 4),
                            "clean_share_tenth_median_nine_tenths": nums(np.percentile(cl, [10, 50, 90]), 3),
                            "share_of_coordinates_kept": float((cl >= min_clean).mean())}
    res["check_position_from_peaks"] = peaks_check(tr, dt_fs, rng)
    log(f"check, position in the cycle from the state against from the peaks of the true path: {res['check_position_from_peaks']}")
    for label, mf in model_files.items():
        g1, used = graph1(tr, Q, P, masses, bonds, angles, cell, mf, min_clean, rng, dt_fs)
        g2, gap = graph2(tr, mf, bonds, angles, cell, masses, min_clean, rng, dt_fs)
        res["models"][label] = {"step_fs": float(mf["step_fs"]), "momentum_as_difference": bool(mf["momentum_as_difference"]),
                                "one_step_times_used_fs": used, "one_step": g1, "rollout": g2,
                                "rollout_start_differs_from_truth_by": gap}
        for kd in g1:
            w = g1[kd]["swing_error"]["waves"]; rm = g1[kd]["root_mean_square"]
            log(f"{label}, {kd}: value error {rm['model']:.3g} {g1[kd]['unit']} (straight line {rm['straight_line']:.3g}, own spring {rm['own_spring']:.3g}, "
                f"kind spring {rm['kind_spring']:.3g}; change during the step {rm['change_during_the_step']:.3g}); swing error: average {w['average']:.3g}, "
                f"once per cycle {w['once']:.3g}, twice per cycle {w['twice']:.3g}, spread {w['spread']:.3g}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="files written by eval/vib_run_water.py")
    ap.add_argument("--runs_root", default="/storage3/lauren/data/water")
    ap.add_argument("--min_clean", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from eval.vib_run_water import load_runs
    files = {}
    for path in args.models:
        with np.load(path, allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
        files[f"{float(d['step_fs']):g}fs"] = d
    first = next(iter(files.values()))
    names = [str(n) for n in first["runs"]]
    assert all([str(n) for n in d["runs"]] == names and (d["numbers"] == first["numbers"]).all() for d in files.values()), "the model files are not on the same runs"
    t0 = time.time()
    Q, P, numbers, cell = load_runs([os.path.join(args.runs_root, n) for n in names], args.workers)
    assert (numbers == first["numbers"]).all() and np.allclose(cell, first["cell"])
    print(f"read {len(names)} runs in {time.time() - t0:.0f} s", flush=True)
    res = analyse(Q, P, numbers, cell, np.asarray(first["masses"], float), files, args.min_clean, args.seed)
    res["run_names"] = names
    res["model_checks"] = {label: json.loads(str(d["checks"])) for label, d in files.items()}
    res["tested_on"] = "the 28 water test runs: the same liquid as training, runs never used in training"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(args.out + ".tmp", args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
