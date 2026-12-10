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
  true path, which a predictor could not know in advance); a perfect spring with the kind's overall mean
  and cycle time ("kind spring": the same numbers for every bond, known in advance).

  The change of swing size is given in two ways, which err in opposite directions. "swing_error" is the
  swing size of the model's state minus the swing size of the true state: this is the difference itself,
  and random error pushes its average upwards (a distance grows on average when noise is added).
  "swing_change_along" is the part of the error that points along the swing
  (eval/vibrations.swing_change_along): random error leaves its average at zero, but a model that keeps
  every swing and is only out of time makes it negative. It is never above the plain difference. "Does one
  step make the swing smaller" is read from the plain difference (swing_error); the pattern along the
  cycle (once or twice per cycle) from swing_change_along.
  How well each average is known is taken from the spread across the 28 runs (samples inside one run
  are not independent of each other).

Graph 2 (rollouts). For every saved rollout step and coordinate: value, swing size and position in
  the cycle of the model's state and of the true state at the same time. Per kind and time: the
  average swing size of model and truth, the timing error, the share of coordinates that are more
  than a quarter of a cycle out, and the value error. A few single coordinates (chosen by a fixed
  random seed among the clean ones, not by looking) are saved in full for plotting: true path every
  0.25 fs, the model's dots, and the two springs started from the true start state.
  Two additions that the independent review asked for, because the model's swing size is measured
  about the TRUTH's resting value at the same time, which stops being the model's own resting value
  once the model has left the truth:
    - a control ("rollout_control"): the true path of the same bonds taken from another start time of
      the same run, put through the same measurement as if it were the model. It is a "model" with
      nothing wrong with its motion and no relation to the truth at the compared time: what it shows
      is what the measurement itself produces.
    - for a model whose step is at most a quarter of the kind's cycle time: the model's swing size
      about its OWN resting value (the same moving average, over the model's own dots).

  python eval/vib_analyse_water.py --models results/eval/r14/water_1fs.npz results/eval/r14/water_4fs.npz \
      results/eval/r14/water_16fs.npz --out results/eval/r14/water.json
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import vibrations as vb  # noqa: E402

DT_FS = 0.25
UNIT = {"bond": "A", "angle": "degrees"}
WINDOW_CYCLES = 4.0          # the local mean is taken over this many cycle times
N_BINS = 24
PERIOD_BAND = (0.7, 1.4)     # a coordinate's own cycle time is searched within this range of its kind's
MAX_KIND_CYCLE_FS = 60.0     # a kind's main cycle time is searched below this (a slow drift of the resting value must not be taken for it)
EXPECTED_CYCLE_FS = {"O-H": (7.0, 12.0), "H-O-H": (15.0, 27.0)}     # water: outside these ranges something is wrong and the analysis stops
RESTING_VALUE_SEPARATIONS_FS = (25.0, 50.0, 100.0, 250.0, 500.0, 1000.0)
QUANTITIES = {"value_error": "err", "swing_error": "err_swing", "swing_change_along": "err_along", "timing_error_fs": "err_time"}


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
        Tk = vb.main_period([X[r][:, sel] for r in range(R)], dt_fs, max_period_fs=MAX_KIND_CYCLE_FS)
        window = WINDOW_CYCLES * Tk
        for r in range(R):
            L[r][:, sel] = vb.local_mean(X[r][:, sel], dt_fs, window)
            _, period[r, sel], clean[r, sel] = vb.mean_and_period(X[r][:, sel] - L[r][:, sel], dt_fs, PERIOD_BAND[0] * Tk, PERIOD_BAND[1] * Tk, pad=2)
        # The stored runs hold 6 significant figures. The size of that rounding in a coordinate's value is estimated from the
        # true path of the FIRST run: a path sampled this finely is smooth, so its fourth difference (x[f-2] - 4 x[f-1] + 6 x[f] - 4 x[f+1] + x[f+2])
        # is almost only rounding, 70 times the rounding's variance (rounding of successive frames taken as independent).
        # A one-step error below this size cannot be seen.
        x0 = X[0][:, sel]
        d4 = x0[4:] - 4.0 * x0[3:-1] + 6.0 * x0[2:-2] - 4.0 * x0[1:-3] + x0[:-4]
        # How much a coordinate's resting value differs between two times of the same run, against the time between them.
        # The control of graph 2 pairs start times of one run: it stands for "a motion unrelated to the truth" only if the
        # difference has stopped growing by the time between the paired starts.
        h = max(1, int(round(0.5 * window / dt_fs)))
        inner = L[:, h:T - h][:, :, sel]
        seps = [s_ for s_ in RESTING_VALUE_SEPARATIONS_FS if frame_of(s_, dt_fs) < (3 * inner.shape[1]) // 4]
        drift = [float(np.sqrt(np.mean((inner[:, frame_of(s_, dt_fs):] - inner[:, :inner.shape[1] - frame_of(s_, dt_fs)]) ** 2))) for s_ in seps]
        kind[kd] = {"cycle_time_fs": Tk, "half_window_frames": h, "mean": float(X[:, :, sel].mean()),
                    "unit": UNIT["bond" if is_bond[sel[0]] else "angle"], "coordinates": int(R * len(sel)),
                    "rounding_of_the_stored_truth": float(np.sqrt(np.mean(d4 ** 2) / 70.0)),
                    "rounding_estimated_from": "the true path of the first run",
                    "resting_value_difference_between_two_times": {"time_between_fs": seps, "root_mean_square": drift}}
        log(f"{kd}: main cycle time {Tk:.2f} fs, overall mean {kind[kd]['mean']:.4f} {kind[kd]['unit']}, {kind[kd]['coordinates']} coordinates, "
            f"rounding of the stored truth (first run) about {kind[kd]['rounding_of_the_stored_truth']:.1e} {kind[kd]['unit']}; resting value differs between two times "
            + ", ".join(f"{a_:g} fs apart by {b_:.2g}" for a_, b_ in zip(seps, drift)))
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


def clean_json(o):
    """The same object with every number that is not finite replaced by None, so that the file is strict JSON."""
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def reduce_one_step(flat, group, info, step, rng, sample=2500):
    """flat: 1-D arrays for one kind, already restricted to the coordinates that are kept (keys pos0, err, err_swing,
    err_along, err_time, err_line, err_own, err_kind, moved, swing_true). group: for every value, the run (or molecule)
    it comes from. Returns what is written to the file for graph 1 of that kind."""
    ok = np.isfinite(flat["err"]) & np.isfinite(flat["err_time"]) & np.isfinite(flat["pos0"])
    flat = {k: v[ok] for k, v in flat.items()}
    group = np.asarray(group)[ok]
    n = int(ok.sum())
    rmsv = lambda a: float(np.sqrt(np.mean(a ** 2)))                               # noqa: E731
    out = {"unit": info["unit"], "samples": n, "samples_left_out_because_not_a_number": int((~ok).sum()), "groups": int(len(np.unique(group))),
           "cycles_per_step": step / info["cycle_time_fs"], "typical_true_swing": float(np.median(flat["swing_true"]))}
    for name, key in QUANTITIES.items():
        # "Is there a pattern along the cycle" is read from waves_by_group (once and twice per cycle against their
        # run-to-run uncertainty). The highest minus the lowest of the 24 averages is NOT stored as a yardstick: with
        # no pattern at all it comes out at about 4 times the typical uncertainty of one average (second review).
        out[name] = {"binned": vb.binned(flat["pos0"], flat[key], N_BINS),
                     "binned_mean_uncertainty": vb.binned_uncertainty(flat["pos0"], flat[key], group, N_BINS),
                     "waves": vb.first_two_waves(flat["pos0"], flat[key]),
                     "waves_by_group": vb.waves_by_group(flat["pos0"], flat[key], group)}
    out["root_mean_square"] = {"model": rmsv(flat["err"]), "straight_line": rmsv(flat["err_line"]), "own_spring": rmsv(flat["err_own"]),
                               "kind_spring": rmsv(flat["err_kind"]), "change_during_the_step": rmsv(flat["moved"])}
    pick = rng.choice(n, min(sample, n), replace=False)
    out["points"] = {"position": nums(flat["pos0"][pick], 4), **{name: nums(flat[key][pick], 4) for name, key in QUANTITIES.items()}}
    return out


def one_step_line(label, kd, g):
    """One line for the log: the value error against the predictors without a network, and both swing numbers."""
    rm = g["root_mean_square"]; plain = g["swing_error"]["waves_by_group"]; along = g["swing_change_along"]["waves_by_group"]
    fmt = lambda w, a, b: "no value" if w[a] is None else f"{w[a]:.3g} +- {w[b]:.2g}"          # noqa: E731
    return (f"{label}, {kd}: value error {rm['model']:.3g} {g['unit']} (straight line {rm['straight_line']:.3g}, own spring {rm['own_spring']:.3g}, "
            f"kind spring {rm['kind_spring']:.3g}; change during the step {rm['change_during_the_step']:.3g}); swing size of the model minus the truth: "
            f"average {fmt(plain, 'average', 'average_uncertainty')}; the part of the error along the swing: average {fmt(along, 'average', 'average_uncertainty')}, "
            f"once per cycle {fmt(along, 'once', 'once_uncertainty')}, twice per cycle {fmt(along, 'twice', 'twice_uncertainty')}")


def reduce_rollout(time_fs, unit, a_m, a_t, d, e, Tc, a_own=None, a_own_truth=None, own_half_fs=None):
    """Arrays [n + 1, kept] for one kind: swing of the model and of the truth (both about the truth's local mean),
    timing difference in cycles (model minus truth), value error, cycle time. a_own / a_own_truth: swing of the model
    and of the truth, each about its OWN local mean taken over the rollout's own times; only trusted at least
    own_half_fs from both ends of the rollout. Returns what is written to the file for graph 2 of that kind."""
    followed = np.isfinite(a_m)
    a_t = np.where(followed, a_t, np.nan)              # truth averaged over the same coordinates as the model
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        g = {
            "unit": unit, "time_fs": nums(time_fs), "coordinates_kept": int(a_m.shape[1]),
            "followed": [int(row.sum()) for row in followed],
            "swing_true_mean": nums(np.nanmean(a_t, 1)), "swing_model_mean": nums(np.nanmean(a_m, 1)),
            "swing_true_median": nums(np.nanmedian(a_t, 1)), "swing_model_median": nums(np.nanmedian(a_m, 1)),
            "timing_error_fs_median": nums(np.nanmedian(d * Tc, 1)),
            "timing_error_cycles_quarter": nums(np.nanpercentile(d, 25, axis=1)), "timing_error_cycles_three_quarters": nums(np.nanpercentile(d, 75, axis=1)),
            "timing_error_cycles_median_size": nums(np.nanmedian(np.abs(d), 1)),
            "share_more_than_a_quarter_cycle_out": nums(np.nanmean(np.where(np.isfinite(d), np.abs(d) > 0.25, np.nan), 1)),
            "value_error_root_mean_square": nums(np.sqrt(np.nanmean(e ** 2, 1))),
        }
        if a_own is not None:
            inside = (time_fs >= own_half_fs) & (time_fs <= time_fs[-1] - own_half_fs)
            hide = lambda v: nums(np.where(inside, v, np.nan))                     # noqa: E731
            a_own_truth = np.where(np.isfinite(a_own), a_own_truth, np.nan)
            g["own_resting_value"] = {"trusted_from_fs": float(own_half_fs), "trusted_to_fs": float(time_fs[-1] - own_half_fs),
                                      "swing_model_mean": hide(np.nanmean(a_own, 1)), "swing_true_mean": hide(np.nanmean(a_own_truth, 1)),
                                      "swing_model_median": hide(np.nanmedian(a_own, 1)), "swing_true_median": hide(np.nanmedian(a_own_truth, 1))}
    return g


def graph1(tr, Q, P, masses, bonds, angles, cell, mf, min_clean, rng, dt_fs=DT_FS, sample=2500):
    """The one-step numbers of one model file (a dict of its arrays). Returns {kind: {...}} and the times used."""
    R, T, K = tr["X"].shape
    step = float(mf["step_fs"]); per = frame_of(step, dt_fs)
    hmax = max(k["half_window_frames"] for k in tr["kind"].values())
    acc = {k: [] for k in ("pos0", "err", "err_swing", "err_along", "err_time", "err_line", "err_own", "err_kind", "moved", "swing_true")}
    kmean = np.array([tr["kind"][n]["mean"] for n in tr["names"]]); kT = np.array([tr["kind"][n]["cycle_time_fs"] for n in tr["names"]])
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
        acc["err_along"].append(vb.swing_change_along(xm, vm, xt, vt, m1, Tc))
        acc["err_time"].append(vb.cycle_difference(vb.cycle_position(xm, vm, m1, Tc), vb.cycle_position(xt, vt, m1, Tc)) * Tc)
        acc["err_line"].append(vb.values(vb.straight_line(Q[:, f0], P[:, f0], masses, step), bonds, angles, cell) - xt)
        acc["err_own"].append(vb.spring(x0, v0, m0, Tc, step)[0] - xt)
        acc["err_kind"].append(vb.spring(x0, v0, kmean[None], kT[None], step)[0] - xt)
        acc["moved"].append(xt - x0)
    A = {k: np.stack(v) for k, v in acc.items()}                                       # [times, R, K]
    out = {}
    for kd, info in tr["kind"].items():
        sel = np.where(tr["names"] == kd)[0]
        keep = tr["clean"][:, sel] >= min_clean                                         # [R, k]
        flat = {k: v[:, :, sel][:, keep].ravel() for k, v in A.items()}                 # [times, kept] -> 1-D, times first
        group = np.tile(np.nonzero(keep)[0], len(used))                                 # the run of every value, in the same order
        out[kd] = reduce_one_step(flat, group, info, step, rng, sample)
        out[kd]["coordinates_kept"] = int(keep.sum()); out[kd]["coordinates"] = int(keep.size)
    return out, used


def graph2(tr, mf, bonds, angles, cell, masses, min_clean, rng, dt_fs=DT_FS, n_examples=3):
    """The rollout numbers of one model file. Returns {kind: {...}} and how far the first saved state is from the truth."""
    R, T, K = tr["X"].shape
    step = float(mf["step_fs"]); per = frame_of(step, dt_fs)
    run = np.asarray(mf["roll_run"], int); start = np.asarray(mf["roll_start_fs"], float)
    q = np.asarray(mf["roll_dq"], float) + np.asarray(mf["roll_q0"], float)[None]       # [n + 1, S, N, 3]
    p = np.asarray(mf["roll_p"], float)
    n1, S = q.shape[:2]
    f_start = np.array([frame_of(s, dt_fs) for s in start])
    frames = f_start[None, :] + per * np.arange(n1)[:, None]                             # [n + 1, S]
    hmax = max(k["half_window_frames"] for k in tr["kind"].values())
    assert frames.min() >= hmax and frames.max() <= T - 1 - hmax, "a rollout reaches a time where the local mean of the truth is not centred"
    xm = vb.values(q, bonds, angles, cell); vm = vb.rates(q, p, masses, bonds, angles, cell)        # [n + 1, S, K]
    xt, vt, mt = tr["X"][run[None, :], frames], tr["V"][run[None, :], frames], tr["L"][run[None, :], frames]
    Tc = np.broadcast_to(tr["period"][run][None], xm.shape)                               # [n + 1, S, K]
    sw_m, sw_t = vb.swing_size(xm, vm, mt, Tc), vb.swing_size(xt, vt, mt, Tc)
    dpos = vb.cycle_difference(vb.cycle_position(xm, vm, mt, Tc), vb.cycle_position(xt, vt, mt, Tc))
    time_fs = step * np.arange(n1)
    start_gap = float(np.abs(xm[0] - xt[0]).max())
    out = {}
    for kd, info in tr["kind"].items():
        sel = np.where(tr["names"] == kd)[0]
        keep = tr["clean"][run][:, sel] >= min_clean                                      # [S, k]
        take = lambda a: a[:, :, sel][:, keep]                                           # noqa: E731  -> [n + 1, kept]
        a_own = a_own_t = half = None
        if step <= 0.25 * info["cycle_time_fs"]:
            # the swing about each path's OWN resting value: the same moving average, over the rollout's own times
            window = WINDOW_CYCLES * info["cycle_time_fs"]; half = 0.5 * window
            xm_k, xt_k = take(xm), take(xt)
            a_own = vb.swing_size(xm_k, take(vm), vb.local_mean(xm_k, step, window), take(Tc))
            a_own_t = vb.swing_size(xt_k, take(vt), vb.local_mean(xt_k, step, window), take(Tc))
        g = reduce_rollout(time_fs, info["unit"], take(sw_m), take(sw_t), take(dpos), take(xm - xt), take(Tc), a_own, a_own_t, half)
        g["coordinates"] = int(keep.size)
        # single coordinates, chosen by the random seed among the clean ones
        cand = np.argwhere(keep)
        examples = []
        for s, j in (cand[rng.choice(len(cand), min(n_examples, len(cand)), replace=False)] if n_examples else []):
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


def unrelated_truth(Q, P, mf, dt_fs=DT_FS):
    """For the control of graph 2: a stand-in for a model file in which every "rollout" is the TRUE path of the same
    run taken from another of that run's start times (the starts of a run are paired: first with second, third with
    fourth, ...). Its motion is exactly right, and it has no relation to the truth at the times it is compared with."""
    run = np.asarray(mf["roll_run"], int); start = np.asarray(mf["roll_start_fs"], float)
    step = float(mf["step_fs"]); per = frame_of(step, dt_fs)
    n1 = np.asarray(mf["roll_dq"]).shape[0]
    partner = np.empty_like(start)
    for r in np.unique(run):
        idx = np.where(run == r)[0]
        order = idx[np.argsort(start[idx])]
        assert len(order) >= 2, "the control needs at least two start times in every run"
        for i, s in enumerate(order):
            j = i + 1 if i % 2 == 0 else i - 1
            if j >= len(order):
                j = i - 1
            partner[s] = start[order[j]]
    frames = np.array([frame_of(t, dt_fs) for t in partner])[None, :] + per * np.arange(n1)[:, None]      # [n + 1, S]
    assert frames.max() <= Q.shape[1] - 1
    qc, pc = Q[run[None, :], frames], P[run[None, :], frames]
    return {"step_fs": mf["step_fs"], "roll_run": run, "roll_start_fs": start, "roll_q0": qc[0], "roll_dq": qc - qc[0][None], "roll_p": pc}


def analyse(Q, P, numbers, cell, masses, model_files, min_clean=0.5, seed=0, dt_fs=DT_FS, log=print):
    """Everything, from arrays. model_files: {label: dict of the arrays of a vib_run_water.py file}."""
    rng = np.random.default_rng(seed)
    bonds, angles = vb.water_coordinates(len(numbers))
    t0 = time.time()
    tr = prepare_truth(Q, P, numbers, cell, masses, bonds, angles, dt_fs, log)
    for kd, (lo, hi) in EXPECTED_CYCLE_FS.items():
        Tk = tr["kind"][kd]["cycle_time_fs"]
        assert lo <= Tk <= hi, f"the main cycle time found for {kd} is {Tk:.1f} fs, outside {lo:g} to {hi:g} fs: the search has gone wrong"
    log(f"truth prepared in {time.time() - t0:.0f} s")
    res = {"system": "water", "runs": int(Q.shape[0]), "frames_per_run": int(Q.shape[1]), "spacing_fs": dt_fs,
           "minimum_clean_share": min_clean, "local_mean_window_cycles": WINDOW_CYCLES, "kinds": {}, "models": {},
           "rollout_control_is": ("the true path of the same bonds from another start time of the same run, measured as if it were the model: "
                                  "a motion with nothing wrong with it and no relation to the truth at the compared time")}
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
        control, _ = graph2(tr, unrelated_truth(Q, P, mf, dt_fs), bonds, angles, cell, masses, min_clean, rng, dt_fs, n_examples=0)
        for v in control.values():
            v.pop("examples", None)
        res["models"][label] = {"step_fs": float(mf["step_fs"]), "momentum_as_difference": bool(mf["momentum_as_difference"]),
                                "one_step_times_used_fs": used, "one_step": g1, "rollout": g2, "rollout_control": control,
                                "rollout_start_differs_from_truth_by": gap}
        for kd in g1:
            log(one_step_line(label, kd, g1[kd]))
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
        json.dump(clean_json(res), f, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
