"""Return rates of the saved properties of the water box (card experiments/return_rates).

How fast does a chance deviation of a property fade, in exact dynamics and in the model's own rollout?
No simulation: this reads the saved properties of the exact runs and the saved states of the model rollout.

For a property x, the fading curve is
    F(t) = mean of (deviation now) * (deviation t later) / mean of (deviation now)^2,
"of a chance deviation now, the part that is on average still there after t". It is computed in the same
way for both. A deviation is what is left after a least-squares fit, over all the runs of a window together,
of: one level, a straight line in the total energy of the run (the runs differ in total energy, and with it in
their usual levels), and a straight line in time (a slow drift common to the runs). Three fitted numbers per
property and window, so that the fit does not eat the fluctuations: removing each run's own mean lowers the
curve by a small amount at every lag, and summed over 5 ps that makes fading times of 0.2 ps and of 2 ps come
out 15 to 20% too low in a 50 ps window (the self-test shows it); each run's own straight line would do more.

    python eval/return_rates_water.py --selftest
    python eval/return_rates_water.py run --exact_feat OLD/exact_features.npz --rollout OLD/rollout_energy_every_step.npz \
        [--undo_result results/undo_test/result.json] --out results/return_rates/result.json

Tested on: whatever the files hold. For the card: the 28 water test runs (the same liquid at 300 K as training;
runs never seen in training); exact curves from exact dynamics of those runs; model curves from the states the
model flashmd_water16_scratch (energy correction, no thermostat) reached 50 to 100 ps into its own rollout.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.pump_lifetime_water import rollout_features  # noqa: E402
from eval.undo_test_water import NAMES9, PRIMARY, STRIDE_FS, linear_response, nine  # noqa: E402

DT_PS = STRIDE_FS / 1000
WINDOW_STEPS = 3125                 # 50 ps
EXACT_STARTS = (3125, 6250, 9375)   # 50, 100 and 150 ps
MODEL_STARTS = (3125,)              # 50 ps
N_LAGS = 625                        # 10 ps
UPTO_PS = 5.0                       # the fading time is the area under the curve up to here
CROSS_WINDOWS_PS = [(0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0)]


# ---------------------------------------------------------------- the estimate

def centre_joint(W, energy, time_trend=True):
    """W [B, L, d]: one window of every run. Subtracts, per property, the least-squares fit of
    level + slope_E * (total energy of the run) (+ slope_t * time), fitted over all runs and steps together."""
    B, L, d = W.shape
    e = np.asarray(energy, float)
    assert e.shape == (B,) and np.ptp(e) > 0, "one total energy per run, not all equal"
    e = (e - e.mean()) / e.std()
    t = (np.arange(L) - (L - 1) / 2) / L
    cols = [np.ones((B, L)), np.repeat(e[:, None], L, 1)]
    if time_trend:
        cols.append(np.repeat(t[None], B, 0))
    A = np.stack([c.ravel() for c in cols], 1)
    Y = W.reshape(B * L, d)
    coef = np.linalg.lstsq(A, Y, rcond=None)[0]
    return (Y - A @ coef).reshape(B, L, d)


def centre_own_mean(W):
    """W [B, L, d]: subtracts from each run its own mean over the window (robustness variant; biased low for
    slow properties)."""
    return W - W.mean(1, keepdims=True)


def autocov(D, n_max):
    """D [B, L, d], centred. Returns c [B, n_max + 1, d] with c[b, n] = mean over t of D[b, t + n] * D[b, t]."""
    B, L, d = D.shape
    assert n_max < L
    c = np.empty((B, n_max + 1, d))
    for n in range(n_max + 1):
        c[:, n] = (D[:, n:] * D[:, :L - n]).mean(1)
    return c


def run_autocov(X, starts, length, energy, n_max, centre="joint"):
    """X [B, T, d]: a property series of every run. Windows of `length` steps starting at `starts`; each window
    is centred over all runs together, then the autocovariances of a run are averaged over its windows.
    Returns c [B, n_max + 1, d]."""
    out = []
    for s in starts:
        assert s + length <= X.shape[1], "a window runs past the end of the series"
        W = X[:, s:s + length]
        if centre == "joint":
            D = centre_joint(W, energy, True)
        elif centre == "joint_no_trend":
            D = centre_joint(W, energy, False)
        elif centre == "own_mean":
            D = centre_own_mean(W)
        else:
            raise ValueError(centre)
        out.append(autocov(D, n_max))
    return np.mean(out, 0)


def fading(c, sel=None):
    """c [B, n + 1, d] -> F [n + 1, d]: sum over the runs of c[n] divided by the sum over the runs of c[0]."""
    s = c if sel is None else c[sel]
    return s.sum(0) / s[:, 0].sum(0)


def fading_time(F, upto_ps=UPTO_PS):
    """Area under F from 0 to upto_ps (trapezium rule), in ps. F [n + 1, ...]."""
    n = int(round(upto_ps / DT_PS))
    assert n < F.shape[0], "the curve is shorter than the area asked for"
    return (F[:n + 1].sum(0) - 0.5 * (F[0] + F[n])) * DT_PS


def half_gone(F):
    """First time (ps) at which each curve is at or below 0.5; nan if it never is. F [n + 1, d]."""
    below = F <= 0.5
    first = below.argmax(0).astype(float)
    first[~below.any(0)] = np.nan
    return first * DT_PS


def verdict(D, s, t_exact):
    """The card's rule. D: fading time of the model minus that of exact dynamics; s: its standard error."""
    if not (np.isfinite(D) and np.isfinite(s) and np.isfinite(t_exact)):
        return "unclear"
    if D - 2 * s > 0:
        return "model slower"
    if D + 2 * s < 0:
        return "model faster"
    if abs(D) + 2 * s < t_exact / 3:
        return "about the same"
    return "unclear"


def compare(c_exact, c_other, n_boot, seed, upto_ps=UPTO_PS):
    """c_exact, c_other [B, n + 1, d]: autocovariances run by run. The fading curves, fading times and the
    verdict of the card for every property. Standard errors from resampling the runs; for the difference the
    runs of the two are resampled independently."""
    rng = np.random.default_rng(seed)
    Be, Bo = len(c_exact), len(c_other)
    Fe, Fo = fading(c_exact), fading(c_other)
    te, to = fading_time(Fe, upto_ps), fading_time(Fo, upto_ps)
    be_F = np.stack([fading(c_exact, rng.integers(0, Be, Be)) for _ in range(n_boot)])
    bo_F = np.stack([fading(c_other, rng.integers(0, Bo, Bo)) for _ in range(n_boot)])
    be_t = np.stack([fading_time(f, upto_ps) for f in be_F])
    bo_t = np.stack([fading_time(f, upto_ps) for f in bo_F])
    be_h = np.stack([half_gone(f) for f in be_F])
    bo_h = np.stack([half_gone(f) for f in bo_F])
    D, s = to - te, (bo_t - be_t).std(0, ddof=1)
    d = c_exact.shape[-1]

    def side(F, bF, t, bt, bh, c):
        return {"curve": F.T.tolist(), "curve_standard_error": bF.std(0, ddof=1).T.tolist(),
                "fading_time_ps": t.tolist(), "fading_time_standard_error": bt.std(0, ddof=1).tolist(),
                "half_gone_ps": [None if not np.isfinite(x) else float(x) for x in half_gone(F)],
                "half_gone_95_low_ps": [None if not np.isfinite(x) else float(x) for x in np.nanpercentile(bh, 2.5, 0, method="lower")],
                "half_gone_95_high_ps": [None if not np.isfinite(x) else float(x) for x in np.nanpercentile(bh, 97.5, 0, method="higher")],
                "half_gone_not_reached_in_resamples": np.isnan(bh).sum(0).tolist(),
                "left_at_end_of_area": F[int(round(upto_ps / DT_PS))].tolist(),
                "size_of_deviations": np.sqrt(c[:, 0].mean(0)).tolist()}
    return {"exact": side(Fe, be_F, te, be_t, be_h, c_exact), "other": side(Fo, bo_F, to, bo_t, bo_h, c_other),
            "difference_ps": D.tolist(), "difference_standard_error": s.tolist(),
            "verdict": [verdict(D[a], s[a], te[a]) for a in range(d)]}


def window_mean(curve, a_ps, b_ps):
    """Mean of a curve [n + 1] over the lags with a_ps <= time < b_ps (the windows of the undo test)."""
    t = np.arange(len(curve)) * DT_PS
    m = (t >= a_ps) & (t < b_ps)
    assert m.any() and t[-1] >= b_ps - DT_PS - 1e-9, "the curve does not reach the end of the window"
    return float(np.asarray(curve)[m].mean())


def cross_check(pred_mean, pred_se, direct_windows, prop_index):
    """One displacement, one runner. pred_mean, pred_se [n + 1, 9]: the response predicted from fluctuations.
    direct_windows: the 'windows' list of the undo test's result for the same runner and displacement.
    Compares the followed property in the four windows of the card. 'confirmed' if at most one of the four
    differs by more than two standard errors."""
    rows = []
    for a, b in CROSS_WINDOWS_PS:
        w = [x for x in direct_windows if x["from_ps"] == a and x["to_ps"] == b]
        assert len(w) == 1, f"the direct result has no window {a} to {b} ps"
        dm, ds = w[0]["mean"][prop_index], w[0]["standard_error"][prop_index]
        pm = window_mean(pred_mean[:, prop_index], a, b)
        ps = window_mean(pred_se[:, prop_index], a, b)        # errors at nearby lags move together: the mean of them, not smaller
        z = (pm - dm) / np.sqrt(ps ** 2 + ds ** 2)
        rows.append({"from_ps": a, "to_ps": b, "predicted": pm, "predicted_standard_error": ps, "direct": dm,
                     "direct_standard_error": ds, "difference_in_standard_errors": float(z)})
    n_off = sum(abs(r["difference_in_standard_errors"]) > 2 for r in rows)
    return {"windows": rows, "windows_off_by_more_than_two_standard_errors": int(n_off),
            "reading": "confirmed" if n_off <= 1 else "not confirmed"}


# ---------------------------------------------------------------- the run

def mode_run(args):
    assert args.exact_feat and args.rollout and args.out, "run needs --exact_feat, --rollout and --out"
    t0 = time.time()
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(("PASS  " if cond else "FAIL  ") + name + ("  " + detail if detail else ""), flush=True)

    E = np.load(args.exact_feat, allow_pickle=True)
    EF = E["feat"]
    n_mol = int(E["n_mol"])
    energy = np.asarray(E["total_energy_eV"], float)
    B = EF.shape[0]
    check("exact file: 16 fs between saved steps, checks of the file passed, every value finite",
          float(E["stride_fs"]) == STRIDE_FS and bool(E["check_finite"]) and bool(E["check_conserves_energy"]) and np.isfinite(EF).all())
    check("exact runs are long enough for the three windows", EF.shape[1] >= EXACT_STARTS[-1] + WINDOW_STEPS, f"{EF.shape[1]} steps")
    R = np.load(args.rollout, allow_pickle=True)
    check("rollout: no run stopped, energy correction on, no thermostat, 16 fs step",
          (R["stopped_at"] < 0).all() and bool(R["conserve_energy"]) and float(R["langevin_fs"]) == 0.0 and float(R["stride_fs"]) == STRIDE_FS)
    check("rollout and exact file hold the same runs in the same order", [str(x) for x in R["runs"]] == [str(x) for x in E["runs"]])
    steps, MF, _, _, _ = rollout_features(args.rollout)
    check("rollout: every step saved, long enough for the window, every value finite",
          len(steps) == int(steps.max()) + 1 and MF.shape[1] >= MODEL_STARTS[-1] + WINDOW_STEPS and np.isfinite(MF).all(), f"{MF.shape[1]} steps")
    check("the model run starts on the exact run (step 0 has the same properties)", np.abs(MF[:, 0] - EF[:, 0]).max() < 1e-6,
          f"largest difference {np.abs(MF[:, 0] - EF[:, 0]).max():.2e}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    feat_file = os.path.join(os.path.dirname(os.path.abspath(args.out)), "model_features.npz")
    np.savez_compressed(feat_file, feat=MF, steps=steps, runs=R["runs"], rollout=args.rollout)   # so that later questions do not need the 1.6 GB of states
    print(f"model properties computed and kept in {feat_file}, {time.time() - t0:.0f} s", flush=True)
    X, M = nine(EF, n_mol), nine(MF, n_mol)
    d = len(NAMES9)
    I = NAMES9.index

    c_exact = run_autocov(X, EXACT_STARTS, WINDOW_STEPS, energy, N_LAGS)
    c_model = run_autocov(M, MODEL_STARTS, WINDOW_STEPS, energy, N_LAGS)
    res = {"names": NAMES9, "stride_fs": STRIDE_FS, "runs": int(B), "window_ps": WINDOW_STEPS * DT_PS,
           "exact_windows_start_ps": [s * DT_PS for s in EXACT_STARTS], "model_windows_start_ps": [s * DT_PS for s in MODEL_STARTS],
           "area_up_to_ps": UPTO_PS, "lag_ps": (np.arange(N_LAGS + 1) * DT_PS).tolist(), "tested_on": args.tested_on,
           "files": {"exact": args.exact_feat, "rollout": args.rollout, "undo_result": args.undo_result}}

    # controls ------------------------------------------------------------------------------------------
    # must show nothing: exact against exact, one window per run each, as for the model
    c_a = run_autocov(X, EXACT_STARTS[:1], WINDOW_STEPS, energy, N_LAGS)
    c_b = run_autocov(X, EXACT_STARTS[-1:], WINDOW_STEPS, energy, N_LAGS)
    nothing = compare(c_a, c_b, args.n_boot, args.seed + 1)
    n_called = sum(v in ("model slower", "model faster") for v in nothing["verdict"])
    check("control, exact (50 to 100 ps) against exact (150 to 200 ps): at most one of nine reads slower or faster", n_called <= 1,
          "; ".join(f"{NAMES9[a]} {nothing['verdict'][a]}" for a in range(d)))
    # must show a difference: exact with every second step left out fades twice as fast per step
    Xh = X[:, ::2]
    c_half = run_autocov(Xh, (WINDOW_STEPS,), WINDOW_STEPS, energy, N_LAGS)
    faster = compare(c_exact, c_half, args.n_boot, args.seed + 2)
    check("control, exact with every second step left out reads 'faster' for the energy inside molecules",
          faster["verdict"][I("intra_energy_K")] == "model faster",
          f"fading time {faster['other']['fading_time_ps'][I('intra_energy_K')]:.3f} against {faster['exact']['fading_time_ps'][I('intra_energy_K')]:.3f} ps: {faster['verdict'][I('intra_energy_K')]}")
    res["controls"] = {"exact_against_exact": {"verdict": nothing["verdict"], "difference_ps": nothing["difference_ps"],
                                               "difference_standard_error": nothing["difference_standard_error"],
                                               "fading_time_first_window_ps": nothing["exact"]["fading_time_ps"],
                                               "fading_time_last_window_ps": nothing["other"]["fading_time_ps"]},
                       "every_second_step": {"verdict": faster["verdict"], "fading_time_ps": faster["other"]["fading_time_ps"],
                                             "difference_ps": faster["difference_ps"], "difference_standard_error": faster["difference_standard_error"]}}
    res["controls_pass"] = bool(ok)
    if not ok:
        res["note"] = "a control failed: nothing else is read"
        with open(args.out, "w") as fh:
            json.dump(res, fh)
        print(f"STOPPED: a control failed. written {args.out}")
        return 1

    # the comparison ------------------------------------------------------------------------------------
    main = compare(c_exact, c_model, args.n_boot, args.seed)
    res["exact"], res["model"] = main["exact"], main["other"]
    res["model_minus_exact_fading_time_ps"] = main["difference_ps"]
    res["model_minus_exact_standard_error"] = main["difference_standard_error"]
    res["verdict"] = main["verdict"]
    # the usual levels, for context: mean over the windows used (model minus exact is the model's long-run error)
    lev_e = np.mean([X[:, s:s + WINDOW_STEPS].mean(1) for s in EXACT_STARTS], 0)      # [B, d]
    lev_m = M[:, MODEL_STARTS[0]:MODEL_STARTS[0] + WINDOW_STEPS].mean(1)
    res["usual_level_exact"] = lev_e.mean(0).tolist()
    res["model_level_minus_exact"] = (lev_m - lev_e).mean(0).tolist()
    res["model_level_minus_exact_standard_error"] = ((lev_m - lev_e).std(0, ddof=1) / np.sqrt(B)).tolist()

    # robustness (reported; a verdict that changes is flagged) --------------------------------------------
    rob = {}
    for label, kind, es, ms, L in (("each run's own mean removed", "own_mean", EXACT_STARTS, MODEL_STARTS, WINDOW_STEPS),
                                   ("no common drift removed", "joint_no_trend", EXACT_STARTS, MODEL_STARTS, WINDOW_STEPS),
                                   ("model 75 to 100 ps only, windows of 25 ps", "joint",
                                    tuple(range(EXACT_STARTS[0], EXACT_STARTS[-1] + WINDOW_STEPS - 1562, 1562))[:6], (MODEL_STARTS[0] + 1563,), 1562)):
        r = compare(run_autocov(X, es, L, energy, N_LAGS, kind), run_autocov(M, ms, L, energy, N_LAGS, kind), max(args.n_boot // 5, 20), args.seed + 3)
        rob[label] = {"exact_fading_time_ps": r["exact"]["fading_time_ps"], "model_fading_time_ps": r["other"]["fading_time_ps"],
                      "difference_ps": r["difference_ps"], "difference_standard_error": r["difference_standard_error"], "verdict": r["verdict"],
                      "verdict_changed": [r["verdict"][a] != main["verdict"][a] for a in range(d)]}
    res["robustness"] = rob

    # cross-check against the direct measurement of the undo test -----------------------------------------
    if args.undo_result:
        U = json.load(open(args.undo_result))
        arms = ["vib_hot", "rot_cold"]
        lr_e = linear_response(EF, n_mol, arms, N_LAGS, n_boot=200, seed=0)                       # as the undo test's make step
        lr_m = linear_response(MF[:, MODEL_STARTS[0]:], n_mol, arms, N_LAGS, n_boot=200, seed=0)   # the model's run from 50 ps on
        stored = U.get("exact_read_off_natural_fluctuations", {})
        same = all(np.abs(np.array(stored[a]["mean"]) - lr_e[a][0]).max() < 1e-6 for a in arms) if stored else False
        print(("PASS  " if same else "NOTE  ") + "the prediction for exact dynamics computed here is the one stored in the undo test's result", flush=True)
        cc = {"prediction_for_exact_equals_the_stored_one": bool(same)}
        for runner, lr in (("exact", lr_e), ("model", lr_m)):
            cc[runner] = {}
            for a in arms:
                cc[runner][a] = cross_check(lr[a][0], lr[a][1], U[runner][a]["windows"], I(PRIMARY[a]))
                cc[runner][a]["predicted_curve"] = lr[a][0][:, I(PRIMARY[a])].tolist()
                cc[runner][a]["predicted_curve_standard_error"] = lr[a][1][:, I(PRIMARY[a])].tolist()
                cc[runner][a]["property"] = PRIMARY[a]
        cc["model_verdicts"] = ("confirmed by the direct test" if all(cc["model"][a]["reading"] == "confirmed" for a in arms)
                                else "not confirmed by the direct test")
        res["cross_check"] = cc

    with open(args.out, "w") as fh:
        json.dump(res, fh)
    # a table for the log
    print(f"\n{'property':16s} {'exact: half gone':>17s} {'fading time (ps)':>18s} {'model: half gone':>17s} {'fading time (ps)':>18s}   verdict")
    fmt = lambda h: "   not reached" if h is None else f"{h:11.3f} ps"   # noqa: E731
    for a in range(d):
        print(f"{NAMES9[a]:16s} {fmt(res['exact']['half_gone_ps'][a]):>17s} {res['exact']['fading_time_ps'][a]:9.3f} ({res['exact']['fading_time_standard_error'][a]:.3f}) "
              f"{fmt(res['model']['half_gone_ps'][a]):>17s} {res['model']['fading_time_ps'][a]:9.3f} ({res['model']['fading_time_standard_error'][a]:.3f})   "
              f"{res['verdict'][a]}  (difference {res['model_minus_exact_fading_time_ps'][a]:+.3f}, standard error {res['model_minus_exact_standard_error'][a]:.3f})")
    print("\nleft of the exact curve at 5 ps:", " ".join(f"{NAMES9[a]} {res['exact']['left_at_end_of_area'][a]:+.3f}" for a in range(d)))
    print("model level minus exact level:", " ".join(f"{NAMES9[a]} {res['model_level_minus_exact'][a]:+.2f}" for a in range(d)))
    for label, r in rob.items():
        print(f"robustness, {label}: verdicts changed for {[NAMES9[a] for a in range(d) if r['verdict_changed'][a]] or 'none'}")
        print("    exact / model fading time (ps):", " ".join(f"{NAMES9[a]} {r['exact_fading_time_ps'][a]:.2f}/{r['model_fading_time_ps'][a]:.2f}" for a in range(d)))
    if args.undo_result:
        for runner in ("exact", "model"):
            for a in ("vib_hot", "rot_cold"):
                c_ = res["cross_check"][runner][a]
                print(f"cross-check {runner} {a} ({c_['property']}): {c_['reading']}; " +
                      "; ".join(f"{w['from_ps']}-{w['to_ps']} ps predicted {w['predicted']:+.1f} direct {w['direct']:+.1f} ({w['difference_in_standard_errors']:+.1f} se)" for w in c_["windows"]))
        print("model verdicts:", res["cross_check"]["model_verdicts"])
    print(f"written {args.out}, {time.time() - t0:.0f} s")
    return 0


# ---------------------------------------------------------------- self-test (numpy only, made-up data)

def _made_up(rng, B, T, taus_steps, sd=30.0, level=300.0):
    """Series that fade at a known steady rate: x[t + 1] = phi x[t] + noise, one property per entry of taus_steps
    (phi = exp(-1 / tau)). Returns [B, T, d], started in the steady state."""
    phi = np.exp(-1.0 / np.asarray(taus_steps, float))
    x = rng.standard_normal((B, len(phi)))
    out = np.empty((B, T, len(phi)))
    for t in range(T):
        out[:, t] = x
        x = x * phi + rng.standard_normal(x.shape) * np.sqrt(1 - phi ** 2)
    return level + sd * out


def _known_time(tau_steps, upto_ps=UPTO_PS):
    n = int(round(upto_ps / DT_PS))
    F = np.exp(-np.arange(n + 1) / tau_steps)
    return (F.sum() - 0.5 * (F[0] + F[n])) * DT_PS


def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(("PASS  " if cond else "FAIL  ") + name + ("  " + detail if detail else ""))

    rng = np.random.default_rng(0)
    taus = [12.5, 125.0]                                  # fading at 0.2 ps and at 2 ps
    known = np.array([_known_time(t) for t in taus])
    # 1. known answer, many runs so that the estimate's own noise is far below the 5% asked for
    B, T = 200, 3 * WINDOW_STEPS
    Y = _made_up(rng, B, T, taus)
    energy = rng.standard_normal(B)
    starts = (0, WINDOW_STEPS, 2 * WINDOW_STEPS)
    c = run_autocov(Y, starts, WINDOW_STEPS, energy, N_LAGS)
    F = fading(c)
    ft = fading_time(F)
    check("made-up series that fade at 0.2 ps and at 2 ps: fading times within 5% of the known ones",
          (np.abs(ft / known - 1) < 0.05).all(), f"{np.round(ft, 4)} against {np.round(known, 4)} ps")
    lag = np.arange(N_LAGS + 1)
    check("... and the curves follow the known ones (within 0.03 everywhere up to 5 ps)",
          all(np.abs(F[:313, k] - np.exp(-lag[:313] / taus[k])).max() < 0.03 for k in range(2)),
          f"largest differences {[round(float(np.abs(F[:313, k] - np.exp(-lag[:313] / taus[k])).max()), 4) for k in range(2)]}")
    hg = half_gone(F)
    # the curve is known to 0.03 (above) and falls by 0.5 / tau per step where it crosses 0.5: so to within 0.06 tau + 1 steps
    check("half gone after: the first step at or below 0.5, as close as the curve's accuracy allows",
          all(abs(hg[k] / DT_PS - np.ceil(taus[k] * np.log(2))) <= 0.06 * taus[k] + 1 for k in range(2)),
          f"{hg} ps against {[float(np.ceil(t * np.log(2)) * DT_PS) for t in taus]}")
    # 2. levels that depend on the run's energy, and a drift common to all runs, change nothing
    t_ = np.arange(T)
    Y2 = Y + 40.0 * energy[:, None, None] + 150.0 * (t_ / T)[None, :, None]
    ft2 = fading_time(fading(run_autocov(Y2, starts, WINDOW_STEPS, energy, N_LAGS)))
    check("levels that depend on the run's energy and a common drift do not change the fading times (within 2%)",
          (np.abs(ft2 / ft - 1) < 0.02).all(), f"{np.round(ft2, 4)} against {np.round(ft, 4)}")
    ft_nt = fading_time(fading(run_autocov(Y2, starts, WINDOW_STEPS, energy, N_LAGS, "joint_no_trend")))
    check("... and without removing the drift the slow one comes out longer (the drift is counted as memory)", ft_nt[1] > ft2[1] * 1.02,
          f"{ft_nt[1]:.4f} against {ft2[1]:.4f}")
    # 3. the bias that made the card change: each run's own mean removed reads the slow property low
    ft_own = fading_time(fading(run_autocov(Y, starts, WINDOW_STEPS, energy, N_LAGS, "own_mean")))
    # (it lowers the curve by a small amount at every lag, and the fading time sums the curve over 5 ps, so the
    # property that fades fast reads low as well)
    check("each run's own mean removed: both properties read more than 8% low",
          ft_own[1] < 0.92 * known[1] and ft_own[0] < 0.92 * known[0], f"{np.round(ft_own, 4)} against {np.round(known, 4)}")
    # 4. the rule: a series twice as slow reads slower, twice as fast reads faster, the same reads about the same
    Bm = 28
    base = _made_up(rng, Bm, 4 * WINDOW_STEPS, [125.0, 125.0, 125.0])
    en = rng.standard_normal(Bm)
    ce = run_autocov(base, (WINDOW_STEPS, 2 * WINDOW_STEPS, 3 * WINDOW_STEPS), WINDOW_STEPS, en, N_LAGS)
    other = np.concatenate([_made_up(rng, Bm, 2 * WINDOW_STEPS, [250.0]), _made_up(rng, Bm, 2 * WINDOW_STEPS, [62.5]),
                            _made_up(rng, Bm, 2 * WINDOW_STEPS, [125.0])], -1)
    co = run_autocov(other, (WINDOW_STEPS,), WINDOW_STEPS, en, N_LAGS)
    r = compare(ce, co, 300, 1)
    check("28 runs, one window: twice as slow reads 'model slower', twice as fast 'model faster'",
          r["verdict"][0] == "model slower" and r["verdict"][1] == "model faster", str(r["verdict"]))
    check("... and the same rate does not read slower or faster", r["verdict"][2] in ("about the same", "unclear"), r["verdict"][2])
    check("verdict: the four cases of the rule and a not-finite value",
          verdict(1.0, 0.4, 2.0) == "model slower" and verdict(-1.0, 0.4, 2.0) == "model faster" and verdict(0.1, 0.2, 2.0) == "about the same"
          and verdict(0.3, 0.3, 2.0) == "unclear" and verdict(float("nan"), 0.1, 2.0) == "unclear")
    # 5. the pieces
    x = np.arange(6.0)[None, :, None] * np.ones((2, 1, 1))
    check("autocov: mean over t of x[t + n] x[t]", np.allclose(autocov(x, 2)[0, :, 0], [np.mean(np.arange(6.0) ** 2), np.mean(np.arange(1, 6.0) * np.arange(5.0)), np.mean(np.arange(2, 6.0) * np.arange(4.0))]))
    check("fading time: the area under a curve that is 1 everywhere is the length summed (312 steps, 4.992 ps)",
          abs(fading_time(np.ones((N_LAGS + 1, 1)))[0] - int(round(UPTO_PS / DT_PS)) * DT_PS) < 1e-9 and int(round(UPTO_PS / DT_PS)) == 312)
    flat = np.ones((N_LAGS + 1, 1))
    check("half gone after: never below 0.5 gives nan", np.isnan(half_gone(flat)[0]))
    W = rng.standard_normal((5, 400, 2)) + 7.0 + 3.0 * np.arange(5.0)[:, None, None]
    Dj = centre_joint(W, np.arange(5.0))
    check("centre_joint: removes the level, the dependence on energy and the common trend (their fit on what is left is zero)",
          abs(Dj.mean()) < 1e-9 and abs((Dj.mean(1) * (np.arange(5.0) - 2)[:, None]).sum()) < 1e-6 and abs((Dj.mean(0) * (np.arange(400) - 199.5)[:, None]).sum()) < 1e-6)
    check("window_mean: the lags with a <= time < b", abs(window_mean(np.arange(N_LAGS + 1.0), 0.25, 0.5) - np.mean(np.arange(16, 32))) < 1e-9,
          f"{window_mean(np.arange(N_LAGS + 1.0), 0.25, 0.5)}")
    # 6. the cross-check: agreement reads confirmed, a curve twice as slow does not
    lagps = np.arange(N_LAGS + 1) * DT_PS
    pm = np.zeros((N_LAGS + 1, 9)); pm[:, 8] = 90 * np.exp(-lagps / 2.0)
    ps = np.full((N_LAGS + 1, 9), 2.0)
    mk = lambda tau: [{"from_ps": a, "to_ps": b, "mean": [0] * 8 + [window_mean(90 * np.exp(-lagps / tau), a, b)], "standard_error": [0] * 8 + [5.0]}  # noqa: E731
                      for a, b in [(0.0, 0.25)] + CROSS_WINDOWS_PS]
    check("cross-check: the same curve reads 'confirmed', one twice as slow 'not confirmed'",
          cross_check(pm, ps, mk(2.0), 8)["reading"] == "confirmed" and cross_check(pm, ps, mk(4.0), 8)["reading"] == "not confirmed",
          f"{cross_check(pm, ps, mk(4.0), 8)['windows_off_by_more_than_two_standard_errors']} of 4 windows off for the slow one")
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["run"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--exact_feat", help="the properties file of the saved exact runs (exact_features.npz)")
    ap.add_argument("--rollout", help="the saved model rollout with every step")
    ap.add_argument("--undo_result", help="result.json of the undo test, for the cross-check (optional)")
    ap.add_argument("--out", help="result file (json)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tested_on", default="the 28 water test runs (same liquid as training, runs never seen): exact curves from exact dynamics; "
                    "model curves from flashmd_water16_scratch's own states 50 to 100 ps into its rollout (one seed, energy correction, no thermostat)")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    assert args.mode == "run", "give a mode (run) or --selftest"
    sys.exit(mode_run(args))


if __name__ == "__main__":
    main()
