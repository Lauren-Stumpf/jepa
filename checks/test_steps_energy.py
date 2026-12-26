"""
Tests of eval/steps_energy_organic.py (R16) on made-up molecules and made-up models with known answers.
No model and no PET-MAD: the molecules are those of checks/test_steps_measure.py (a heavy atom at the origin with
three hydrogens, each swinging along its own axis like a spring), whose true path keeps the energy of a potential
that is written down here; the "models" are the true path with known changes. The workers of the real pool are
started once in their made-up-potential mode (--stub) to test what is sent to them and what comes back.

  python checks/test_steps_energy.py
"""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
import test_steps_measure as tm  # noqa: E402
from eval import vibrations as vb  # noqa: E402
from eval import vib_cycle_times as ct  # noqa: E402
from eval import steps_analyse_organic as sa  # noqa: E402
from eval import steps_energy_organic as se  # noqa: E402
from eval import steps_run_organic as sr  # noqa: E402

ALL, UNSEEN = "all molecules", "molecules never seen in training"
INTACT, EVERY = "rollouts intact at that step", "all rollouts that are numbers"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def check(text, cond):
    print(("PASS  " if cond else "FAIL  ") + text)
    return bool(cond)


def world(rng, **kw):
    """The molecules of test_steps_measure, each start with a box of its own size so that a state names its start."""
    z, cyc, ph = tm.world(rng, **kw)
    S = z["numbers"].shape[0]
    z["cells"] = np.stack([np.eye(3) * (40.0 + 0.01 * s) for s in range(S)])
    return z, cyc, ph


class WorldPotential:
    """In place of the pool of workers: the potential under which the made-up true path keeps its energy. Every
    hydrogen is on a spring along its own axis: V = sum over the three bonds of 1/2 k (x - D0)^2 with
    k = m (2 pi / cycle time)^2."""

    def __init__(self, cyc):
        self.k = ct.MASS[1] * (vb.TWO_PI / (cyc * vb.FS)) ** 2             # [S, 3] eV per A^2
        self.calls, self.states, self.last_energies = 0, 0, None

    def energy(self, s, q):
        return float(sum(0.5 * self.k[s, b] * (q[1 + b, b] - tm.D0) ** 2 for b in range(3)))

    def __call__(self, states, n_raw):
        assert n_raw == 0, "the energy code may only ask for 0 steps"
        self.calls += 1; self.states += len(states)
        out = []
        for st, q, p in states:
            s = int(round((st["cell"][0, 0] - 40.0) / 0.01))
            assert np.isfinite(q).all() and np.abs(q).max() < 60.0 and q.shape == (4, 3) and p.shape == (4, 3) and (p == 0).all() and list(st["numbers"]) in ([6, 1, 1, 1], [7, 1, 1, 1])
            out.append(self.energy(s, q))
        self.last_energies = out
        return [q for _, q, _ in states], [p for _, _, p in states]


def plain(z, cyc, ph, step, rng, **kw):
    """A made-up model without any error: its file holds the true path."""
    return tm.fake_run(z, cyc, ph, step, "none", 0.0, rng, **kw)


def positions(run):
    return run["roll_q0"][:, None] + run["roll_dq"].astype(np.float64)


def put(run, RQ=None, RP=None):
    if RQ is not None:
        run["roll_q0"] = RQ[:, 0].copy(); run["roll_dq"] = (RQ - RQ[:, :1]).astype(np.float32)
    if RP is not None:
        run["roll_p"] = RP.astype(np.float32)
    return run


def main():
    ok = True
    rng = np.random.default_rng(3)
    quiet = lambda *a, **k: None      # noqa: E731
    z, cyc, ph = world(rng)
    S = z["numbers"].shape[0]
    i0 = int(np.argmin(np.abs(tm.TIMES)))
    mol_of_start = np.arange(S) // 3
    unseen_start = mol_of_start % 2 == 1
    unit = 1.5 * se.KB * 4
    ok &= check("the masses of the energy code are those of the made-up path, and its Boltzmann constant is in eV per K",
                se.MASS == ct.MASS and abs(se.KB - 8.617333262e-5) < 1e-15)
    ok &= check("the limits in the code are the ones written on the card: a start is left out from 10 K, at most 5 starts, pooled change below 0.5 K, not sent beyond 50 A, read every 4 fs, compared at 180 fs, "
                "after 10 steps, the bins of the stretch, at least 8 molecules, intact within 0.5 A, the pairs compared, the steps of the trend, the two C-H types, the step in line and its neighbours",
                se.TRUTH_START_LIMIT_K == 10.0 and se.TRUTH_MAY_FAIL == 5 and se.TRUTH_POOLED_LIMIT_K == 0.5 and se.FAR_A == 50.0 and se.READ_EVERY_FS == 4.0 and se.AT_FS == 180.0 and se.STRETCH_AFTER_STEPS == 10
                and se.STRETCH_EDGES_A == (-0.08, -0.05, -0.03, -0.015, -0.005, 0.005, 0.015, 0.03, 0.05, 0.08) and sa.MIN_MOLECULES == 8 and sa.BROKEN_A == 0.5 and se.LATE_FS == 180.0
                and se.COMPARE == (("32 fs", "8 fs"), ("64 fs", "8 fs"), ("1 fs", "8 fs"), ("1 fs, predicts the change of momentum", "1 fs")) and se.TREND_STEPS == (4.0, 16.0)
                and se.TYPE_PAIR == ("C3-H1", "C4-H1") and se.IN_LINE_ENERGY == (12.0, 9.0, 15.0, 180.0))

    # ================================================================ small pieces
    D5 = {"mols": np.arange(5), "draws": np.random.default_rng(0).integers(0, 5, size=(400, 5))}
    num5, den5 = np.array([1.0, 2.0, 0.0, 4.0, 5.0]), np.array([2.0, 2.0, 0.0, 1.0, 5.0])
    v, u, m = se.ratio(num5, den5, D5)
    by_hand = [num5[d].sum() / den5[d].sum() for d in D5["draws"] if den5[d].sum() > 0]
    ok &= check(f"ratio: sum over molecules of the upper numbers divided by the sum of the lower ones ({float(v):.6f}; by hand {12 / 10:.6f}), its spread over the drawings with plain loops "
                f"({float(u):.6f}; by hand {np.std(by_hand, ddof=1):.6f}), and {int(m)} molecules with something below the line",
                abs(float(v) - 1.2) < 1e-12 and abs(float(u) - np.std(by_hand, ddof=1)) < 1e-12 and int(m) == 4)
    v2, u2, _ = se.ratio(np.stack([num5, 4 * num5]), np.stack([den5, den5]), D5, root=True)
    ok &= check("ratio on two rows at once, with the square root: the rows' own values, and the second row twice the first",
                abs(v2[0] - np.sqrt(1.2)) < 1e-12 and abs(v2[1] - 2 * np.sqrt(1.2)) < 1e-12 and abs(u2[1] - 2 * u2[0]) < 1e-12)
    vn, un, mn = se.ratio(np.zeros(5), np.zeros(5), D5)
    ok &= check("ratio with nothing below the line: no value and no uncertainty", np.isnan(vn) and np.isnan(un) and int(mn) == 0)
    ok &= check("which steps are read for the energy: every 4th of a 1 fs model, every 2nd of a 2 fs model, every step from 4 fs on",
                se.read_steps(1.0, 301)[0] == 4 and list(se.read_steps(1.0, 13)[1]) == [0, 4, 8, 12] and se.read_steps(2.0, 9)[0] == 2 and se.read_steps(4.0, 5)[0] == 1
                and list(se.read_steps(12.0, 4)[1]) == [0, 1, 2, 3] and se.read_steps(64.0, 5)[0] == 1)
    ok &= check("the step closest to 180 fs: 180 of a 1 fs model, 15 of a 12 fs model, 11 of a 16 fs model (176 fs), 3 of a 64 fs model (192 fs); none if the rollout is shorter",
                se.late_step(1.0, 301) == 180 and se.late_step(12.0, 26) == 15 and se.late_step(16.0, 19) == 11 and se.late_step(64.0, 5) == 3 and se.late_step(64.0, 3) is None)

    wm_v = np.array([5.0, -1.0, 3.0, 100.0, 2.0])
    reps = np.array([[1, 1, 1, 1, 1], [2, 0, 1, 0, 1], [0, 0, 0, 3, 0], [0, 0, 0, 0, 0], [1, 3, 0, 0, 2]])
    hand_m = [np.median(np.repeat(wm_v, r)) if r.sum() else np.nan for r in reps]
    got_m = se.weighted_median(wm_v, reps)
    ok &= check(f"the median of values that count a whole number of times each is numpy's median of the values written out that often: {got_m.tolist()} (by hand {hand_m}); nothing counted: no number; "
                f"one row alone: {float(se.weighted_median(wm_v, reps[4])):g}",
                np.allclose(got_m[[0, 1, 2, 4]], np.array(hand_m)[[0, 1, 2, 4]]) and np.isnan(got_m[3]) and float(se.weighted_median(wm_v, reps[4])) == hand_m[4] and hand_m[0] == 3.0 and hand_m[1] == 4.0)
    rng_m = np.random.default_rng(8)
    vv = rng_m.normal(size=37); ww = rng_m.integers(0, 4, size=(200, 37))
    ok &= check("the same on 200 random rows of counts over 37 values", np.allclose(se.weighted_median(vv, ww), [np.median(np.repeat(vv, w)) for w in ww]))
    sm = {"time_fs": np.array([0.0, 8.0, 16.0]), "den": np.array([[2.0, 2.0], [2.0, 4.0], [1.0, 1.0]]), "total": np.array([[0.0, 0.0], [2.0, 8.0], [4.0, -1.0]])}
    both = np.array([0, 1])
    v8, u8 = se.at_time(sm, "total", 8.0, both); v10, u10 = se.at_time(sm, "total", 10.0, both); v10b, _ = se.at_time(sm, "total", 10.0, np.array([[0, 0], [1, 1], [0, 1]]))
    ok &= check(f"a model's pooled value at a time: at a state it has (8 fs: {v8:g}, by hand (2 + 8) / (2 + 4)), and between two states on the straight line between their pooled values "
                f"(10 fs: {v10:g}, by hand 0.75 x 10/6 + 0.25 x 3/2 from the states at {u10}); for three sets of molecules at once {np.round(v10b, 4).tolist()}; outside the rollout: none",
                abs(v8 - 10 / 6) < 1e-12 and u8 == [8.0] and abs(v10 - (0.75 * 10 / 6 + 0.25 * 1.5)) < 1e-12 and u10 == [8.0, 16.0]
                and np.allclose(v10b, [0.75 * 1.0 + 0.25 * 4.0, 0.75 * 2.0 + 0.25 * (-1.0), v10]) and se.at_time(sm, "total", 16.5, both) == (None, []) and se.at_time(sm, "total", 16.0, both)[1] == [16.0])

    # ================================================================ error against stretch: the table
    mol6 = np.array([0, 0, 1, 1, 2, 2])
    D3 = {"mols": np.arange(3), "draws": np.random.default_rng(1).integers(0, 3, size=(300, 3))}
    xs = np.array([[-0.09, -0.06, -0.02, 0.0, 0.02, 0.06], [-0.05, -0.031, 0.004, 0.005, 0.049, 0.09], [np.nan, -0.01, 0.01, 0.03, 0.05, 0.08]])
    es = -0.1 * xs + 0.002
    es[1, 5] = np.nan                                                        # a value without an error is left out
    tab = se.stretch_table(xs, es, mol6, 3, D3)
    counts = [r["values"] for r in tab["bins"]]
    ok &= check(f"stretch table, bins: a value on an edge goes to the bin above it (counts {counts}; by hand [1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 1]), values that are not numbers in the stretch or in the error are left out "
                f"({tab['values']} of 18 values)",
                counts == [1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 1] and tab["values"] == 16 and tab["bins"][0]["from_A"] is None and tab["bins"][0]["to_A"] == -0.08
                and tab["bins"][-1]["from_A"] == 0.08 and tab["bins"][-1]["to_A"] is None and tab["bins"][2]["from_A"] == -0.05 and tab["bins"][2]["to_A"] == -0.03)
    b2 = tab["bins"][2]                                                      # -0.05 <= x < -0.03: the values -0.05 and -0.031
    ok &= check(f"stretch table, one bin by hand: mean stretch {b2['stretch_A']:.5f} (by hand {(-0.05 - 0.031) / 2:.5f}), mean error {b2['error_mean_A']:.6f} (by hand {0.1 * 0.0405 + 0.002:.6f}), "
                f"size {b2['error_size_A']:.6f} (by hand {np.sqrt((0.007 ** 2 + 0.0051 ** 2) / 2):.6f}), both values in {b2['molecules']} molecule; the bin from 0.03 to 0.05 A holds values of {tab['bins'][8]['molecules']} molecules",
                abs(b2["stretch_A"] + 0.0405) < 1e-12 and abs(b2["error_mean_A"] - 0.00605) < 1e-12 and abs(b2["error_size_A"] - np.sqrt((0.007 ** 2 + 0.0051 ** 2) / 2)) < 1e-12 and b2["molecules"] == 1 and tab["bins"][8]["molecules"] == 2)
    ok &= check(f"stretch table, slope: errors made as -0.1 x stretch + 0.002 give the slope {tab['slope_A_per_A']:.6f} with uncertainty {tab['slope_uncertainty']:.1e}",
                abs(tab["slope_A_per_A"] + 0.1) < 1e-9 and tab["slope_uncertainty"] < 1e-9)
    noise = np.random.default_rng(5).normal(size=xs.shape) * 0.003
    tab2 = se.stretch_table(xs, es + noise, mol6, 3, D3)
    good = np.isfinite(xs) & np.isfinite(es)

    def hand_slope(mols):
        w = np.array([np.sum(mols == mm) for mm in mol6], float)[None, :] * good
        X, E = np.where(good, xs, 0.0), np.where(good, es + noise, 0.0)
        N = w.sum(); mx, me = (w * X).sum() / N, (w * E).sum() / N
        return (w * (X - mx) * (E - me)).sum() / (w * (X - mx) ** 2).sum()
    hs = [hand_slope(d) for d in D3["draws"]]
    hs = [h for h in hs if np.isfinite(h)]
    ok &= check(f"stretch table, slope with scatter: {tab2['slope_A_per_A']:.5f} (by hand as covariance over variance {hand_slope(np.arange(3)):.5f}); uncertainty {tab2['slope_uncertainty']:.5f} "
                f"(by hand over the same drawings, a molecule drawn twice counting twice, {np.std(hs, ddof=1):.5f})",
                abs(tab2["slope_A_per_A"] - hand_slope(np.arange(3))) < 1e-10 and abs(tab2["slope_uncertainty"] - np.std(hs, ddof=1)) < 1e-10)
    gx, gm = xs[good], (xs + es + noise)[good]                               # the true stretch and the model's stretch (true + error) of the values used
    hand_three = lambda w: (np.sqrt(np.cov(gm, aweights=w, ddof=0) / np.cov(gx, aweights=w, ddof=0)), np.cov(gm, gx, aweights=w, ddof=0)[0, 1] / np.sqrt(np.cov(gm, aweights=w, ddof=0) * np.cov(gx, aweights=w, ddof=0)))   # noqa: E731
    w_all = np.ones(good.sum())
    hsw, hst = hand_three(w_all)
    gmol = np.broadcast_to(mol6[None, :], xs.shape)[good]
    hd = [hand_three(np.array([np.sum(d == mm) for mm in gmol], float)) for d in D3["draws"] if len(set(d.tolist()) & set(gmol.tolist())) > 0]
    hd = np.array([v for v in hd if np.isfinite(v).all()])
    ok &= check(f"stretch table, the two parts of the slope with scatter: swing of the model over the true swing {tab2['swing_of_model_over_true']:.5f} (by hand, spread of true stretch + error over spread of true stretch, {hsw:.5f}), "
                f"in step {tab2['in_step']:.5f} (by hand, their correlation, {hst:.5f}); slope + 1 = swing x in step ({tab2['slope_A_per_A'] + 1:.5f} = {tab2['swing_of_model_over_true'] * tab2['in_step']:.5f}); "
                f"uncertainties {tab2['swing_uncertainty']:.5f} and {tab2['in_step_uncertainty']:.5f} (by hand over the same drawings {np.std(hd[:, 0], ddof=1):.5f} and {np.std(hd[:, 1], ddof=1):.5f})",
                abs(tab2["swing_of_model_over_true"] - hsw) < 1e-10 and abs(tab2["in_step"] - hst) < 1e-10 and abs(tab2["slope_A_per_A"] + 1 - tab2["swing_of_model_over_true"] * tab2["in_step"]) < 1e-10
                and abs(tab2["swing_uncertainty"] - np.std(hd[:, 0], ddof=1)) < 1e-9 and abs(tab2["in_step_uncertainty"] - np.std(hd[:, 1], ddof=1)) < 1e-9 and 0.5 < hsw < 1.5 and hst < 0.9999)
    ok &= check(f"stretch table without scatter (error = -0.1 x stretch + 0.002): the model swings 0.9 of the true swing ({tab['swing_of_model_over_true']:.6f}) exactly in step ({tab['in_step']:.6f})",
                abs(tab["swing_of_model_over_true"] - 0.9) < 1e-9 and abs(tab["in_step"] - 1.0) < 1e-9)
    b8 = tab2["bins"][8]                                                     # 0.03 <= x < 0.05: one value of molecule 2 and one of molecule 1

    def hand_bin(mols):
        w = np.array([np.sum(mols == mm) for mm in mol6], float)[None, :] * (good & (xs >= 0.03) & (xs < 0.05))
        return (w * np.where(good, es + noise, 0.0)).sum() / w.sum() if w.sum() > 0 else np.nan
    hb = [hand_bin(d) for d in D3["draws"]]
    hb = [h for h in hb if np.isfinite(h)]
    ok &= check(f"stretch table, a bin's uncertainty by hand over the same drawings (drawings without a value in the bin left out): {b8['error_mean_uncertainty_A']:.6f} (by hand {np.std(hb, ddof=1):.6f})",
                abs(b8["error_mean_A"] - hand_bin(np.arange(3))) < 1e-12 and abs(b8["error_mean_uncertainty_A"] - np.std(hb, ddof=1)) < 1e-12 and np.std(hb, ddof=1) > 1e-5)

    # ================================================================ the stage "bonds" on the made-up molecules
    c_shrink = 0.2

    def shrinking(step):
        """A model that makes every swing smaller: its bond is c x the true bond's stretch too short, in single steps and in rollouts."""
        r = plain(z, cyc, ph, step, rng)
        per = int(step); RQ = positions(r); K1 = RQ.shape[1]
        for a, ts in enumerate(tm.START_TIMES):
            for k in range(1, K1):
                for b in range(3):
                    x = z["q"][i0 + int(ts) + k * per, :, 1 + b, b]
                    RQ[a, k, :, 1 + b, b] = x - c_shrink * (x - z["q"][:, :, 1 + b, b].mean(0))
        put(r, RQ=RQ)
        for i, t in enumerate(tm.ONE_TIMES):
            for b in range(3):
                x = z["q"][i0 + int(t) + per, :, 1 + b, b]
                r["one_q"][i, :, 1 + b, b] = x - c_shrink * (x - z["q"][:, :, 1 + b, b].mean(0))
        return r

    broken12 = plain(z, cyc, ph, 12, rng, broken=(4, 30))                    # starts 4 and 30: bond 0 is 1 A off from step 3 on
    RQb = positions(broken12)
    RQb[2, 5:, 7] = np.nan                                                   # start 7, third start time: not a number from step 5 on
    RQb[1, 6:, 100, 2, 1] += 0.7; RQb[1, 6:, 100, 3, 2] -= 0.9               # start 100 (a nitrogen), second start time: two bonds beyond the limit at step 6
    put(broken12, RQ=RQb)
    runs_b = [shrinking(4), shrinking(12), plain(z, cyc, ph, 64, rng)]
    out_b = se.bonds_analysis(z, runs_b, workers=1, n_draws=300, log=quiet)
    json.dumps(out_b, allow_nan=False)
    T = sa.prepare_truth(z, [4.0, 11.0, 12.0, 64.0], tm.START_TIMES, 1, quiet)
    usual = np.concatenate([T["X"][s].mean(0) for s in range(S)])
    X_all = np.concatenate([T["X"][s] for s in range(S)], axis=1)            # [times, bonds]
    sets12 = se.stretch_inputs(runs_b[1], T, *[sa.bond_errors(runs_b[1], z, T)[i] for i in (0, 2)])
    x1, e1, up1 = sets12["one step from a true state"]
    xk, ek, upk = sets12["after 10 steps of a rollout"]
    bond, i_one, a_k = 40, 3, 2                                              # one bond, one single-step time (15 fs), one start time (6 fs)
    s_b, b_b = bond // 3, bond % 3
    t1 = tm.ONE_TIMES[i_one] + 12; tk = tm.START_TIMES[a_k] + 120
    hx1 = tm.D0 + tm.SWING * np.cos(vb.TWO_PI * (t1 / cyc[s_b, b_b] + ph[s_b, b_b])) - usual[bond]
    hxk = tm.D0 + tm.SWING * np.cos(vb.TWO_PI * (tk / cyc[s_b, b_b] + ph[s_b, b_b])) - usual[bond]
    ok &= check(f"stretch of a bond where a single step lands (15 fs + one 12 fs step): {x1[i_one, bond]:+.6f} A (by hand from the bond's formula {hx1:+.6f}); where step 10 of a rollout from 6 fs lands (126 fs): "
                f"{xk[a_k, bond]:+.6f} A (by hand {hxk:+.6f}); the usual length is the mean over the whole true path ({usual[bond]:.5f} A, not exactly {tm.D0})",
                abs(x1[i_one, bond] - hx1) < 1e-9 and abs(xk[a_k, bond] - hxk) < 1e-9 and abs(usual[bond] - tm.D0) > 1e-6 and x1.shape == (len(tm.ONE_TIMES), 3 * S) and xk.shape == (4, 3 * S))
    rising = -np.sin(vb.TWO_PI * ((tm.ONE_TIMES[:, None] + 12) / cyc.reshape(-1)[None, :] + ph.reshape(-1)[None, :])) > 0
    ok &= check(f"'the true bond is getting longer' where a single step lands agrees with the sign of the bond's true rate there in {int((up1 == rising).sum())} of {up1.size} cases "
                "(the code compares the lengths 1 fs before and after; the two differ only within 1 fs of a turning point)",
                (up1 == rising).mean() > 0.9 and 0.3 < up1.mean() < 0.7)
    ok &= check("the errors handed on are those of the model: after one step and after 10 steps -0.2 x the stretch for every bond",
                np.allclose(e1, -c_shrink * x1, atol=1e-6) and np.allclose(ek, -c_shrink * xk, atol=1e-6))
    for label in ("4 fs", "12 fs"):
        for set_name in ("one step from a true state", "after 10 steps of a rollout"):
            blk = out_b["models"][label]["error_against_stretch"][ALL][set_name]
            slopes = [blk[kind][which]["slope_A_per_A"] for kind in ("C-H", "N-H") for which in ("all moments", "the true bond is getting longer", "the true bond is getting shorter")]
            swings = [blk[kind]["all moments"]["swing_of_model_over_true"] for kind in ("C-H", "N-H")]
            steps_ = [blk[kind]["all moments"]["in_step"] for kind in ("C-H", "N-H")]
            ok &= check(f"a model that makes every swing smaller by 0.2 of the stretch, {label}, {set_name}: slopes {[round(v, 4) for v in slopes]} for C-H and N-H (all moments, getting longer, getting shorter); "
                        f"swing {[round(v, 4) for v in swings]}, in step {[round(v, 4) for v in steps_]}",
                        all(abs(v + c_shrink) < 2e-4 for v in slopes) and blk["O-H"]["all moments"]["values"] == 0 and blk[sa.HEAVY]["all moments"]["slope_A_per_A"] is None
                        and all(abs(v - 0.8) < 2e-4 for v in swings) and all(abs(v - 1.0) < 1e-6 for v in steps_) and blk["O-H"]["all moments"]["swing_of_model_over_true"] is None)
    blk = out_b["models"]["12 fs"]["error_against_stretch"]
    ch = blk[ALL]["one step from a true state"]["C-H"]
    sel_ch = T["kind"] == "C-H"
    in_bin = sel_ch[None, :] & (x1 >= 0.03) & (x1 < 0.05)
    ok &= check(f"12 fs, single steps, C-H, the bin from 0.03 to 0.05 A: {ch['all moments']['bins'][8]['values']} values (by hand {int(in_bin.sum())}), mean error {ch['all moments']['bins'][8]['error_mean_A']:.6f} A "
                f"(by hand {e1[in_bin].mean():.6f}); getting longer and getting shorter together hold all of them",
                ch["all moments"]["bins"][8]["values"] == int(in_bin.sum()) and abs(ch["all moments"]["bins"][8]["error_mean_A"] - e1[in_bin].mean()) < 1e-9
                and ch["the true bond is getting longer"]["bins"][8]["values"] == int((in_bin & up1).sum()) and ch["the true bond is getting shorter"]["bins"][8]["values"] == int((in_bin & ~up1).sum())
                and ch["bonds"] == 270 and ch["all moments"]["molecules"] == 30 and ch["all moments"]["values"] == 270 * len(tm.ONE_TIMES))
    chu = blk[UNSEEN]["one step from a true state"]["C-H"]["all moments"]
    unseen_bond = (np.arange(3 * S) // 9) % 2 == 1
    ok &= check(f"the molecules never seen: {chu['values']} values in {chu['molecules']} molecules (by hand {int((sel_ch & unseen_bond).sum()) * len(tm.ONE_TIMES)} in 15); size of the error {chu['error_size_A']:.6f} A "
                f"(by hand {np.sqrt((e1[:, sel_ch & unseen_bond] ** 2).mean()):.6f})",
                chu["values"] == int((sel_ch & unseen_bond).sum()) * len(tm.ONE_TIMES) and chu["molecules"] == 15 and abs(chu["error_size_A"] - np.sqrt((e1[:, sel_ch & unseen_bond] ** 2).mean())) < 1e-9)
    ok &= check("the 64 fs model, which has 4 steps, has single steps and no set 'after 10 steps'; its errors are zero",
                list(out_b["models"]["64 fs"]["error_against_stretch"][ALL]) == ["one step from a true state"]
                and out_b["models"]["64 fs"]["error_against_stretch"][ALL]["one step from a true state"]["C-H"]["all moments"]["error_size_A"] < 1e-9)

    # ---- by type of bond
    ty = out_b["models"]["12 fs"]["error_by_type_of_bond"]
    err12, intact12, one12, _ = sa.bond_errors(runs_b[1], z, T)
    c3, n3 = ty["by_molecules"][ALL]["C3-H1"], ty["by_molecules"][ALL]["N3-H1"]
    sel_n = T["name"] == "N3-H1"
    ok &= check(f"by type, 12 fs: the made-up molecules hold the types {sorted(ty['by_molecules'][ALL])}; C3-H1 has {c3['bonds']} bonds in {c3['molecules']} molecules, N3-H1 {n3['bonds']} in {n3['molecules']}; "
                f"read at {ty['read_at_fs']:g} fs",
                sorted(ty["by_molecules"][ALL]) == ["C3-H1", "N3-H1"] and c3["bonds"] == 270 and c3["molecules"] == 30 and n3["bonds"] == 162 and n3["molecules"] == 18 and ty["read_at_fs"] == 180.0
                and c3["kind"] == "C-H" and n3["kind"] == "N-H" and out_b["bond_types_in_the_test_molecules"] == {"C3-H1": 270, "N3-H1": 162} and out_b["bond_types_in_the_training_frames"] is None)
    ok &= check(f"by type, the errors by hand: N3-H1 after one step {n3['one_step']['error_A']:.6f} A ({tm.rms(one12[:, sel_n]):.6f}), after 10 steps {n3['after_10_steps']['error_A']:.6f} ({tm.rms(err12[:, 10][:, sel_n]):.6f}), "
                f"at 180 fs {n3['at_about_180_fs']['error_A']:.6f} ({tm.rms(err12[:, 15][:, sel_n]):.6f}); C3-H1 among the never seen after 10 steps "
                f"{ty['by_molecules'][UNSEEN]['C3-H1']['after_10_steps']['error_A']:.6f} ({tm.rms(err12[:, 10][:, sel_ch & unseen_bond]):.6f})",
                abs(n3["one_step"]["error_A"] - tm.rms(one12[:, sel_n])) < 1e-9 and abs(n3["after_10_steps"]["error_A"] - tm.rms(err12[:, 10][:, sel_n])) < 1e-9
                and abs(n3["at_about_180_fs"]["error_A"] - tm.rms(err12[:, 15][:, sel_n])) < 1e-9 and n3["one_step"]["values"] == 162 * len(tm.ONE_TIMES) and n3["after_10_steps"]["values"] == 162 * 4
                and abs(ty["by_molecules"][UNSEEN]["C3-H1"]["after_10_steps"]["error_A"] - tm.rms(err12[:, 10][:, sel_ch & unseen_bond])) < 1e-9
                and abs(tm.rms(err12[:, 10][:, sel_n]) - tm.rms(err12[:, 15][:, sel_n])) > 1e-5 and ty["by_molecules"][UNSEEN]["C3-H1"]["molecules"] == 15)
    t64 = out_b["models"]["64 fs"]["error_by_type_of_bond"]
    ok &= check("by type, the 64 fs model: nothing after 10 steps, and 'about 180 fs' is its third step (192 fs)",
                t64["by_molecules"][ALL]["C3-H1"]["after_10_steps"] is None and t64["read_at_fs"] == 192.0 and t64["by_molecules"][ALL]["C3-H1"]["at_about_180_fs"]["values"] == 270 * 4)
    cyc_ch = np.median(T["cycle"][sel_ch & T["usable"]])
    ok &= check(f"by type: the cycle time given for C3-H1 is the median over its usable bonds ({c3['cycle_time_fs_median']:.3f} fs; by hand {cyc_ch:.3f})",
                abs(c3["cycle_time_fs_median"] - cyc_ch) < 1e-9 and c3["usable_bonds"] == int((sel_ch & T["usable"]).sum()))

    # ---- the first bond to break
    out_f = se.bonds_analysis(z, [broken12], workers=1, n_draws=50, log=quiet)["models"]["12 fs"]["first_bond_to_break"]
    ev = {(e["start"], e["start_time_fs"]): e for e in out_f["events"]}
    ok &= check(f"first bond to break: {out_f['rollouts_not_intact_at_the_end']} of {out_f['rollouts']} rollouts are not intact at the end (by hand 2 starts x 4 start times, one that stopped being a number, one with two bonds off); "
                f"by kind {out_f['first_bond_by_kind']}, by type {out_f['first_bond_by_type']}",
                out_f["rollouts"] == 4 * S and out_f["rollouts_not_intact_at_the_end"] == 10 and out_f["of_which_the_state_stopped_being_a_number"] == 1
                and out_f["first_bond_by_kind"] == {"C-H": 8, "N-H": 1} and out_f["first_bond_by_type"] == {"C3-H1": 8, "N3-H1": 1} and len(ev) == 10)
    e4, e7, e100 = ev[(4, 0.0)], ev[(7, 6.0)], ev[(100, 3.0)]
    ok &= check(f"first bond to break, the events: start 4 at step {e4['step']} ({e4['time_fs']:g} fs), its bond {e4['error_A']:+.3f} A off; start 7 from 6 fs: '{e7['what']}' at step {e7['step']}; "
                f"start 100 from 3 fs at step {e100['step']}: two bonds beyond the limit and the one further off is named ({e100['error_A']:+.3f} A)",
                e4["step"] == 3 and e4["time_fs"] == 36.0 and abs(e4["error_A"] - 1.0) < 0.01 and e4["bond_type"] == "C3-H1" and e4["bonds_beyond_the_limit"] == 1 and e4["molecule"] == "mol01"
                and e7["step"] == 5 and "stopped being a number" in e7["what"] and "bond_type" not in e7
                and e100["step"] == 6 and e100["bonds_beyond_the_limit"] == 2 and abs(e100["error_A"] + 0.9) < 0.01 and e100["kind"] == "N-H" and e100["molecule"] == "mol33")
    none_f = out_b["models"]["4 fs"]["first_bond_to_break"]
    ok &= check("first bond to break: a model whose rollouts all stay intact has no event", none_f["rollouts_not_intact_at_the_end"] == 0 and none_f["events"] == [] and none_f["first_bond_by_kind"] == {})

    # ---- over the models together; rare types against hard types
    both_b = se.bonds_analysis(z, [broken12, plain(z, cyc, ph, 9, rng, broken=(4,))], workers=1, n_draws=50, log=quiet)
    fa = both_b["first_bond_to_break_all_models"]
    ok &= check(f"the first bonds to break added over two models (the 12 fs model above and a 9 fs model in which start 4 comes apart again): {fa['rollouts_not_intact_at_the_end']} of {fa['rollouts']} rollouts, "
                f"by kind {fa['first_bond_by_kind']}; the share of each kind among all bonds: C-H {fa['share_of_all_bonds_by_kind']['C-H']:.4f} (by hand 270 of 432), N-H {fa['share_of_all_bonds_by_kind']['N-H']:.4f}",
                fa["rollouts"] == 2 * 4 * S and fa["rollouts_not_intact_at_the_end"] == 14 and fa["first_bond_by_kind"] == {"C-H": 12, "N-H": 1} and fa["first_bond_by_type"] == {"C3-H1": 12, "N3-H1": 1}
                and fa["of_which_the_state_stopped_being_a_number"] == 1 and abs(fa["share_of_all_bonds_by_kind"]["C-H"] - 270 / 432) < 1e-12 and abs(fa["share_of_all_bonds_by_kind"]["N-H"] - 162 / 432) < 1e-12
                and fa["share_of_all_bonds_by_kind"]["O-H"] == 0.0 and both_b["rare_types_against_hard_types"] is None)
    ok &= check(f"rank correlation by hand: [1, 2, 3, 4, 5] against [2, 1, 4, 3, 5] gives {se.rank_correlation([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]):.4f} (1 - 6 x 4 / (5 x 24) = 0.8); in opposite order -1; "
                f"with two equal values {se.rank_correlation([1, 2, 2, 4], [1, 3, 2, 4]):.4f} (ranks 1, 2.5, 2.5, 4 against 1, 3, 2, 4: {np.corrcoef([1, 2.5, 2.5, 4], [1, 3, 2, 4])[0, 1]:.4f}); fewer than 4 pairs or a list that does not vary: none",
                abs(se.rank_correlation([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) - 0.8) < 1e-12 and abs(se.rank_correlation([10, 20, 30, 40], [4, 3, 2, 1]) + 1) < 1e-12
                and abs(se.rank_correlation([1, 2, 2, 4], [1, 3, 2, 4]) - np.corrcoef([1, 2.5, 2.5, 4], [1, 3, 2, 4])[0, 1]) < 1e-12 and se.rank_correlation([1, 2, 3], [1, 2, 3]) is None
                and se.rank_correlation([1, 1, 1, 1], [1, 2, 3, 4]) is None)
    row = lambda mols, e1, e10: {"molecules": mols, "one_step": {"error_A": e1, "molecules": mols}, "after_10_steps": {"error_A": e10, "molecules": mols - 1}, "at_about_180_fs": None}      # noqa: E731
    made = {"m": {"error_by_type_of_bond": {"by_molecules": {"all molecules": {
        "A": row(30, 0.004, 0.02), "B": row(20, 0.006, 0.03), "C": row(12, 0.007, 0.025), "D": row(9, 0.017, 0.05),
        "E": row(7, 0.001, 0.001),                                           # values from 7 molecules: not used
        "F": row(15, 0.020, 0.06),                                           # not in the training count: counts as 0 of 1000, the rarest
        "G": row(8, 0.005, 0.001)}}}}}                                       # exactly 8 molecules after one step: used there; 7 after 10 steps: not used there
    rh = se.rare_against_hard(made, {"A": 500.0, "B": 300.0, "C": 150.0, "D": 40.0, "E": 10.0, "G": 400.0}, 8)["m"]
    hand_one = np.corrcoef([6, 4, 3, 2, 1, 5], [1, 3, 4, 5, 6, 2])[0, 1]     # ranks of commonness (A, B, C, D, F, G) and of error
    hand_ten = np.corrcoef([5, 4, 3, 2, 1], [1, 3, 2, 4, 5])[0, 1]           # A, B, C, D, F
    ok &= check(f"rare types against hard types on a made-up table: a type counts from exactly 8 molecules with values at that moment, a type that the training frames do not hold counts as the rarest; "
                f"one step {rh['one_step']['rank_correlation']:+.4f} over {rh['one_step']['types']} types (by hand with the ranks written out {hand_one:+.4f}), after 10 steps {rh['after_10_steps']['rank_correlation']:+.4f} "
                f"over {rh['after_10_steps']['types']} (by hand {hand_ten:+.4f}), at 180 fs none",
                rh["one_step"]["types"] == 6 and abs(rh["one_step"]["rank_correlation"] - hand_one) < 1e-12 and rh["after_10_steps"]["types"] == 5 and abs(rh["after_10_steps"]["rank_correlation"] - hand_ten) < 1e-12
                and rh["at_about_180_fs"] == {"rank_correlation": None, "types": 0} and hand_one < -0.9)

    # ---- bond types of training frames
    import ase
    import ase.io
    with tempfile.TemporaryDirectory() as tmp:
        xyz = os.path.join(tmp, "frames.xyz")
        methane = ase.Atoms("CH4", positions=[[0, 0, 0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]], cell=[30, 30, 30], pbc=True)
        water = ase.Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], cell=[30, 30, 30], pbc=True)
        hcn = ase.Atoms("HCN", positions=[[0, 0, 0], [1.07, 0, 0], [2.22, 0, 0]], cell=[30, 30, 30], pbc=True)
        ase.io.write(xyz, [methane, water, hcn, methane], format="extxyz")
        cb = se.count_bond_types(xyz, quiet)
        cb2 = se.count_bond_types(xyz, quiet, max_frames=2)
        xyz2 = os.path.join(tmp, "edge.xyz")
        cut = ase.Atoms("OH2", positions=[[0.1, 5, 5], [29.14, 5, 5], [0.34, 5.93, 5]], cell=[30, 30, 30], pbc=True)       # the water above, written across the edge of its box
        apart = ase.Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [8.0, 8.0, 0]], cell=[30, 30, 30], pbc=True)           # one hydrogen far from everything
        ase.io.write(xyz2, [cut, apart], format="extxyz")
        cb3 = se.count_bond_types(xyz2, quiet)
        carbons = [(1.26 * i, 0.42 if i % 2 == 0 else -0.42, 0.0) for i in range(8)]                    # octane, stretched out along x: 11 A from end to end
        hydrogens = [(x, y + (0.63 if y > 0 else -0.63), dz) for x, y, _ in carbons for dz in (0.89, -0.89)] + [(-1.09, 0.42, 0.0), (1.26 * 7 + 1.09, -0.42, 0.0)]
        octane = ase.Atoms("C8H18", positions=carbons + hydrogens, cell=[12.5, 30, 30], pbc=True)       # in a box only 12.5 A long: the molecule is longer than half its box
        folded = octane.copy(); folded.wrap()
        moved = octane.copy(); moved.positions[:, 0] += 9.0; moved.wrap()                               # written across the edge of the box
        xyz3 = os.path.join(tmp, "long.xyz")
        ase.io.write(xyz3, [octane, folded, moved], format="extxyz")
        cb4 = se.count_bond_types(xyz3, quiet)
        near = ase.Atoms("CH2", positions=[[0, 0, 0], [1.36, 0, 0], [0, 1.40, 0]], cell=[30, 30, 30], pbc=True)   # the rule: a C-H pair is a bond below 1.3 x (0.76 + 0.31) = 1.391 A
        one_way = ase.Atoms("OH2", positions=[[0.1, 5, 5], [29.14, 5, 5], [0.34, 5.93, 5]], cell=[30, 30, 30], pbc=[True, False, False])     # the box repeats along x only; the water lies across that edge
        other_way = ase.Atoms("OH2", positions=[[0.1, 5, 5], [29.14, 5, 5], [0.34, 5.93, 5]], cell=[30, 30, 30], pbc=[False, True, True])    # the box does not repeat along x: the far hydrogen is far
        xyz5 = os.path.join(tmp, "rule.xyz")
        ase.io.write(xyz5, [near], format="extxyz"); cb5 = se.count_bond_types(xyz5, quiet)
        ase.io.write(xyz5, [one_way], format="extxyz"); cb6 = se.count_bond_types(xyz5, quiet)
        ase.io.write(xyz5, [other_way], format="extxyz"); cb7 = se.count_bond_types(xyz5, quiet)
        with open(os.path.join(tmp, "odd.xyz"), "w") as f:
            f.write("2\nLattice=\"30 0 0 0 30 0 0 0 30\" Properties=species:S:1:pos:R:3 pbc=\"T T T\"\nC 0 0 0\nS 1.8 0 0\n")
        try:
            se.count_bond_types(os.path.join(tmp, "odd.xyz"), quiet); odd = "counted"
        except ValueError as err:
            odd = str(err)
    ok &= check(f"bond types of the frames of a file: two methanes, a water and a hydrogen cyanide give {cb['count']} in {cb['frames']} frames; of 1000 bonds {dict((k, round(v, 1)) for k, v in cb['of_1000_bonds'].items())}; "
                f"only the first two frames: {cb2['count']}",
                cb["count"] == {"C4-H1": 8, "O2-H1": 2, "C2-H1": 1, "N1-C2": 1} and cb["frames"] == 4 and cb["bonds"] == 12 and abs(cb["of_1000_bonds"]["C4-H1"] - 8000 / 12) < 1e-9
                and cb2["count"] == {"C4-H1": 4, "O2-H1": 2} and cb2["frames"] == 2 and cb["frames_with_an_atom_without_a_bond"] == 0)
    ok &= check(f"a water written across the edge of its box is made whole and keeps both bonds; a water with one hydrogen far away has one bond, and the atom without a bond is counted: {cb3['count']}, "
                f"{cb3['frames_with_an_atom_without_a_bond']} frame with {cb3['atoms_without_a_bond']} such atom",
                cb3["count"] == {"O2-H1": 2, "O1-H1": 1} and cb3["frames_with_an_atom_without_a_bond"] == 1 and cb3["atoms_without_a_bond"] == 1)
    ok &= check(f"a molecule longer than half its box (octane, 11 A, in a box 12.5 A long), written whole, folded into the box and across its edge, keeps its 7 C-C and 18 C-H bonds in every frame: {cb4['count']}; "
                f"a frame with an element that has no radius stops the count with a message ('{odd[:60]}...')",
                cb4["count"] == {"C4-H1": 54, "C4-C4": 21} and cb4["atoms_without_a_bond"] == 0 and "elements without a radius" in odd)
    ok &= check(f"the rule's own distance: a C-H pair at 1.36 A is a bond and one at 1.40 A is not (limit 1.3 x the two radii = 1.391 A): {cb5['count']}, {cb5['atoms_without_a_bond']} atom without a bond; "
                f"a box that repeats in one direction only: a water across that edge keeps both bonds ({cb6['count']}), across an edge that does not repeat it loses one ({cb7['count']})",
                cb5["count"] == {"C1-H1": 1} and cb5["atoms_without_a_bond"] == 1 and cb6["count"] == {"O2-H1": 2} and cb7["count"] == {"O1-H1": 1} and cb7["atoms_without_a_bond"] == 1)

    # ================================================================ energy
    pot = WorldPotential(cyc)
    T2 = sa.prepare_truth(z, [1.0, 4.0, 11.0, 12.0], tm.START_TIMES, 1, quiet)
    Ds = se.subsets_and_draws(T2, 300, 0)
    Da = sa.analyse(z, [plain(z, cyc, ph, 12, rng)], workers=1, n_draws=300, log=quiet)
    ok &= check("the drawings of the molecules are made as R15's analysis makes them (the same seed gives the same sets of molecules)",
                list(Ds) == [ALL, UNSEEN] and len(Ds[ALL]["mols"]) == 48 and len(Ds[UNSEEN]["mols"]) == 24 and Ds[ALL]["draws"].shape == (300, 48) and Da["molecules"] == 48
                and np.array_equal(Ds[ALL]["draws"], np.arange(48)[np.random.default_rng(0).integers(0, 48, size=(300, 48))]))

    def hand(d, mask, starts_in=None):
        """Pooled over the atoms: sum of the energy differences d [A, J, S] over the rollouts of the mask, divided by 1.5 kB x 4 atoms per rollout. Per step."""
        m = mask if starts_in is None else mask & starts_in[None, None, :]
        return np.array([sum(d[a, j, s] for a in range(d.shape[0]) for s in range(d.shape[2]) if m[a, j, s]) / (unit * max(m[:, j].sum(), 1)) for j in range(d.shape[1])])

    # ---- a model without error
    r0 = plain(z, cyc, ph, 12, rng)
    known = {}
    n_truth = len({(s, int(ts) + 12 * k) for s in range(S) for ts in tm.START_TIMES for k in range(26)})
    all_ok = np.ones(S, bool)
    start_ok0, checks0 = se.truth_energy(z, T2, [r0], pot, known, quiet)
    ok &= check(f"the check on the true path, for a 12 fs model: {checks0['true_states_read']} true states read (by hand 4 start times x 26 times x {S} starts), {pot.states} sent; under the potential that the made-up "
                f"path obeys, no start changes its total energy (largest change {checks0['truth_largest_change_of_a_start_K']:.1e} K; pooled {checks0['truth_pooled_largest_change_K']:.1e} K); none left out; passes",
                checks0["true_states_read"] == 4 * 26 * S and pot.states == n_truth and checks0["truth_largest_change_of_a_start_K"] < 1e-6 and checks0["truth_pooled_largest_change_K"] < 1e-6
                and checks0["truth_keeps_its_total_energy"] is True and checks0["starts_left_out_because_their_true_path_changes_its_energy"] == [] and start_ok0.all() and start_ok0.shape == (S,)
                and checks0["truth_pooled_change_K"]["time_fs"] == [12.0 * k for k in range(26)] and checks0["starts_changing_by_half_a_kelvin_or_more"] == 0)
    label, res0, sums0 = se.energy_of_run(r0, z, T2, pot, known, Ds, start_ok0, quiet)
    b0 = res0["by_molecules"][ALL][INTACT]
    ok &= check(f"a model without error, 12 fs: total, kinetic and potential energy minus truth are zero at every step (largest {max(abs(v) for part in ('total', 'kinetic', 'potential') for v in b0[part + '_minus_truth_K']['value']):.1e} K); "
                f"every one of the {b0['rollouts'][0]} rollouts is used at every step; the true total minus its start is zero too",
                label == "12 fs" and all(abs(v) < 1e-3 for part in ("total", "kinetic", "potential") for v in b0[part + "_minus_truth_K"]["value"]) and b0["rollouts"] == [4 * S] * 26
                and max(abs(v) for v in res0["by_molecules"][ALL]["truth_total_minus_its_start_K"]["value"]) < 1e-6 and res0["time_fs"] == [12.0 * k for k in range(26)] and res0["read_every_steps"] == 1
                and res0["rollouts"] == 4 * S and res0["states_without_an_energy"] == {"not a number": 0, "an atom further than 50 A from where it started": 0, "the potential gave no number": 0})
    kt0 = (z["p"][i0][:, 1:, :] ** 2).sum((-1, -2)) / (2 * ct.MASS[1])
    ok &= check(f"the true temperature at the start: {res0['true_temperature_at_the_start_K']:.3f} K (by hand, kinetic energy of the true states at the four start times over 1.5 kB per atom: "
                f"{np.mean([((z['p'][i0 + int(ts)][:, 1:, :] ** 2).sum((-1, -2)) / (2 * ct.MASS[1])).sum() for ts in tm.START_TIMES]) / (unit * S):.3f})",
                abs(res0["true_temperature_at_the_start_K"] - np.mean([((z["p"][i0 + int(ts)][:, 1:, :] ** 2).sum((-1, -2)) / (2 * ct.MASS[1])).sum() for ts in tm.START_TIMES]) / (unit * S)) < 1e-6 and kt0.shape == (S,))
    n_model = 4 * S * 25                                                     # a rollout file holds positions as start + a rounded change: after the start they are not the true ones bit for bit
    ok &= check(f"states sent for it: {pot.states} (by hand {n_truth} true states at different times + {n_model} states of the model after its start; the model's start states are true states and are not sent again)",
                pot.states == n_truth + n_model and len(known) == n_truth + n_model and not np.array_equal(positions(r0)[0, 1], z["q"][i0 + 12]) and np.array_equal(positions(r0)[0, 0], z["q"][i0]))

    class Echo:                                                              # a stand-in whose energy names the atoms, the box and the positions it was sent
        def __init__(self):
            self.states, self.last_energies = 0, None

        def __call__(self, states, n_raw):
            self.states += len(states)
            self.last_energies = [1000.0 * int(st["numbers"][0]) + float(st["cell"][0, 0]) + float(q.sum()) for st, q, _ in states]
            return [q for _, q, _ in states], [p for _, _, p in states]
    echo, kn = Echo(), {}
    qq = np.arange(12.0).reshape(4, 3)
    three_starts = [{"numbers": np.array([6, 1, 1, 1]), "cell": np.eye(3) * 40.0}, {"numbers": np.array([7, 1, 1, 1]), "cell": np.eye(3) * 40.0}, {"numbers": np.array([6, 1, 1, 1]), "cell": np.eye(3) * 41.0}]
    got_e = se.potential_energies(echo, three_starts, [0, 1, 2, 0, 2], [qq, qq.copy(), qq.copy(), qq.copy(), qq + 1.0], kn, quiet, "test")
    ok &= check(f"the same positions in three starts that differ in their atoms or their box are three states with three energies ({got_e[:3].tolist()}); the same state again is not sent again "
                f"({echo.states} states sent for five asked), and other positions are another state",
                got_e.tolist() == [6000.0 + 40 + 66, 7000.0 + 40 + 66, 6000.0 + 41 + 66, 6000.0 + 40 + 66, 6000.0 + 41 + 78] and echo.states == 4 and len(kn) == 4)

    # ---- positions off by a known amount: the potential energy by hand
    r1 = plain(z, cyc, ph, 12, rng)
    RQ = positions(r1); K1 = RQ.shape[1]
    off = 0.01 * (1 + np.arange(S) % 3)                                      # every bond of start s is 0.01, 0.02 or 0.03 A too long from step 1 on
    for b in range(3):
        RQ[:, 1:, :, 1 + b, b] += off[None, None, :]
    put(r1, RQ=RQ)
    _, res1, _ = se.energy_of_run(r1, z, T2, pot, known, Ds, all_ok, quiet)
    dV = np.zeros((4, K1, S))
    for a, ts in enumerate(tm.START_TIMES):
        for k in range(1, K1):
            x = z["q"][i0 + int(ts) + 12 * k]
            for s in range(S):
                dV[a, k, s] = sum(0.5 * pot.k[s, b] * ((x[s, 1 + b, b] + off[s] - tm.D0) ** 2 - (x[s, 1 + b, b] - tm.D0) ** 2) for b in range(3))
    everything = np.ones((4, K1, S), bool)
    b1 = res1["by_molecules"][ALL][INTACT]
    hv = hand(dV, everything)
    ok &= check(f"bonds too long by 0.01 to 0.03 A, true momenta: potential minus truth after 10 steps {b1['potential_minus_truth_K']['value'][10]:+.4f} K per atom (by hand with plain loops over the springs {hv[10]:+.4f}); "
                f"kinetic {b1['kinetic_minus_truth_K']['value'][10]:+.1e}; total = the two together; zero at step 0",
                np.allclose(b1["potential_minus_truth_K"]["value"], hv, atol=2e-4) and np.allclose(b1["total_minus_truth_K"]["value"], hv, atol=2e-4) and np.abs(b1["kinetic_minus_truth_K"]["value"]).max() < 1e-3
                and abs(b1["potential_minus_truth_K"]["value"][0]) < 1e-6 and abs(hv[10]) > 1.0)
    bu = res1["by_molecules"][UNSEEN][INTACT]
    hu = hand(dV, everything, unseen_start)
    ok &= check(f"the same over the molecules never seen: {bu['potential_minus_truth_K']['value'][10]:+.4f} K (by hand over their starts {hu[10]:+.4f}; over all molecules it is {hv[10]:+.4f}), {bu['rollouts'][10]} rollouts",
                np.allclose(bu["potential_minus_truth_K"]["value"], hu, atol=2e-4) and bu["rollouts"][10] == 4 * int(unseen_start.sum()) and abs(hu[10] - hv[10]) > 1e-3)
    per_roll = (dV / unit)[:, 10]                                            # [A, S] each rollout's own change in K
    draws = Ds[ALL]["draws"]
    ok &= check(f"the size of a rollout's total minus truth after 10 steps: {b1['size_of_a_rollouts_total_minus_truth_K']['value'][10]:.4f} K (by hand, root mean square over the rollouts {np.sqrt((per_roll ** 2).mean()):.4f}); "
                f"the median over the rollouts {b1['median_over_rollouts_total_minus_truth_K']['value'][10]:.4f} K (numpy's median {np.median(per_roll):.4f}); the largest single rollout "
                f"{b1['largest_single_rollout_K'][10]:.4f} K ({np.abs(per_roll).max():.4f})",
                abs(b1["size_of_a_rollouts_total_minus_truth_K"]["value"][10] - np.sqrt((per_roll ** 2).mean())) < 2e-4 and abs(b1["median_over_rollouts_total_minus_truth_K"]["value"][10] - np.median(per_roll)) < 2e-4
                and abs(b1["largest_single_rollout_K"][10] - np.abs(per_roll).max()) < 2e-4 and abs(np.median(per_roll) - per_roll.mean()) > 1.0)
    med_draws = [np.median(np.concatenate([per_roll[:, mol_of_start == mm].ravel() for mm in d_])) for d_ in draws]
    ok &= check(f"the uncertainty of that median over the same drawings, every drawing's rollouts written out: {b1['median_over_rollouts_total_minus_truth_K']['uncertainty'][10]:.4f} K (by hand {np.std(med_draws, ddof=1):.4f})",
                abs(b1["median_over_rollouts_total_minus_truth_K"]["uncertainty"][10] - np.std(med_draws, ddof=1)) < 2e-4)
    by_mol = np.array([dV[:, 10, mol_of_start == mm].sum() for mm in range(48)]); den_mol = np.array([unit * 4 * 3] * 48)
    hand_u = np.std([by_mol[d].sum() / den_mol[d].sum() for d in draws], ddof=1)
    ok &= check(f"its uncertainty with plain loops over the same drawings of molecules: {b1['potential_minus_truth_K']['uncertainty'][10]:.5f} K (by hand {hand_u:.5f})",
                abs(b1["potential_minus_truth_K"]["uncertainty"][10] - hand_u) < 2e-5 and hand_u > 1e-3)

    # ---- momenta scaled: the kinetic energy by hand
    r2 = plain(z, cyc, ph, 12, rng)
    RP = r2["roll_p"].astype(np.float64)
    RP[:, 1:] *= 0.9
    put(r2, RP=RP)
    _, res2, _ = se.energy_of_run(r2, z, T2, pot, known, Ds, all_ok, quiet)
    dK = np.zeros((4, K1, S))
    for a, ts in enumerate(tm.START_TIMES):
        for k in range(1, K1):
            p = z["p"][i0 + int(ts) + 12 * k]
            dK[a, k] = (0.81 - 1.0) * (p[:, 1:, :] ** 2).sum((-1, -2)) / (2 * ct.MASS[1])
    b2 = res2["by_molecules"][ALL][INTACT]
    hk = hand(dK, everything)
    ok &= check(f"momenta 0.9 of the true ones, true positions: kinetic minus truth after 10 steps {b2['kinetic_minus_truth_K']['value'][10]:+.4f} K (by hand: 0.81 - 1 of the true kinetic energy, {hk[10]:+.4f}); potential {b2['potential_minus_truth_K']['value'][10]:+.1e}",
                np.allclose(b2["kinetic_minus_truth_K"]["value"], hk, atol=2e-4) and np.allclose(b2["total_minus_truth_K"]["value"], hk, atol=2e-4) and np.abs(b2["potential_minus_truth_K"]["value"]).max() < 1e-6 and hk[10] < -1.0)

    # ---- which steps are read; states are not sent twice
    before = pot.states
    r4 = plain(z, cyc, ph, 4, rng)
    _, res4, _ = se.energy_of_run(r4, z, T2, pot, known, Ds, all_ok, quiet)
    n4 = len({(s, int(ts) + 4 * k) for s in range(S) for ts in tm.START_TIMES for k in range(76)} - {(s, int(ts) + 12 * k) for s in range(S) for ts in tm.START_TIMES for k in range(26)})
    sent4 = pot.states - before
    r1fs = plain(z, cyc, ph, 1, rng)
    RQ1 = positions(r1fs)
    for b in range(3):
        RQ1[:, 1:, :, 1 + b, b] += off[None, None, :]
    put(r1fs, RQ=RQ1)
    before = pot.states
    _, res1fs, _ = se.energy_of_run(r1fs, z, T2, pot, known, Ds, all_ok, quiet)
    again12 = 4 * S * 25                                                     # every third state of these 4 fs and 1 fs rollouts is, bit for bit, a state of the 12 fs model with the same change
    ok &= check(f"a 4 fs model without error after the 12 fs models: {sent4} states sent (by hand {n4} true states at times not yet seen + {4 * 75 * S} of the model - {again12} that the 12 fs model without error already sent); "
                f"a 1 fs model with the bonds too long is read every 4th step ({len(res1fs['time_fs'])} times, 0 to {res1fs['time_fs'][-1]:g} fs) and sends {pot.states - before} states "
                f"(by hand {4 * 75 * S} of the model - {again12} that the 12 fs model with the same bonds already sent; its true states are all known)",
                sent4 == n4 + 4 * 75 * S - again12 and res4["time_fs"] == [4.0 * k for k in range(76)] and res1fs["read_every_steps"] == 4 and res1fs["time_fs"] == [4.0 * k for k in range(76)]
                and pot.states - before == 4 * 75 * S - again12)
    dV1 = np.zeros((4, 76, S))
    for a, ts in enumerate(tm.START_TIMES):
        for j in range(1, 76):
            x = z["q"][i0 + int(ts) + 4 * j]
            for s in range(S):
                dV1[a, j, s] = sum(0.5 * pot.k[s, b] * ((x[s, 1 + b, b] + off[s] - tm.D0) ** 2 - (x[s, 1 + b, b] - tm.D0) ** 2) for b in range(3))
    ok &= check("the 1 fs model with the bonds too long: at every time read, the potential energy by hand at that time (step 4 x j, not step j)",
                np.allclose(res1fs["by_molecules"][ALL][INTACT]["potential_minus_truth_K"]["value"], hand(dV1, np.ones((4, 76, S), bool)), atol=2e-4))

    # ---- rollouts that came apart or stopped being numbers; a start whose true path does not keep its energy
    rb = plain(z, cyc, ph, 12, rng, broken=(4, 30))
    RQb2 = positions(rb)
    for b in range(3):
        RQb2[:, 1:, :, 1 + b, b] += off[None, None, :]
    RQb2[2, 5:, 7] = np.nan
    RQb2[3, 8:, 50, 2, 0] += 1.0e6                                           # start 50, fourth start time: an atom flies off from step 8 on
    RQb2[0, 9:, 51, 1, 1] -= 50.5                                            # start 51, first start time: an atom just over 50 A from where it started, from step 9 on
    RQb2[0, 9:, 52, 1, 1] -= 49.5                                            # start 52: just under 50 A; this one is sent
    RQb2[1, 9:, 53, 3, 0] += 40.0; RQb2[1, 9:, 53, 3, 1] += 40.0             # start 53, second start time: 40 A along x and 40 A along y is 56.6 A away
    put(rb, RQ=RQb2)
    _, resb, _ = se.energy_of_run(rb, z, T2, pot, known, Ds, np.ones(S, bool), quiet)
    dVb = dV.copy()
    for s in (4, 30):
        for a, ts in enumerate(tm.START_TIMES):
            for k in range(3, K1):
                x = z["q"][i0 + int(ts) + 12 * k][s]
                dVb[a, k, s] = sum(0.5 * pot.k[s, b] * ((x[1 + b, b] + off[s] + (1.0 if b == 0 else 0.0) - tm.D0) ** 2 - (x[1 + b, b] - tm.D0) ** 2) for b in range(3))
    x52 = z["q"][i0 + 0 + 12 * np.arange(K1)][:, 52]                         # start 52, first start time: its hydrogen 0 is 49.5 A off sideways
    for k in range(9, K1):
        dVb[0, k, 52] = sum(0.5 * pot.k[52, b] * ((x52[k, 1 + b, b] + off[52] - tm.D0) ** 2 - (x52[k, 1 + b, b] - tm.D0) ** 2) for b in range(3))      # the made-up potential only feels each hydrogen along its own axis
    numbers_mask = np.ones((4, K1, S), bool); numbers_mask[2, 5:, 7] = False; numbers_mask[3, 8:, 50] = False; numbers_mask[0, 9:, 51] = False; numbers_mask[1, 9:, 53] = False
    intact_mask = numbers_mask.copy(); intact_mask[:, 3:, 4] = False; intact_mask[:, 3:, 30] = False; intact_mask[0, 9:, 52] = False
    bi, be = resb["by_molecules"][ALL][INTACT], resb["by_molecules"][ALL][EVERY]
    hi, he = hand(dVb, intact_mask), hand(dVb, numbers_mask)
    ok &= check(f"two starts whose bond is 1 A off from step 3 on, one rollout that is not a number from step 5 on: intact rollouts {bi['rollouts'][2]}, {bi['rollouts'][3]}, {bi['rollouts'][5]} at steps 2, 3, 5 "
                f"(by hand {4 * S}, {4 * S - 8}, {4 * S - 9}); all rollouts that are numbers {be['rollouts'][5]} at step 5 ({4 * S - 1}); after 10 steps intact {bi['total_minus_truth_K']['value'][10]:+.3f} K "
                f"(by hand {hi[10]:+.3f}), all {be['total_minus_truth_K']['value'][10]:+.3f} K (by hand {he[10]:+.3f})",
                bi["rollouts"][2] == 4 * S and bi["rollouts"][3] == 4 * S - 8 and bi["rollouts"][5] == 4 * S - 9 and be["rollouts"][4] == 4 * S and be["rollouts"][5] == 4 * S - 1
                and np.allclose(bi["total_minus_truth_K"]["value"], hi, atol=2e-4) and np.allclose(be["total_minus_truth_K"]["value"], he, atol=2e-3) and he[10] - hi[10] > 10.0)
    sw = resb["states_without_an_energy"]
    ok &= check(f"a rollout with an atom a million A away from step 8 on, one with an atom 50.5 A from where it started from step 9 on and one with an atom 40 A along x and 40 A along y (56.6 A) away are not sent to the "
                f"potential (the stand-in potential refuses anything beyond 60 A in a coordinate) and are in neither set from then on; one with an atom 49.5 A away is sent and counts among all rollouts but not among the "
                f"intact: at step 10 intact {bi['rollouts'][10]} (by hand {4 * S - 13}), all {be['rollouts'][10]} ({4 * S - 4}); states without an energy {sw}",
                bi["rollouts"][7] == 4 * S - 9 and bi["rollouts"][8] == 4 * S - 10 and bi["rollouts"][10] == 4 * S - 13 and be["rollouts"][8] == 4 * S - 2 and be["rollouts"][10] == 4 * S - 4
                and sw == {"not a number": K1 - 5, "an atom further than 50 A from where it started": (K1 - 8) + 2 * (K1 - 9), "the potential gave no number": 0})
    z_bad = dict(z); z_bad["p"] = z["p"].copy()
    z_bad["p"][i0 + 100:, 9] *= 1.5                                          # start 9: its true path gains kinetic energy from 100 fs on
    out_bad = se.energy_analysis(z_bad, [r1], pot, workers=1, n_draws=300, log=quiet)
    keep = np.ones(S, bool); keep[9] = False
    hb9 = hand(dV, everything, keep)
    bb = out_bad["models"]["12 fs"]["by_molecules"][ALL][INTACT]
    ok &= check(f"a start whose true path does not keep its energy (start 9) is listed and left out: {out_bad['checks']['starts_left_out_because_their_true_path_changes_its_energy']}, {bb['rollouts'][10]} rollouts "
                f"(by hand {4 * (S - 1)}), the numbers are those of the other starts ({bb['potential_minus_truth_K']['value'][10]:+.4f} K; by hand {hb9[10]:+.4f}); with one such start the check still passes",
                out_bad["checks"]["starts_left_out_because_their_true_path_changes_its_energy"] == [9] and out_bad["checks"]["truth_keeps_its_total_energy"] is True and bb["rollouts"][10] == 4 * (S - 1)
                and np.allclose(bb["potential_minus_truth_K"]["value"], hb9, atol=2e-4) and out_bad["checks"]["truth_largest_change_of_a_start_K"] > se.TRUTH_START_LIMIT_K and out_bad["models"]["12 fs"]["rollouts"] == 4 * (S - 1)
                and out_bad["checks"]["truth_pooled_largest_change_K"] < 1e-6 and out_bad["checks"]["starts_changing_by_one_kelvin_or_more"] == 1)
    z_worse = dict(z); z_worse["p"] = z["p"].copy()
    z_worse["p"][i0 + 100:, 9:15] *= 1.5
    r_new = plain(z, cyc, ph, 12, rng)
    RQn = positions(r_new); RQn[:, 1:, :, 1, 0] += 0.0123; put(r_new, RQ=RQn)  # a model whose states the potential has not seen yet
    sent_before = pot.states
    out_worse = se.energy_analysis(z_worse, [r_new], pot, workers=1, n_draws=50, log=quiet)
    ok &= check(f"with six such starts the check fails ({len(out_worse['checks']['starts_left_out_because_their_true_path_changes_its_energy'])} left out, at most 5 may); then no state of the model is sent to the potential "
                f"({pot.states - sent_before} states sent: the {n_truth} true states of the check and none of the model's {n_model}), the result holds the check and no model, and says that it stopped",
                out_worse["checks"]["truth_keeps_its_total_energy"] is False and out_worse["checks"]["starts_left_out_because_their_true_path_changes_its_energy"] == [9, 10, 11, 12, 13, 14]
                and pot.states - sent_before == n_truth and out_worse["models"] == {} and "no state of any model was sent" in out_worse["stopped"] and "compared_at_one_time" not in out_worse
                and any("no state of any model was sent" in ln for ln in se.summary_energy(out_worse)))
    z_five = dict(z); z_five["p"] = z["p"].copy()
    z_five["p"][i0 + 100:, 9:14] *= 1.5
    r_nan = plain(z, cyc, ph, 12, rng)
    RQx = positions(r_nan); RQx[0, 20:, 10] = np.nan; RQx[1, 22:, 40] = np.nan; put(r_nan, RQ=RQx)     # a rollout of a start that is left out, and one of a start that stays, stop being numbers
    out_five = se.energy_analysis(z_five, [r_nan], pot, workers=1, n_draws=50, log=quiet)
    ok &= check(f"with five such starts the check passes and the five are left out of every number ({out_five['models']['12 fs']['rollouts']} rollouts, by hand {4 * (S - 5)}), also of the count of states without an energy "
                f"({out_five['models']['12 fs']['states_without_an_energy']['not a number']} not a number: the 4 of the start that stays, not the 6 of the start that is left out)",
                out_five["checks"]["truth_keeps_its_total_energy"] is True and out_five["checks"]["starts_left_out_because_their_true_path_changes_its_energy"] == [9, 10, 11, 12, 13]
                and out_five["models"]["12 fs"]["rollouts"] == 4 * (S - 5) and out_five["models"]["12 fs"]["by_molecules"][ALL][EVERY]["rollouts"][3] == 4 * (S - 5)
                and out_five["models"]["12 fs"]["states_without_an_energy"]["not a number"] == 4 and out_five["models"]["12 fs"]["by_molecules"][ALL][EVERY]["rollouts"][25] == 4 * (S - 5) - 1)
    ok &= check(f"the share of rollouts intact at 180 fs counts the starts that are used only: {out_five['compared_at_one_time']['models']['12 fs']['share_of_rollouts_intact']:.4f} (by hand 1: none of the "
                f"{4 * (S - 5)} rollouts of the starts used has come apart by 180 fs)",
                out_five["compared_at_one_time"]["models"]["12 fs"]["share_of_rollouts_intact"] == 1.0 and out_five["compared_at_one_time"]["models"]["12 fs"]["from_states_at_fs"] == [180.0])
    class NoNumber(WorldPotential):                                          # the potential gives no number for the states of start 3
        def energy(self, s, q):
            return float("nan") if s == 3 else WorldPotential.energy(self, s, q)
    try:
        se.truth_energy(z, T2, [r0], NoNumber(cyc), {}, quiet); stopped = "it went on"
    except RuntimeError as err:
        stopped = str(err)
    ok &= check(f"a true state for which the potential gives no number stops the run in the check on the true path, with a message that names the starts ('{stopped[:70]}...')",
                "the potential gave no number for 104 true states (starts [3])" in stopped)
    kin = (z["p"][:, :, 1:, :] ** 2).sum((-1, -2)) / (2 * ct.MASS[1])          # [times, S] the true kinetic energy (eV)
    z_wander = dict(z); z_wander["p"] = z["p"].copy()
    z_wander["p"][i0 + 100:, 20] *= 1.005                                    # start 20: 1 % more kinetic energy from 100 fs on
    out_w = se.energy_analysis(z_wander, [r0], pot, workers=1, n_draws=50, log=quiet)
    hand_w = max((1.005 ** 2 - 1) * kin[i0 + int(ts) + 12 * k, 20] / unit for ts in tm.START_TIMES for k in range(26) if int(ts) + 12 * k >= 100)
    ok &= check(f"a start whose true total energy wanders by {out_w['checks']['truth_largest_change_of_a_start_K']:.2f} K (by hand, 1 % of its kinetic energy where that is largest among the times read: {hand_w:.2f} K) "
                f"stays in: none left out, {out_w['models']['12 fs']['rollouts']} rollouts, it is counted among the starts that change by 0.5 K or more ({out_w['checks']['starts_changing_by_half_a_kelvin_or_more']}), the check passes",
                abs(out_w["checks"]["truth_largest_change_of_a_start_K"] - hand_w) < 1e-6 and 0.5 < hand_w < se.TRUTH_START_LIMIT_K and out_w["checks"]["starts_left_out_because_their_true_path_changes_its_energy"] == []
                and out_w["models"]["12 fs"]["rollouts"] == 4 * S and out_w["checks"]["starts_changing_by_half_a_kelvin_or_more"] == 1 and out_w["checks"]["truth_keeps_its_total_energy"] is True)
    hand_line = [sum((1.005 ** 2 - 1) * kin[i0 + int(ts) + 12 * k, 20] for ts in tm.START_TIMES if int(ts) + 12 * k >= 100) / (4 * S * unit) for k in range(26)]
    ok &= check(f"the model's result carries the pooled true total minus its start at the model's own times: largest {max(out_w['models']['12 fs']['by_molecules'][ALL]['truth_total_minus_its_start_K']['value']):.4f} K "
                f"(by hand, that one start's gain spread over all starts, {max(hand_line):.4f} K)",
                np.allclose(out_w["models"]["12 fs"]["by_molecules"][ALL]["truth_total_minus_its_start_K"]["value"], hand_line, atol=1e-6) and max(hand_line) > 0.005)
    z_drift = dict(z); z_drift["p"] = z["p"].copy()
    z_drift["p"][i0 + 100:] *= 1.01                                          # every start: 2 % more kinetic energy from 100 fs on
    out_d = se.energy_analysis(z_drift, [r0], pot, workers=1, n_draws=50, log=quiet)
    hand_d = [sum((1.01 ** 2 - 1) * kin[i0 + int(ts) + 12 * k, s] for ts in tm.START_TIMES for s in range(S) if int(ts) + 12 * k >= 100) / (4 * S * unit) for k in range(26)]
    ok &= check(f"a true path whose every start gains a little (no start by 10 K: largest {out_d['checks']['truth_largest_change_of_a_start_K']:.2f} K, none left out) fails the pooled check: pooled change "
                f"{out_d['checks']['truth_pooled_largest_change_K']:.3f} K (by hand, summed over starts and start times at each time read, the largest {max(hand_d):.3f} K; limit 0.5 K)",
                out_d["checks"]["truth_keeps_its_total_energy"] is False and out_d["checks"]["starts_left_out_because_their_true_path_changes_its_energy"] == []
                and abs(out_d["checks"]["truth_pooled_largest_change_K"] - max(hand_d)) < 1e-6 and np.allclose(out_d["checks"]["truth_pooled_change_K"]["value"], hand_d, atol=1e-6)
                and max(hand_d) > 0.5 and out_d["checks"]["truth_largest_change_of_a_start_K"] < 10.0 and out_d["models"] == {})
    z_loss = dict(z); z_loss["p"] = z["p"].copy()
    z_loss["p"][i0 + 100:] *= 0.99                                           # every start: 2 % less kinetic energy from 100 fs on
    out_l2 = se.energy_analysis(z_loss, [r0], pot, workers=1, n_draws=50, log=quiet)
    ok &= check(f"a true path whose every start loses a little fails the pooled check as well (pooled change of size {out_l2['checks']['truth_pooled_largest_change_K']:.3f} K, "
                f"most negative value {min(out_l2['checks']['truth_pooled_change_K']['value']):+.3f} K)",
                out_l2["checks"]["truth_keeps_its_total_energy"] is False and min(out_l2["checks"]["truth_pooled_change_K"]["value"]) < -0.5 and out_l2["checks"]["truth_pooled_largest_change_K"] > 0.5
                and out_l2["checks"]["starts_left_out_because_their_true_path_changes_its_energy"] == [])
    z_late = dict(z); z_late["p"] = z["p"].copy()
    z_late["p"][i0 + 100:200 + i0, 9] *= 1.5                                 # start 9 is off between 100 and 200 fs only: at the last time read it looks sound
    st_late, ch_late = se.truth_energy(z_late, T2, [r0], pot, known, quiet)
    ok &= check("a start whose true total energy is off in the middle of the path and back at the end is left out: the largest change over all times read counts",
                ch_late["starts_left_out_because_their_true_path_changes_its_energy"] == [9] and not st_late[9] and st_late.sum() == S - 1)
    r64 = plain(z, cyc, ph, 64, rng)
    st_u, ch_u = se.truth_energy(z_late, T2, [r4, r64], pot, known, quiet)   # the 64 fs model alone is read at 0, 64, 128, 192, 256 fs; the 4 fs model, named first, at every 4 fs
    ok &= check(f"the check takes the times of every model, whichever comes last: with a 4 fs model named before a 64 fs model, {len(ch_u['truth_pooled_change_K']['time_fs'])} times per start time (by hand 76)",
                len(ch_u["truth_pooled_change_K"]["time_fs"]) == 76 and ch_u["true_states_read"] == 4 * 76 * S)
    r4b = plain(z, cyc, ph, 4, rng)
    seen_before = pot.states
    st4, ch4 = se.truth_energy(z, T2, [r1, r4b, r1fs], pot, known, quiet)
    ok &= check(f"the check reads the true path at every time that any of the models is read: for a 12 fs, a 4 fs and a 1 fs model {ch4['true_states_read']} true states (by hand 4 x 76 x {S}: every 4 fs), "
                f"{pot.states - seen_before} of them new to the potential",
                ch4["true_states_read"] == 4 * 76 * S and ch4["truth_pooled_change_K"]["time_fs"] == [4.0 * k for k in range(76)] and pot.states - seen_before == 0 and st4.all())

    # ---- the step in line with C-H against its neighbours
    T3 = sa.prepare_truth(z, [9.0, 11.0, 12.0, 15.0], tm.START_TIMES, 1, quiet)
    Ds3 = se.subsets_and_draws(T3, 300, 0)
    line_runs = {}
    for step_, scale in ((9, 0.97), (12, 0.90), (15, 0.94)):                 # momenta scaled by a known factor from step 1 on: each model loses a known part of the true kinetic energy
        rr = plain(z, cyc, ph, step_, rng)
        RPs = rr["roll_p"].astype(np.float64); RPs[:, 1:] *= scale
        line_runs[step_] = (put(rr, RP=RPs), scale)
    sums3, lost = {}, {}
    for step_, (rr, scale) in line_runs.items():
        lb, _, sm = se.energy_of_run(rr, z, T3, pot, known, Ds3, all_ok, quiet)
        sums3[lb] = sm
        lost[step_] = np.array([sum((scale ** 2 - 1) * kin[i0 + int(ts) + 180, s] for ts in tm.START_TIMES for s in range(S) if mol_of_start[s] == mm) for mm in range(48)])     # per molecule, at 180 fs (eV)
    il = se.in_line_energy(sums3, Ds3)
    den3 = np.full(48, unit * 4 * 3)
    hand_il = lambda idx: lost[12][idx].sum() / den3[idx].sum() - 0.5 * (lost[9][idx].sum() / den3[idx].sum() + lost[15][idx].sum() / den3[idx].sum())      # noqa: E731
    hand_il_u = np.std([hand_il(d) for d in Ds3[ALL]["draws"]], ddof=1)
    ba = il["by_molecules"][ALL]
    ok &= check(f"the 12 fs model against the 9 and 15 fs models at 180 fs, each losing a known part of its kinetic energy: {ba['value_K']:+.4f} K (by hand from the true kinetic energy at 180 fs, {hand_il(np.arange(48)):+.4f}); "
                f"uncertainty {ba['uncertainty_K']:.4f} K (by hand, the three models drawn together, {hand_il_u:.4f}); the three totals {dict((k, round(v, 3)) for k, v in ba['totals_K'].items())}",
                abs(ba["value_K"] - hand_il(np.arange(48))) < 2e-4 and abs(ba["uncertainty_K"] - hand_il_u) < 2e-5 and il["time_fs"] == 180.0 and list(ba["totals_K"]) == ["12 fs", "9 fs", "15 fs"]
                and abs(ba["totals_K"]["12 fs"] - lost[12].sum() / den3.sum()) < 2e-4 and ba["value_K"] < -5.0 and UNSEEN in il["by_molecules"]
                and abs(il["by_molecules"][UNSEEN]["value_K"] - hand_il(np.arange(1, 48, 2))) < 2e-4)
    two = {k: v for k, v in sums3.items() if k != "9 fs"}
    shifted = dict(sums3); shifted["15 fs"] = dict(sums3["15 fs"]); shifted["15 fs"]["time_fs"] = sums3["15 fs"]["time_fs"] + 1.0
    ok &= check("the same without one of the three models, or with a model that has no state at 180 fs: no reading, and the reason is written",
                se.in_line_energy(two, Ds3).get("reading") == "no reading" and "not among" in se.in_line_energy(two, Ds3)["why"]
                and se.in_line_energy(shifted, Ds3).get("reading") == "no reading" and "no state at 180 fs" in se.in_line_energy(shifted, Ds3)["why"])

    # ---- the whole analysis and what is printed
    rc_ = plain(z, cyc, ph, 1, rng, change=True)
    out_e = se.energy_analysis(z, [r1, r4, r1fs, rc_], pot, workers=1, n_draws=300, log=quiet)
    json.dumps(out_e, allow_nan=False)
    lines = se.summary_energy(out_e)
    ok &= check(f"the whole energy analysis: the models {list(out_e['models'])}, the 1 fs model that predicts the change after the others; the same numbers as one model at a time; the check passes",
                list(out_e["models"]) == ["1 fs", "4 fs", "12 fs", "1 fs, predicts the change of momentum"] and out_e["checks"]["truth_keeps_its_total_energy"] is True
                and np.allclose(out_e["models"]["12 fs"]["by_molecules"][ALL][INTACT]["potential_minus_truth_K"]["value"], b1["potential_minus_truth_K"]["value"], atol=1e-9)
                and out_e["checks"]["starts_left_out_because_their_true_path_changes_its_energy"] == [])
    v180 = out_e["models"]["12 fs"]["by_molecules"][ALL][INTACT]["total_minus_truth_K"]["value"][15]
    line12 = [ln for ln in lines if ln.startswith("12 fs: ")][0]
    ok &= check("what is printed: one line per model and set of molecules; the 12 fs line gives the total at 60, 120, 180 and 300 fs with the output's own numbers; without the 9 and 15 fs models "
                "the comparison of the step in line says 'no reading'",
                len([ln for ln in lines if ln.startswith(("1 fs", "4 fs", "12 fs")) and "at 60 fs total" in ln]) == 8 and f"at 180 fs total {v180:+.2f} +- " in line12 and "at 60 fs total" in line12 and "at 300 fs total" in line12
                and "PASS" in lines[1] and out_e["step_in_line_against_its_neighbours"]["reading"] == "no reading" and any(ln.startswith("no reading: ") for ln in lines))
    out_l = se.energy_analysis(z, [line_runs[9][0], line_runs[12][0], line_runs[15][0]], pot, workers=1, n_draws=300, log=quiet)
    lines_l = se.summary_energy(out_l)
    ok &= check("the whole analysis with the 9, 12 and 15 fs models gives the same comparison and prints it with its uncertainty",
                abs(out_l["step_in_line_against_its_neighbours"]["by_molecules"][ALL]["value_K"] - ba["value_K"]) < 1e-9
                and any(ln.startswith(f"all molecules: {ba['value_K']:+.2f} +- {ba['uncertainty_K']:.2f} K (totals: 12 fs ") for ln in lines_l))
    sb = se.summary_bonds(out_b)
    ok &= check("what is printed for the bonds: the slopes by kind of bond with swing and in step, the types of bond held by at least 8 molecules, and the first bond to break",
                any(ln.startswith("12 fs: C-H -0.200 +- 0.000 | 0.800 +- 0.000 | 1.000 +- 0.000 (") for ln in sb) and any("C3-H1 (C-H; 270 bonds, 30 molecules" in ln for ln in sb) and any(ln.startswith("12 fs: 0 of 576 rollouts") for ln in sb))

    # ================================================================ the real pool of workers with its made-up potential
    sys.path.insert(0, os.path.join(ROOT, "eval"))
    import petmad_worker as pw
    from eval.rollout_error_organic import Exact
    zs, cs, ps = world(np.random.default_rng(9), n_ch=2, n_nh=1)             # 9 starts
    Ss = zs["numbers"].shape[0]
    with tempfile.TemporaryDirectory() as tmp:
        exact = Exact(sys.executable, [None], 2, tmp, stub=True)
        try:
            starts = [{"numbers": zs["numbers"][s], "masses": np.array([se.MASS[int(v)] for v in zs["numbers"][s]]), "cell": zs["cells"][s]} for s in range(Ss)]
            which = [0, 5, 5, 8, 0, 3]
            Q = [zs["q"][60 + 7 * i, s] for i, s in enumerate(which)]
            Q[4] = Q[0].copy()                                               # the same state of the same start twice
            kn = {}
            old_batch, se.BATCH = se.BATCH, 2
            got = se.potential_energies(exact, starts, which, Q, kn, quiet, "test")
            again = se.potential_energies(exact, starts, which[:3], Q[:3], kn, quiet, "test")
            se.BATCH = old_batch
            want = [pw.stub_energy(q) for q in Q]
            ok &= check(f"the real workers with their made-up potential: six states in three calls come back in the order sent ({[round(v, 4) for v in got]}; by hand with the workers' own formula "
                        f"{[round(v, 4) for v in want]}); the state sent twice is evaluated once ({len(kn)} known), and asking again sends nothing",
                        np.allclose(got, want, atol=1e-9) and len(kn) == 5 and np.allclose(again, want[:3], atol=1e-12) and got[0] == got[4])
        finally:
            exact.close()

        # ---- the program itself, on files in the layout of the real ones
        truth = os.path.join(tmp, "truth.npz")
        np.savez_compressed(truth, checks=json.dumps({"agrees_with_r04": True}), **zs)
        paths = []
        for step in (12, 64):
            r = plain(zs, cs, ps, step, np.random.default_rng(step))
            path = os.path.join(tmp, f"steps_{step}fs.npz")
            sr.save(path, {k: r[k] for k in ("step_fs", "starts", "one_times_fs", "one_q", "one_p", "start_times_fs", "roll_steps", "roll_dq", "roll_p", "roll_q0")}, {"passed": True}, r["model"])
            paths.append(path)
        prog = os.path.join(ROOT, "eval", "steps_energy_organic.py")
        out_bonds, out_energy = os.path.join(tmp, "out", "bonds.json"), os.path.join(tmp, "out", "energy.json")
        frames = os.path.join(tmp, "train.xyz")
        ase.io.write(frames, [ase.Atoms(numbers=zs["numbers"][s_], positions=zs["q"][60, s_], cell=[30, 30, 30], pbc=True) for s_ in range(Ss)], format="extxyz")
        a = subprocess.run([sys.executable, prog, "--what", "bonds", "--truth", truth, "--runs"] + paths + ["--out", out_bonds, "--n_draws", "50", "--train_xyz", frames], capture_output=True, text=True)
        jb = json.load(open(out_bonds)) if os.path.exists(out_bonds) else {}
        ok &= check(f"the program, --what bonds, on files in the real layout with training frames: exit code {a.returncode}, the result holds the models {list(jb.get('models', {}))}, names its files, "
                    f"counts the bond types of the frames ({(jb.get('bond_types_in_the_training_frames') or {}).get('count')}) and prints the lines of all models together",
                    a.returncode == 0 and list(jb.get("models", {})) == ["12 fs", "64 fs"] and jb.get("truth") == truth and jb.get("runs") == paths and "wrote" in a.stdout
                    and jb["bond_types_in_the_training_frames"]["count"] == {"C3-H1": 18, "N3-H1": 9} and "all models together: 0 of " in a.stdout and "rank correlation between" in a.stdout
                    and jb["rare_types_against_hard_types"]["12 fs"]["one_step"] == {"rank_correlation": None, "types": 0})
        a0 = subprocess.run([sys.executable, prog, "--what", "bonds", "--truth", truth, "--runs"] + paths + ["--out", os.path.join(tmp, "out", "b0.json"), "--train_xyz", os.path.join(tmp, "nothing.xyz")], capture_output=True, text=True)
        ok &= check("asked for training frames that are not there, it refuses and writes nothing", a0.returncode == 1 and "is not there" in a0.stdout and not os.path.exists(os.path.join(tmp, "out", "b0.json")))
        size = os.path.getsize(out_bonds)
        a2 = subprocess.run([sys.executable, prog, "--what", "bonds", "--truth", truth, "--runs"] + paths + ["--out", out_bonds, "--n_draws", "50"], capture_output=True, text=True)
        ok &= check(f"asked again for the same result file, it refuses and leaves the file as it is (exit code {a2.returncode})", a2.returncode == 1 and "nothing is overwritten" in a2.stdout and os.path.getsize(out_bonds) == size)
        e = subprocess.run([sys.executable, prog, "--what", "energy", "--truth", truth, "--runs"] + paths + ["--out", out_energy, "--n_draws", "50", "--stub", "--worker_python", sys.executable, "--workers_per_gpu", "2"],
                           capture_output=True, text=True)
        je = json.load(open(out_energy)) if os.path.exists(out_energy) else {}
        ok &= check(f"the program, --what energy, with the workers' made-up potential (under which the made-up true path does NOT keep its energy): the check fails, the result is written with the check and no model, "
                    f"and the exit code is 3 (exit code {e.returncode}; {len(je.get('checks', {}).get('starts_left_out_because_their_true_path_changes_its_energy', []))} of {Ss} starts left out); "
                    "a passing run of the program is in checks/test_steps_energy_world.py",
                    e.returncode == 3 and je.get("checks", {}).get("truth_keeps_its_total_energy") is False and je.get("models") == {} and "FAIL" in e.stdout and "no state of any model was sent" in e.stdout
                    and os.path.isdir(os.path.dirname(out_energy)) and any(n.startswith("energy_workers_") for n in os.listdir(os.path.dirname(out_energy))))
        bad_truth = os.path.join(tmp, "truth_unchecked.npz")
        np.savez_compressed(bad_truth, checks=json.dumps({"agrees_with_r04": False}), **zs)
        a3 = subprocess.run([sys.executable, prog, "--what", "bonds", "--truth", bad_truth, "--runs"] + paths + ["--out", os.path.join(tmp, "out", "b2.json")], capture_output=True, text=True)
        r = plain(zs, cs, ps, 9, np.random.default_rng(1))
        failed_run = os.path.join(tmp, "steps_9fs.npz")
        sr.save(failed_run, {k: r[k] for k in ("step_fs", "starts", "one_times_fs", "one_q", "one_p", "start_times_fs", "roll_steps", "roll_dq", "roll_p", "roll_q0")}, {"passed": False}, r["model"])
        a4 = subprocess.run([sys.executable, prog, "--what", "bonds", "--truth", truth, "--runs", failed_run, "--out", os.path.join(tmp, "out", "b3.json")], capture_output=True, text=True)
        a5 = subprocess.run([sys.executable, prog, "--what", "energy", "--truth", truth, "--runs"] + paths + ["--out", os.path.join(tmp, "out", "e2.json")], capture_output=True, text=True)
        ok &= check("it refuses a true-path file whose own check did not pass, a run whose own checks failed, and the energy without a graphics card named; none of the three writes a result",
                    a3.returncode == 1 and "nothing is analysed" in a3.stdout and a4.returncode == 1 and "did not pass their own checks" in a4.stdout and a5.returncode == 1 and "no graphics card" in a5.stdout
                    and not any(os.path.exists(os.path.join(tmp, "out", n)) for n in ("b2.json", "b3.json", "e2.json")))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
