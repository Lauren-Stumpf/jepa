"""
Tests of eval/steps_analyse_organic.py (R15, the measurement of the trained step models) on made-up molecules and
made-up "models" with known answers. No model, no cluster. The runner has its own tests
(python eval/steps_run_organic.py --selftest).
  python checks/test_steps_measure.py

The made-up world: molecules of one heavy atom at rest with three hydrogens on the x, y and z axes, each bond
swinging as a perfect spring with its own cycle time and its own place in the cycle at time 0. A made-up model is
the true path plus an error of each bond's length built by a known law:
  "adds"    every step adds eps x cos(2 pi x place of the swing at the step's start): for a bond whose cycle time
            is the step, every step adds the same amount, so after k steps the error is k x eps x cos(place);
            for other bonds the additions point different ways and stay small;
  "noise"   every step adds eps x a random number (no dependence on the place): the error grows as sqrt(k) for
            every bond alike;
  "gap"     as "noise", but twice as large for the bonds with a cycle near 12 fs, in every model, and growing
            with the square of the model's step: a difference between the two groups of bonds that has nothing to
            do with being in line;
  "gap11"   the same for the C-H bonds with a cycle near 10.9 fs (the fast C-H bonds of the look of 23 Dec 2026):
            twice as bad in every model, nothing to do with being in line with an 11 fs step;
  "slow"    every bond swings 0.5 in 100 too slowly, the same for all bonds: a timing error, nothing adds up in line.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval import vibrations as vb  # noqa: E402
from eval import vib_cycle_times as ct  # noqa: E402
from eval import steps_analyse_organic as sa  # noqa: E402

D0, SWING = 1.09, 0.05
TIMES = np.arange(-60.0, 421.0, 1.0)
START_TIMES = (0.0, 3.0, 6.0, 9.0)
ONE_TIMES = np.arange(0.0, 41.0, 5.0)
CH_NEAR, CH_FAR, CH_MIX = (11.9, 12.0, 12.1), (10.9, 13.2, 13.3), (11.9, 12.33, 12.55)       # 12.33: neither near nor far; 12.55: just far
NH_NEAR, NH_FAR, NH_MIX = (10.9, 11.0, 11.1), (10.3, 11.7, 11.8), (11.0, 11.7, 11.8)
STEPS = (4, 8, 9, 11, 12, 15, 16, 32)
ALL = "all molecules"
UNSEEN = "molecules never seen in training"


def check(text, cond):
    print(("PASS  " if cond else "FAIL  ") + text)
    return bool(cond)


def world(rng, n_ch=30, n_nh=18):
    """The true paths. Three kinds of molecule in turn: three near bonds, three far bonds, a mix. Three states each."""
    specs = [(6, (CH_NEAR, CH_FAR, CH_MIX)[i % 3]) for i in range(n_ch)] + [(7, (NH_NEAR, NH_FAR, NH_MIX)[i % 3]) for i in range(n_nh)]
    S = 3 * len(specs)
    q = np.zeros((len(TIMES), S, 4, 3)); p = np.zeros_like(q)
    numbers = np.zeros((S, 4), int); cyc = np.zeros((S, 3)); ph = np.zeros((S, 3)); molecule, split = [], []
    for m, (heavy, cycles) in enumerate(specs):
        for state in range(3):
            s = 3 * m + state
            numbers[s] = [heavy, 1, 1, 1]
            molecule.append(f"mol{m:02d}"); split.append("test" if m % 2 else "train")
            for b in range(3):
                T = cycles[b] + rng.uniform(-0.03, 0.03); f0 = rng.uniform(0, 1)
                cyc[s, b], ph[s, b] = T, f0
                q[:, s, 1 + b, b] = D0 + SWING * np.cos(vb.TWO_PI * (TIMES / T + f0))
                p[:, s, 1 + b, b] = -SWING * vb.TWO_PI / T * np.sin(vb.TWO_PI * (TIMES / T + f0)) * ct.MASS[1] / vb.FS
    z = {"times_fs": TIMES, "q": q, "p": p, "numbers": numbers, "cells": np.stack([np.eye(3) * 40.0] * S), "molecule": np.array(molecule), "split": np.array(split)}
    return z, cyc, ph


def place(cyc, ph, t):
    """The true place in the cycle of every made-up bond at time t (0 = fully stretched): [S, 3]."""
    return (t / cyc + ph) % 1.0


def law_errors(z, cyc, ph, step, law, eps, rng, K):
    """The error of every bond's length at every step of every rollout: [A, K + 1, S, 3]."""
    S = cyc.shape[0]
    E = np.zeros((len(START_TIMES), K + 1, S, 3))
    near12 = (z["numbers"][:, :1] == 6) & (np.abs(cyc - 12.0) <= 0.2)
    fast_ch = (z["numbers"][:, :1] == 6) & (np.abs(cyc - 10.9) <= 0.2)
    for a, ts in enumerate(START_TIMES):
        for k in range(1, K + 1):
            t = ts + (k - 1) * step
            if law == "adds":
                add = eps * np.cos(vb.TWO_PI * place(cyc, ph, t))
            elif law == "noise":
                add = eps * rng.normal(size=(S, 3))
            elif law == "gap":
                add = eps * (step / 12.0) ** 2 * np.where(near12, 2.0, 1.0) * rng.normal(size=(S, 3))
            elif law == "gap11":
                add = eps * (step / 12.0) ** 2 * np.where(fast_ch, 2.0, 1.0) * rng.normal(size=(S, 3))
            else:
                add = 0.0
            E[a, k] = E[a, k - 1] + add
        if law == "slow":                                     # the model's bond is where the true bond was 0.5 in 100 of the elapsed time earlier
            for k in range(K + 1):
                t = ts + k * step
                E[a, k] = SWING * (np.cos(vb.TWO_PI * ((t - 0.005 * k * step) / cyc + ph)) - np.cos(vb.TWO_PI * (t / cyc + ph)))
    return E


def fake_run(z, cyc, ph, step, law, eps, rng, rollout_fs=300.0, change=False, one_eps=None, broken=()):
    """A made-up model's file in the layout of eval/steps_run_organic.py. broken: starts whose rollouts come apart
    (one bond 1 A off) from step 3 on."""
    S = z["numbers"].shape[0]
    i0 = int(np.argmin(np.abs(TIMES))); per = int(step); K = int(rollout_fs // step)
    A = len(START_TIMES)
    E = law_errors(z, cyc, ph, step, law, eps, rng, K)
    RQ = np.zeros((A, K + 1, S, 4, 3)); RP = np.zeros_like(RQ)
    for a, ts in enumerate(START_TIMES):
        for k in range(K + 1):
            t = ts + k * step
            RQ[a, k] = z["q"][i0 + int(t)]; RP[a, k] = z["p"][i0 + int(t)]
            for b in range(3):
                RQ[a, k, :, 1 + b, b] += E[a, k, :, b]
    for s in broken:
        RQ[:, 3:, s, 1, 0] += 1.0
    one_eps = eps if one_eps is None else one_eps
    one_q = np.zeros((len(ONE_TIMES), S, 4, 3)); one_p = np.zeros_like(one_q)
    for i, t in enumerate(ONE_TIMES):
        one_q[i] = z["q"][i0 + int(t) + per]; one_p[i] = z["p"][i0 + int(t) + per]
        e = one_eps * np.cos(vb.TWO_PI * place(cyc, ph, t)) if law == "adds" else one_eps * rng.normal(size=(S, 3)) if law in ("noise", "gap", "gap11") else np.zeros((S, 3))
        for b in range(3):
            one_q[i, :, 1 + b, b] += e[:, b]
    q0 = RQ[:, 0].copy()
    return {"step_fs": float(step), "starts": S, "one_times_fs": ONE_TIMES, "one_q": one_q, "one_p": one_p, "start_times_fs": np.array(START_TIMES), "roll_steps": K,
            "roll_dq": (RQ - q0[:, None]).astype(np.float32), "roll_p": RP.astype(np.float32), "roll_q0": q0,
            "checks": {"passed": True}, "model": {"predicts_the_change_of_momentum": change}, "path": f"made-up {step:g} fs {law}{' change' if change else ''}", "law_errors": E}


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a, float) ** 2)))


def main():
    ok = True
    rng = np.random.default_rng(1)
    quiet = lambda *a, **k: None      # noqa: E731
    z, cyc, ph = world(rng)
    S = z["numbers"].shape[0]
    flat_cyc = cyc.reshape(-1); heavy = np.repeat(z["numbers"][:, 0], 3)
    mol_of_bond = np.repeat(np.arange(S) // 3, 3); unseen_bond = mol_of_bond % 2 == 1
    near_ch = (heavy == 6) & (np.abs(flat_cyc - 12.0) <= 0.2); far_ch = (heavy == 6) & (np.abs(flat_cyc - 12.0) >= 0.5)
    near_nh = (heavy == 7) & (np.abs(flat_cyc - 11.0) <= 0.2); far_nh = (heavy == 7) & (np.abs(flat_cyc - 11.0) >= 0.5)

    # ---- names and JSON
    ok &= check("kinds: C4-H1 and C3-H1 are C-H, N3-H1 is N-H, O2-H1 is O-H, O1-C3 and C4-C4 are bonds between heavier atoms",
                [sa.kind_of(n) for n in ("C4-H1", "C3-H1", "N3-H1", "O2-H1", "O1-C3", "C4-C4")] == ["C-H", "C-H", "N-H", "O-H", sa.HEAVY, sa.HEAVY])
    ok &= check("values that are not numbers become null in the output", sa.clean({"a": np.array([1.0, np.nan]), 2: np.float64("inf"), "c": np.bool_(True), "d": np.int64(3)}) == {"a": [1.0, None], "2": None, "c": True, "d": 3})

    # ---- the bonds from the true paths
    T = sa.prepare_truth(z, [float(s) for s in STEPS], START_TIMES, workers=1, log=quiet)
    ok &= check(f"{len(T['kind'])} bonds found ({S} starts x 3), kinds by the heavy atom, three bonds per start in the order of the hydrogens",
                len(T["kind"]) == 3 * S and all(T["rows"][s] == slice(3 * s, 3 * s + 3) for s in range(S))
                and np.array_equal(T["kind"], np.where(heavy == 6, "C-H", "N-H")) and np.array_equal(T["start"], np.repeat(np.arange(S), 3)) and np.array_equal(T["mol"], mol_of_bond)
                and np.array_equal(T["start_mol"], np.arange(S) // 3))
    ok &= check(f"cycle times recovered (largest difference {np.abs(T['cycle'] - flat_cyc).max():.3f} fs), every bond usable", np.abs(T["cycle"] - flat_cyc).max() < 0.05 and T["usable"].all())
    want = np.stack([place(cyc, ph, t).reshape(-1) for t in START_TIMES])
    diff = np.abs((T["place_at_start"] - want + 0.5) % 1.0 - 0.5)
    ok &= check(f"the place of the swing at each of the four start times is the made-up one (largest difference {diff.max():.3f} of a cycle; the four differ, so a wrong start time would show)",
                T["place_at_start"].shape == (4, 3 * S) and diff.max() < 0.02 and np.abs((want[1] - want[0] + 0.5) % 1.0 - 0.5).min() > 0.2)
    i12 = T["steps_fs"].index(12.0)
    exact12 = np.abs(flat_cyc - 12.0) < 0.04
    ok &= check(f"steps in line with a 12 fs step: bonds with a cycle of 12.0 fs at least 15, bonds of 10.9 fs at most 2 "
                f"({np.nanmin(T['steps_in_line'][exact12, i12]):.0f}; {np.nanmax(T['steps_in_line'][np.abs(flat_cyc - 10.9) < 0.04, i12]):.0f})",
                np.nanmin(T["steps_in_line"][exact12, i12]) >= 15 and np.nanmax(T["steps_in_line"][np.abs(flat_cyc - 10.9) < 0.04, i12]) <= 2)
    ok &= check(f"molecules: {len(T['molecules'])}, of which {int(T['molecule_never_seen'].sum())} never seen (those whose states are all in the test split)",
                len(T["molecules"]) == 48 and T["molecule_never_seen"].sum() == 24)
    z_mixed = dict(z); z_mixed["split"] = z["split"].copy(); z_mixed["split"][3] = "train"            # one state of molecule 1 was trained on
    T_mixed = sa.prepare_truth(z_mixed, [12.0], START_TIMES, workers=1, log=quiet)
    ok &= check("a molecule with one of its three states in the training split does not count as never seen", T_mixed["molecule_never_seen"].sum() == 23 and not T_mixed["molecule_never_seen"][1])

    # ---- errors of a model that is the truth, and of broken rollouts
    run = fake_run(z, cyc, ph, 12, "exact", 0.0, rng)
    err, intact, one, pos = sa.bond_errors(run, z, T)
    ok &= check(f"a model that is the truth: every error is zero (largest {np.nanmax(np.abs(err)):.1e} A; float32 storage), every rollout intact, one-step errors zero",
                err.shape == (4, 26, 3 * S) and np.isfinite(err).all() and np.abs(err).max() < 1e-6 and intact.all() and np.abs(one).max() < 1e-9
                and pos["hydrogens"][0].max() < 1e-12 and pos["hydrogens"][1].sum() == len(ONE_TIMES) * S * 3)
    run = fake_run(z, cyc, ph, 12, "exact", 0.0, rng)
    dq = run["roll_dq"].astype(float)
    dq[1, 5, 7, 2, 1] += 0.6                                  # start 7, second start time, step 5: one hydrogen 0.6 A off, back in place afterwards
    dq[2, 9:, 20] = np.nan                                    # start 20, third start time: not a number from step 9
    run["roll_dq"] = dq.astype(np.float32)
    err, intact, _, _ = sa.bond_errors(run, z, T)
    r7, r20 = T["rows"][7], T["rows"][20]
    ok &= check("a rollout with one bond 0.6 A off at step 5: used up to step 4 and not after, although the bond comes back; one that is not a number from step 9: used up to step 8; the others whole",
                intact[1, :5, 7].all() and not intact[1, 5:, 7].any() and np.isfinite(err[1, :5, r7]).all() and np.isnan(err[1, 5:, r7]).all()
                and intact[2, :9, 20].all() and not intact[2, 9:, 20].any() and np.isnan(err[2, 9:, r20]).all() and np.isfinite(err[2, :9, r20]).all()
                and intact.sum() == intact.size - 21 - 17 and np.isfinite(err[0]).all())
    ok &= check(f"share of rollouts intact at step 10 among the molecules of starts 6 to 8 and 18 to 20: {sa.intact_share(intact, 10, T, np.array([2, 6])):.4f} (22 of 24)",
                abs(sa.intact_share(intact, 10, T, np.array([2, 6])) - 22 / 24) < 1e-12 and sa.intact_share(intact, 4, T, np.array([2, 6])) == 1.0)
    # the errors of a made-up law come back bond by bond, step by step and start time by start time
    run = fake_run(z, cyc, ph, 9, "adds", 0.002, rng)
    err, _, one, _ = sa.bond_errors(run, z, T)
    want_err = run["law_errors"].reshape(4, -1, 3 * S)
    ok &= check(f"a made-up law: the measured error of every bond at every step and start time is the one put in (largest difference {np.abs(err - want_err).max():.1e} A)",
                err.shape == want_err.shape and np.abs(err - want_err).max() < 2e-7)

    # ---- the typical error and its drawings, against plain loops
    M = len(T["molecules"])
    y = rng.normal(size=(4, 3 * S)); y[0, 5] = np.nan
    mask = T["kind"] == "C-H"
    ss, cnt = sa.mol_sums(y, mask, T["mol"], M)
    by_hand_ss, by_hand_n = np.zeros(M), np.zeros(M)
    for a in range(4):
        for b in range(3 * S):
            if mask[b] and np.isfinite(y[a, b]):
                by_hand_ss[T["mol"][b]] += y[a, b] ** 2; by_hand_n[T["mol"][b]] += 1
    mols = np.flatnonzero(T["molecule_never_seen"])
    Dr = {"mols": mols, "draws": mols[rng.integers(0, len(mols), size=(500, len(mols)))]}
    v, d, c, m = sa.typical(ss, cnt, Dr)
    hand = np.sqrt(by_hand_ss[mols].sum() / by_hand_n[mols].sum())
    one_draw = np.sqrt(sum(by_hand_ss[i] for i in Dr["draws"][3]) / sum(by_hand_n[i] for i in Dr["draws"][3]))
    ok &= check(f"typical error over a subset of molecules: {v:.4f} (by plain loops {hand:.4f}); in one drawing {d[3]:.4f} ({one_draw:.4f}); {c} values in {m} molecules",
                np.allclose(ss, by_hand_ss) and np.allclose(cnt, by_hand_n) and abs(v - hand) < 1e-12 and abs(d[3] - one_draw) < 1e-12 and c == by_hand_n[mols].sum() and m == 15)
    ok &= check("readings: above zero by more than twice the uncertainty is held, below by more than twice is failed, between is undecided",
                [sa.reading(0.5, 0.2), sa.reading(-0.5, 0.2), sa.reading(0.3, 0.2), sa.reading(np.nan, 0.2)] == ["held", "failed", "undecided", "no reading"])

    # ---- the whole analysis: every step adds an error that depends on the place of the swing
    eps = 0.002
    law_runs = [fake_run(z, cyc, ph, s, "adds", eps, rng, one_eps=1e-4 * s ** 1.5) for s in STEPS]
    by_step = {r["step_fs"]: r for r in law_runs}
    out = sa.analyse(z, law_runs, workers=1, n_draws=300, log=quiet)
    res = out["by_molecules"][ALL]
    p1, p2 = res["prediction_1"], res["prediction_2"]
    m12 = p1["models"]["12"]

    def hand_typical(step, k, sel):
        return rms(by_step[step]["law_errors"][:, k].reshape(4, -1)[:, sel])
    hn, hf = hand_typical(12.0, 10, near_ch), hand_typical(12.0, 10, far_ch)
    ok &= check(f"prediction 1, 12 fs model after exactly 10 steps: near {m12['near_A']:.6f} A, far {m12['far_A']:.6f} A; by hand from the law {hn:.6f} and {hf:.6f} "
                f"(after 9 steps it would be {hand_typical(12.0, 9, near_ch):.6f}); {p1['near_bonds']} near and {p1['far_bonds']} far bonds of {p1['usable_bonds_of_the_kind']}",
                abs(m12["near_A"] - hn) < 1e-6 and abs(m12["far_A"] - hf) < 1e-6 and abs(hn - hand_typical(12.0, 9, near_ch)) > 1e-3
                and p1["near_bonds"] == 120 and p1["far_bonds"] == 120 and p1["usable_bonds_of_the_kind"] == 270 and m12["near_molecules"] == 20 and m12["near_values"] == 480)
    Dh = {s: hand_typical(s, 10, near_ch) - hand_typical(s, 10, far_ch) for s in (9.0, 12.0, 15.0)}
    Rh = {s: hand_typical(s, 10, near_ch) / hand_typical(s, 10, far_ch) for s in (9.0, 12.0, 15.0)}
    worse_d = max((9.0, 15.0), key=lambda s: Dh[s]); worse_r = max((9.0, 15.0), key=lambda s: Rh[s])
    ok &= check(f"prediction 1, the statistic of the difference is D(12) - the LARGER of D(9), D(15): {p1['difference']['statistic_A']:+.6f} A (by hand {Dh[12.0] - Dh[worse_d]:+.6f}; with the smaller it would be {Dh[12.0] - min(Dh[9.0], Dh[15.0]):+.6f}); "
                f"of the ratio: {p1['ratio']['statistic_as_a_factor']:.3f} (by hand {Rh[12.0] / Rh[worse_r]:.3f})",
                abs(p1["difference"]["statistic_A"] - (Dh[12.0] - Dh[worse_d])) < 1e-6 and p1["difference"]["larger_D_is_that_of_the_model_of_fs"] == worse_d and abs(Dh[9.0] - Dh[15.0]) > 1e-5
                and abs(p1["ratio"]["statistic_as_a_factor"] / (Rh[12.0] / Rh[worse_r]) - 1) < 1e-4 and p1["ratio"]["larger_ratio_is_that_of_the_model_of_fs"] == worse_r)
    # the uncertainty of D of one model against drawings made here, with another seed
    brng = np.random.default_rng(77); e10 = by_step[12.0]["law_errors"][:, 10].reshape(4, -1); Dd = []
    for _ in range(400):
        pick = brng.integers(0, 48, 48)
        w = np.bincount(pick, minlength=48)[mol_of_bond]
        Dd.append(np.sqrt((w[near_ch] * e10[:, near_ch] ** 2).sum() / (4 * w[near_ch].sum())) - np.sqrt((w[far_ch] * e10[:, far_ch] ** 2).sum() / (4 * w[far_ch].sum())))
    ok &= check(f"the uncertainty of D of the 12 fs model: {m12['difference_uncertainty_A']:.6f} A; from drawings of the molecules made here with another seed {np.std(Dd, ddof=1):.6f}",
                abs(m12["difference_uncertainty_A"] / np.std(Dd, ddof=1) - 1) < 0.25)
    # both statistics and their uncertainties with plain loops, from the drawings the analysis makes (seed 0: first all molecules, then the never seen)
    rng0 = np.random.default_rng(0)
    draws_all = np.arange(48)[rng0.integers(0, 48, size=(300, 48))]
    never = np.flatnonzero(np.arange(48) % 2 == 1)
    draws_un = never[rng0.integers(0, 24, size=(300, 24))]

    def by_hand_statistics(draws, mols, near, far, target, controls=(9.0, 15.0)):
        def D_and_lnR(weights):
            w = weights[mol_of_bond]
            out = {}
            for st in (target, *controls):
                e = by_step[st]["law_errors"][:, 10].reshape(4, -1)
                tn = np.sqrt((w[near] * e[:, near] ** 2).sum() / (4 * w[near].sum())); tf = np.sqrt((w[far] * e[:, far] ** 2).sum() / (4 * w[far].sum()))
                out[st] = (tn - tf, np.log(tn / tf))
            return (out[target][0] - max(out[c][0] for c in controls), out[target][1] - max(out[c][1] for c in controls))
        point = D_and_lnR(np.isin(np.arange(48), mols).astype(float))
        per = np.array([D_and_lnR(np.bincount(d, minlength=48).astype(float)) for d in draws])
        return point, per.std(axis=0, ddof=1)
    (hd, hr), (ud, ur) = by_hand_statistics(draws_all, np.arange(48), near_ch, far_ch, 12.0)
    ok &= check(f"prediction 1, both statistics and their uncertainties with plain loops over the same drawings: difference {p1['difference']['statistic_A']:+.6f} +- {p1['difference']['uncertainty_A']:.6f} A "
                f"(by hand {hd:+.6f} +- {ud:.6f}); logarithm of the ratio {p1['ratio']['its_logarithm']:+.4f} +- {p1['ratio']['uncertainty_of_the_logarithm']:.4f} (by hand {hr:+.4f} +- {ur:.4f})",
                abs(p1["difference"]["statistic_A"] - hd) < 1e-6 and abs(p1["difference"]["uncertainty_A"] / ud - 1) < 1e-3 and abs(p1["ratio"]["its_logarithm"] - hr) < 1e-4
                and abs(p1["ratio"]["uncertainty_of_the_logarithm"] / ur - 1) < 1e-3)
    (hd2, hr2), (ud2, ur2) = by_hand_statistics(draws_all, np.arange(48), near_nh, far_nh, 11.0)
    ok &= check(f"prediction 2 the same way, against the 9 and 15 fs models: difference {p2['difference']['statistic_A']:+.6f} +- {p2['difference']['uncertainty_A']:.6f} A (by hand {hd2:+.6f} +- {ud2:.6f})",
                abs(p2["difference"]["statistic_A"] - hd2) < 1e-6 and abs(p2["difference"]["uncertainty_A"] / ud2 - 1) < 1e-3 and abs(p2["ratio"]["its_logarithm"] - hr2) < 1e-4)
    un1 = out["by_molecules"][UNSEEN]["prediction_1"]
    (hd3, hr3), (ud3, ur3) = by_hand_statistics(draws_un, never, near_ch & unseen_bond, far_ch & unseen_bond, 12.0)
    ok &= check(f"prediction 1 over the molecules never seen, with drawings of those molecules only: difference {un1['difference']['statistic_A']:+.6f} +- {un1['difference']['uncertainty_A']:.6f} A (by hand {hd3:+.6f} +- {ud3:.6f})",
                abs(un1["difference"]["statistic_A"] - hd3) < 1e-6 and abs(un1["difference"]["uncertainty_A"] / ud3 - 1) < 1e-3 and abs(un1["ratio"]["uncertainty_of_the_logarithm"] / ur3 - 1) < 1e-3)
    ok &= check(f"prediction 1 reads 'held' on both statistics (difference {p1['difference']['reading']}, ratio {p1['ratio']['reading']}); prediction 2 (N-H, 11 fs) too "
                f"({p2['near_bonds']} near and {p2['far_bonds']} far bonds in {p2['models']['11']['near_molecules']} and {p2['models']['11']['far_molecules']} molecules)",
                p1["reading"] == "held" and p1["difference"]["reading"] == "held" and p1["ratio"]["reading"] == "held" and p2["reading"] == "held"
                and p2["near_bonds"] == 72 and p2["far_bonds"] == 90 and p2["models"]["11"]["near_molecules"] == 12 and m12["share_of_rollouts_intact_near"] == 1.0 and m12["share_of_rollouts_intact_far"] == 1.0
                and p1["comparison_models_fs"] == [9.0, 15.0] and p2["comparison_models_fs"] == [9.0, 15.0] and p2["step_of_the_model_in_line_fs"] == 11.0)
    un = out["by_molecules"][UNSEEN]
    ok &= check(f"the 24 molecules never seen: prediction 1 by hand too ({un['prediction_1']['models']['12']['near_A']:.6f} A against {hand_typical(12.0, 10, near_ch & unseen_bond):.6f}; "
                f"{un['prediction_1']['near_bonds']} near bonds in {un['prediction_1']['models']['12']['near_molecules']} molecules); prediction 2 has its near bonds in "
                f"{un['prediction_2']['models']['11']['near_molecules']} molecules and gives no reading",
                un["molecules"] == 24 and un["of_which_never_seen_in_training"] == 24 and abs(un["prediction_1"]["models"]["12"]["near_A"] - hand_typical(12.0, 10, near_ch & unseen_bond)) < 1e-6
                and un["prediction_1"]["near_bonds"] == 60 and un["prediction_1"]["models"]["12"]["near_molecules"] == 10 and un["prediction_1"]["difference"]["reading"] == "held"
                and un["prediction_1"]["reading"] == ("held" if un["prediction_1"]["ratio"]["reading"] == "held" else "undecided")
                and un["prediction_2"]["models"]["11"]["near_molecules"] == 6 and un["prediction_2"]["reading"].startswith("no reading: fewer than 8 molecules")
                and un["prediction_2"]["difference"]["reading"] == "held")
    look = res["models"]["12 fs"]["by_starting_place"]
    inl = look[f"C-H, in line with this step for {sa.IN_LINE} steps or more"]["by_steps"]; outl = look[f"C-H, in line for {sa.OUT_OF_LINE} steps or fewer"]["by_steps"]
    ok &= check(f"by the starting place, 12 fs model: for C-H bonds in line the part of the error that follows the starting place grows with the steps "
                f"({inl[0]['once_A']:.4f}, {inl[4]['once_A']:.4f}, {inl[9]['once_A']:.4f} A after 1, 5, 10 steps; eps = {eps}); for bonds out of line it stays below 4 x eps ({max(r['once_A'] for r in outl):.4f})",
                abs(inl[0]["once_A"] / eps - 1) < 0.1 and abs(inl[4]["once_A"] / (5 * eps) - 1) < 0.2 and inl[9]["once_A"] > 6 * eps and max(r["once_A"] for r in outl) < 4 * eps
                and inl[9]["once_A"] > 5 * inl[9]["once_uncertainty_A"])
    p3 = res["prediction_3"]["C-H"]
    ok &= check(f"prediction 3 on one-step errors made as 1e-4 x step^1.5: held, the 11 and 12 fs models within {max(abs(p3['factor_from_the_curve'][k] - 1) for k in ('11', '12')):.3f} of the curve",
                p3["reading"] == "held" and all(abs(p3["factor_from_the_curve"][k] - 1) < 0.05 for k in ("11", "12")) and p3["curve_through_the_models_of_fs"] == [4.0, 8.0, 9.0, 15.0, 16.0, 32.0])
    one12 = res["one_step"]["12"]["C-H"]
    ok &= check(f"one-step error of the 12 fs model, C-H: {one12['error_A']:.5f} A (made as 1e-4 x 12^1.5 x cos(place): {1e-4 * 12 ** 1.5 / np.sqrt(2):.5f}); {one12['values']} values",
                abs(one12["error_A"] / (1e-4 * 12 ** 1.5 / np.sqrt(2)) - 1) < 0.1 and one12["values"] == len(ONE_TIMES) * 270)
    hpos = res["one_step"]["12"]["position of hydrogens"]
    ok &= check(f"one-step position error of the hydrogens: {hpos['error_A']:.5f} A (the bond errors are along the bonds, so the same size over C-H and N-H together)",
                abs(hpos["error_A"] / (1e-4 * 12 ** 1.5 / np.sqrt(2)) - 1) < 0.1 and res["one_step"]["12"]["position of heavier atoms"]["error_A"] == 0.0)
    cur = res["models"]["12 fs"]["curves"]
    g_in = cur["groups"][f"C-H, in line with this step for {sa.IN_LINE} steps or more"]
    ok &= check(f"curves, 12 fs model: {cur['rollouts_intact'][0]} of {cur['rollouts']} rollouts intact at the start and {cur['rollouts_intact'][-1]} at the end; the in-line C-H curve rises from 0 to {g_in['error_A'][20]:.4f} A at step 20; "
                f"in the never-seen half {un['models']['12 fs']['curves']['rollouts']} rollouts and {un['models']['12 fs']['curves']['groups']['C-H, all']['bonds']} C-H bonds",
                cur["rollouts"] == 4 * S and cur["rollouts_intact"][0] == 4 * S and g_in["error_A"][0] == 0.0 and g_in["error_A"][20] > 10 * eps and len(g_in["error_A"]) == 26 and g_in["uncertainty_A"][20] > 0
                and un["models"]["12 fs"]["curves"]["rollouts"] == 2 * S and un["models"]["12 fs"]["curves"]["groups"]["C-H, all"]["bonds"] == 135 and cur["groups"]["C-H, all"]["bonds"] == 270)
    same = f"C-H, in line with a 12 fs step for {sa.IN_LINE} steps or more (the same bonds in every model)"
    in12 = (T["kind"] == "C-H") & T["usable"] & (T["steps_in_line"][:, T["steps_fs"].index(12.0)] >= sa.IN_LINE)
    c9 = res["models"]["9 fs"]["curves"]["groups"]
    ok &= check(f"curves of the same bonds in every model: the {c9[same]['bonds']} C-H bonds in line with a 12 fs step, in the 9 fs model after 10 steps {c9[same]['error_A'][10]:.6f} A (by hand {hand_typical(9.0, 10, in12):.6f}); "
                f"the 9 fs model's own in-line group has {c9[f'C-H, in line with this step for {sa.IN_LINE} steps or more']['bonds']} bonds; never seen, C-H all, 12 fs model after 10 steps "
                f"{un['models']['12 fs']['curves']['groups']['C-H, all']['error_A'][10]:.6f} A (by hand {hand_typical(12.0, 10, (heavy == 6) & unseen_bond):.6f})",
                c9[same]["bonds"] == int(in12.sum()) == cur["groups"][same]["bonds"] and in12.sum() > 100 and abs(c9[same]["error_A"][10] - hand_typical(9.0, 10, in12)) < 1e-6
                and c9[f"C-H, in line with this step for {sa.IN_LINE} steps or more"]["bonds"] == 0 and c9[same]["share_of_rollouts_intact"][10] == 1.0
                and abs(un["models"]["12 fs"]["curves"]["groups"]["C-H, all"]["error_A"][10] - hand_typical(12.0, 10, (heavy == 6) & unseen_bond)) < 1e-6
                and un["models"]["12 fs"]["by_starting_place"][same]["bonds"] == int((in12 & unseen_bond).sum()))
    p4a = res["prediction_4"]
    ok &= check(f"prediction 4 in the whole analysis is on C-H bonds only: 12 fs model at 180 fs {p4a['times'][-1]['error_12fs_A']:.6f} A over {p4a['times'][-1]['values']} values (by hand over the C-H bonds {hand_typical(12.0, 15, heavy == 6):.6f}; "
                f"over all bonds to hydrogen it would be {hand_typical(12.0, 15, heavy > 0):.6f})",
                abs(p4a["times"][-1]["error_12fs_A"] - hand_typical(12.0, 15, heavy == 6)) < 1e-6 and p4a["times"][-1]["values"] == 4 * 270 and abs(hand_typical(12.0, 15, heavy == 6) - hand_typical(12.0, 15, heavy > 0)) > 1e-4)
    ok &= check("the summary lines can be made from the output, and name the readings", any("prediction_1" in line and "held" in line for line in sa.summary(out)) and len(sa.summary(out)) > 12)

    # ---- the look at the fast C-H bonds (23 Dec 2026): C-H bonds in line with an 11 fs step, 11 fs model against 9 and 15 fs
    sil11 = T["steps_in_line"][:, T["steps_fs"].index(11.0)]
    in11 = (T["kind"] == "C-H") & T["usable"] & (sil11 >= sa.IN_LINE); out11 = (T["kind"] == "C-H") & T["usable"] & (sil11 <= sa.OUT_OF_LINE)
    look_all = res["look_fast_c_h"]; lk = look_all["reading_after_10_steps"]; l11 = lk["models"]["11"]
    ok &= check(f"the look's two groups: the {int(in11.sum())} C-H bonds in line with an 11 fs step for {sa.IN_LINE} steps or more are exactly the bonds made with a cycle of 10.9 fs (in {len(np.unique(mol_of_bond[in11]))} molecules); "
                f"{int(out11.sum())} C-H bonds are in line with it for {sa.OUT_OF_LINE} steps or fewer; no bond is in both and some C-H bonds are in neither",
                np.array_equal(in11, (heavy == 6) & (np.abs(flat_cyc - 10.9) <= 0.05)) and in11.sum() == 30 and len(np.unique(mol_of_bond[in11])) == 10 and out11.sum() >= 100 and not (in11 & out11).any()
                and (in11 | out11).sum() < 270 and lk["near_bonds"] == int(in11.sum()) and lk["far_bonds"] == int(out11.sum()) and lk["usable_bonds_of_the_kind"] == 270
                and "11 fs step" in lk["near_is"] and "or more" in lk["near_is"] and "or fewer" in lk["far_is"])
    ok &= check(f"the look, 11 fs model after exactly 10 steps: in line {l11['near_A']:.6f} A, out of line {l11['far_A']:.6f} A (by hand from the law {hand_typical(11.0, 10, in11):.6f} and {hand_typical(11.0, 10, out11):.6f}; "
                f"with the groups of prediction 1 it would be {hand_typical(11.0, 10, near_ch):.6f} and {hand_typical(11.0, 10, far_ch):.6f}); {l11['near_values']} values in {l11['near_molecules']} molecules",
                abs(l11["near_A"] - hand_typical(11.0, 10, in11)) < 1e-6 and abs(l11["far_A"] - hand_typical(11.0, 10, out11)) < 1e-6 and abs(hand_typical(11.0, 10, in11) - hand_typical(11.0, 10, near_ch)) > 1e-3
                and l11["near_values"] == 4 * 30 and l11["near_molecules"] == 10 and l11["far_molecules"] >= 20 and lk["step_of_the_model_in_line_fs"] == 11.0 and lk["comparison_models_fs"] == [9.0, 15.0] and lk["after_steps"] == 10)
    (hdl, hrl), (udl, url) = by_hand_statistics(draws_all, np.arange(48), in11, out11, 11.0)
    ok &= check(f"the look's two statistics and their uncertainties with plain loops over the same drawings: gap(11) - larger gap {lk['difference']['statistic_A']:+.6f} +- {lk['difference']['uncertainty_A']:.6f} A "
                f"(by hand {hdl:+.6f} +- {udl:.6f}); logarithm of the ratio {lk['ratio']['its_logarithm']:+.4f} +- {lk['ratio']['uncertainty_of_the_logarithm']:.4f} (by hand {hrl:+.4f} +- {url:.4f})",
                abs(lk["difference"]["statistic_A"] - hdl) < 1e-6 and abs(lk["difference"]["uncertainty_A"] / udl - 1) < 1e-3 and abs(lk["ratio"]["its_logarithm"] - hrl) < 1e-4
                and abs(lk["ratio"]["uncertainty_of_the_logarithm"] / url - 1) < 1e-3)
    lku = un["look_fast_c_h"]["reading_after_10_steps"]
    ok &= check(f"errors that add up in line: the look reads 'held' over all molecules ('{lk['reading']}'); over the never seen its in-line bonds are in {lku['models']['11']['near_molecules']} molecules and it gives no reading",
                lk["reading"] == "held" and lk["difference"]["reading"] == "held" and lk["ratio"]["reading"] == "held" and lku["models"]["11"]["near_molecules"] == 5
                and lku["reading"].startswith("no reading: fewer than 8 molecules") and lku["near_bonds"] == int((in11 & unseen_bond).sum()))
    also = look_all["description_after_other_steps"]
    ok &= check(f"the look after 1, 5 and 20 steps is given beside it: after 1 step in line {also['1']['models']['11']['near_A']:.6f} A (by hand {hand_typical(11.0, 1, in11):.6f}), after 20 steps {also['20']['models']['11']['near_A']:.6f} A "
                f"(by hand {hand_typical(11.0, 20, in11):.6f}); the 16 fs model, which has 18 steps, is not among the models after 20 steps",
                list(also) == ["1", "5", "20"] and [also[k]["after_steps"] for k in also] == [1, 5, 20] and look_all["read_after_steps"] == 10
                and abs(also["1"]["models"]["11"]["near_A"] - hand_typical(11.0, 1, in11)) < 1e-6 and abs(also["20"]["models"]["11"]["near_A"] - hand_typical(11.0, 20, in11)) < 1e-6
                and abs(also["5"]["models"]["9"]["far_A"] - hand_typical(9.0, 5, out11)) < 1e-6 and "16" not in also["20"]["models"] and "16" in also["5"]["models"])
    same11 = f"C-H, in line with a 11 fs step for {sa.IN_LINE} steps or more (the same bonds in every model)"
    out_same11 = f"C-H, in line with a 11 fs step for {sa.OUT_OF_LINE} steps or fewer (the same bonds in every model)"
    c15 = res["models"]["15 fs"]["curves"]["groups"]
    ok &= check(f"curves of the look's two groups in every model: 9 fs model after 10 steps, in line {c9[same11]['error_A'][10]:.6f} A (by hand {hand_typical(9.0, 10, in11):.6f}); 15 fs model, out of line {c15[out_same11]['error_A'][10]:.6f} A "
                f"(by hand {hand_typical(15.0, 10, out11):.6f}); the groups of 22 Dec keep their names and no group out of line with a 12 fs step was added",
                c9[same11]["bonds"] == 30 == c15[same11]["bonds"] and c9[out_same11]["bonds"] == int(out11.sum()) and abs(c9[same11]["error_A"][10] - hand_typical(9.0, 10, in11)) < 1e-6
                and abs(c15[out_same11]["error_A"][10] - hand_typical(15.0, 10, out11)) < 1e-6 and same in c9 and not any("12 fs step" in k and "or fewer" in k for k in c9)
                and not any("N-H" in k and "or fewer (the same bonds" in k for k in c9) and same11 in res["models"]["12 fs"]["by_starting_place"])
    alsou = un["look_fast_c_h"]["description_after_other_steps"]
    ok &= check(f"the description has numbers and no verdict: no 'reading' in it or in its two statistics, the comparison models are the 9 and 15 fs models, and under the never seen it is over the never seen "
                f"(after 5 steps, 11 fs model in line {alsou['5']['models']['11']['near_A']:.6f} A; by hand over their bonds {hand_typical(11.0, 5, in11 & unseen_bond):.6f}, over all {hand_typical(11.0, 5, in11):.6f})",
                all("reading" not in also[k] and "reading" not in also[k]["difference"] and "reading" not in also[k]["ratio"] and also[k]["verdict"].startswith("none") and also[k]["comparison_models_fs"] == [9.0, 15.0]
                    and also[k]["step_of_the_model_in_line_fs"] == 11.0 and "statistic_A" in also[k]["difference"] for k in also)
                and abs(alsou["5"]["models"]["11"]["near_A"] - hand_typical(11.0, 5, in11 & unseen_bond)) < 1e-6 and abs(also["5"]["models"]["11"]["near_A"] - hand_typical(11.0, 5, in11)) < 1e-6
                and abs(hand_typical(11.0, 5, in11 & unseen_bond) - hand_typical(11.0, 5, in11)) > 1e-5 and abs(alsou["20"]["models"]["15"]["far_A"] - hand_typical(15.0, 20, out11 & unseen_bond)) < 1e-6
                and abs(also["5"]["difference"]["statistic_A"] - ((hand_typical(11.0, 5, in11) - hand_typical(11.0, 5, out11)) - max(hand_typical(c, 5, in11) - hand_typical(c, 5, out11) for c in (9.0, 15.0)))) < 1e-6)
    look_lines = [line for line in sa.summary(out) if "look at the fast C-H bonds" in line]

    def model_part(lab, m):
        return (f"| {lab} fs model: in line {sa.num(m['near_A'])} A ({m['near_molecules']} molecules), out of line {sa.num(m['far_A'])} A ({m['far_molecules']} molecules), "
                f"gap {sa.num(m['difference_A'], '+.4f')} +- {sa.num(m['difference_uncertainty_A'])} A, ratio {sa.num(m['ratio'], '.2f')}")
    hand_models = {(k, lab): hand_typical(float(lab), k, in11) for k in (1, 5, 10, 20) for lab in ("9", "11", "12", "15")}
    shown = lambda k, lab: (sa.num(hand_typical(float(lab), k, in11)), sa.num(hand_typical(float(lab), k, out11)))      # noqa: E731  the two errors as the line prints them
    distinct = (len({shown(10, lab) for lab in ("9", "11", "12", "15")}) == 4 and len({shown(k, "11") for k in (1, 5, 10, 20)}) == 4 and len({shown(k, "15") for k in (1, 5, 10, 20)}) == 4
                and model_part("11", lk["models"]["11"]) != model_part("11", lku["models"]["11"]))     # so that a line with another model's, another step's or the other subset's numbers cannot pass
    r_all, d1, d5, d20, r_un = look_lines[0], look_lines[1], look_lines[2], look_lines[3], look_lines[4]
    ok &= check("the summary's lines of the look, checked number by number against the output: the reading's line has the 9, 11, 12 and 15 fs models' own numbers after 10 steps, the statistic and the extra that would have shown; "
                "the lines after 1, 5 and 20 steps have those steps' numbers; the never-seen lines have the never-seen numbers; the printed errors differ between the four models after 10 steps, between the four numbers of steps and between the two sets of molecules, so a mix-up would show",
                len(look_lines) == 8 and distinct
                and r_all.startswith(f"look at the fast C-H bonds, after 10 steps (the reading): {lk['near_bonds']} bonds in line with an 11 fs step, {lk['far_bonds']} out of line: held |")
                and all(model_part(lab, lk["models"][lab]) in r_all for lab in ("9", "11", "12", "15")) and all(abs(lk["models"][lab]["near_A"] - hand_models[(10, lab)]) < 1e-6 for lab in ("9", "11", "12", "15"))
                and r_all.index("| 9 fs model") < r_all.index("| 11 fs model") < r_all.index("| 12 fs model") < r_all.index("| 15 fs model") and "| 8 fs model" not in r_all and "| 16 fs model" not in r_all
                and f"gap(11) - larger gap (that of the {lk['difference']['larger_D_is_that_of_the_model_of_fs']:g} fs model) = {sa.num(lk['difference']['statistic_A'], '+.4f')} +- {sa.num(lk['difference']['uncertainty_A'])} A: held; " in r_all
                and f"ratio: {sa.num(lk['ratio']['statistic_as_a_factor'], '.2f')} times the larger ratio" in r_all and r_all.rstrip().endswith("(the statistic plus twice its uncertainty)")
                and f"an extra that would have shown: {sa.num(lk['difference']['statistic_A'] + 2 * lk['difference']['uncertainty_A'], '.4f')} A" in r_all
                and d1.startswith("look at the fast C-H bonds, after 1 step (description, no verdict): ") and d5.startswith("look at the fast C-H bonds, after 5 steps (description, no verdict): ")
                and d20.startswith("look at the fast C-H bonds, after 20 steps (description, no verdict): ")
                and all(model_part(lab, also[k]["models"][lab]) in line for k, line in (("1", d1), ("5", d5), ("20", d20)) for lab in ("9", "11", "12", "15"))
                and all(abs(also[str(k)]["models"][lab]["near_A"] - hand_models[(k, lab)]) < 1e-6 for k in (1, 5, 20) for lab in ("9", "11", "12", "15"))
                and r_un.startswith("look at the fast C-H bonds, after 10 steps (the check beside the reading): ") and model_part("11", lku["models"]["11"]) in r_un
                and model_part("11", lk["models"]["11"]) not in r_un and model_part("15", alsou["20"]["models"]["15"]) in look_lines[7])
    ok &= check("no verdict word on a description line; on the never-seen line, where the look has no reading, the two statistics carry no verdict word either",
                all(not any(w in line for w in ("held", "failed", "undecided")) for line in (d1, d5, d20, look_lines[5], look_lines[6], look_lines[7]))
                and "no reading: fewer than 8 molecules" in r_un and not any(w in r_un for w in ("held", "failed", "undecided")) and "gap(11) - larger gap" in r_un and "gap(11) - larger gap" in d5
                and "an extra that would have shown" not in r_un and not any("an extra that would have shown" in line for line in (d1, d5, d20)))

    # ---- errors that do not depend on the place: nothing may read as "held"
    noise_runs = [fake_run(z, cyc, ph, s, "noise", eps, rng) for s in STEPS]
    rn = sa.analyse(z, noise_runs, workers=1, n_draws=300, log=quiet)["by_molecules"][ALL]
    n12 = rn["prediction_1"]["models"]["12"]
    ok &= check(f"errors that do not depend on the place: near and far alike ({n12['near_A']:.4f} and {n12['far_A']:.4f} A after 10 steps; eps x sqrt 10 = {eps * np.sqrt(10):.4f}); "
                f"predictions 1 and 2 do not read 'held' ({rn['prediction_1']['reading']}, {rn['prediction_2']['reading']})",
                abs(n12["near_A"] / (eps * np.sqrt(10)) - 1) < 0.1 and abs(n12["ratio"] - 1) < 0.12 and rn["prediction_1"]["reading"] != "held" and rn["prediction_2"]["reading"] != "held")
    ln = rn["look_fast_c_h"]["reading_after_10_steps"]
    ok &= check(f"errors that do not depend on the place: the look does not read 'held' ('{ln['reading']}'; 11 fs model in line {ln['models']['11']['near_A']:.4f} A, out of line {ln['models']['11']['far_A']:.4f} A)",
                ln["reading"] != "held" and abs(ln["models"]["11"]["ratio"] - 1) < 0.25)
    cn = rn["models"]["12 fs"]["curves"]["groups"]["C-H, all"]
    ok &= check(f"curves: the error grows as the square root of the steps ({cn['error_A'][4]:.4f}, {cn['error_A'][16]:.4f} A after 4 and 16 steps; made as {eps * 2:.4f} and {eps * 4:.4f})",
                abs(cn["error_A"][4] / (2 * eps) - 1) < 0.08 and abs(cn["error_A"][16] / (4 * eps) - 1) < 0.08)

    # ---- a timing error that is the same for all bonds: nothing adds up in line, yet the starting place shows a growing pattern
    slow_runs = [fake_run(z, cyc, ph, s, "slow", 0.0, rng) for s in STEPS]
    rs = sa.analyse(z, slow_runs, workers=1, n_draws=300, log=quiet)["by_molecules"][ALL]
    s12 = rs["prediction_1"]["models"]["12"]
    sl = rs["models"]["12 fs"]["by_starting_place"][f"C-H, in line with this step for {sa.IN_LINE} steps or more"]["by_steps"]
    ok &= check(f"every bond 0.5 in 100 too slow: near and far bonds have errors of the same size after 10 steps of the 12 fs model (ratio {s12['ratio']:.2f}); predictions 1 and 2 do not read 'held' "
                f"({rs['prediction_1']['reading']}, {rs['prediction_2']['reading']})",
                abs(s12["ratio"] - 1) < 0.25 and rs["prediction_1"]["reading"] != "held" and rs["prediction_2"]["reading"] != "held")
    ok &= check(f"and yet 'by the starting place' grows for the bonds in line ({sl[0]['once_A']:.4f}, {sl[4]['once_A']:.4f}, {sl[9]['once_A']:.4f} A after 1, 5, 10 steps): this is why it is a description and not evidence",
                sl[9]["once_A"] > 4 * sl[0]["once_A"] and sl[9]["once_A"] > 3 * sl[9]["once_uncertainty_A"])

    # ---- a difference between the two groups of bonds that is there in every model and grows with the step
    gap_runs = [fake_run(z, cyc, ph, s, "gap", eps, rng) for s in STEPS]
    rg = sa.analyse(z, gap_runs, workers=1, n_draws=300, log=quiet)["by_molecules"][ALL]["prediction_1"]
    ok &= check(f"near bonds twice as bad in every model, errors growing with the step: ratios {rg['models']['9']['ratio']:.2f}, {rg['models']['12']['ratio']:.2f}, {rg['models']['15']['ratio']:.2f} at 9, 12, 15 fs; "
                f"the difference reads '{rg['difference']['reading']}' ({rg['difference']['statistic_A']:+.4f} +- {rg['difference']['uncertainty_A']:.4f} A: D is largest for the 15 fs model, only because its errors are larger), "
                f"the ratio '{rg['ratio']['reading']}' (factor {rg['ratio']['statistic_as_a_factor']:.2f}); neither reads 'held', and the prediction is their common reading or undecided ('{rg['reading']}')",
                all(abs(rg["models"][k]["ratio"] - 2.0) < 0.3 for k in ("9", "12", "15")) and rg["difference"]["larger_D_is_that_of_the_model_of_fs"] == 15.0
                and rg["difference"]["statistic_A"] < 0 and rg["difference"]["reading"] != "held" and rg["ratio"]["reading"] != "held" and abs(np.log(rg["ratio"]["statistic_as_a_factor"])) < 0.3
                and rg["reading"] in ("undecided", "failed") and rg["reading"] == (rg["difference"]["reading"] if rg["difference"]["reading"] == rg["ratio"]["reading"] else "undecided"))

    # ---- the fast C-H bonds twice as bad in every model (what the look of 23 Dec has to tell apart from adding up in line)
    gap11_runs = [fake_run(z, cyc, ph, s, "gap11", eps, rng) for s in STEPS]
    r11 = sa.analyse(z, gap11_runs, workers=1, n_draws=300, log=quiet)["by_molecules"][ALL]
    lg = r11["look_fast_c_h"]["reading_after_10_steps"]
    ok &= check(f"fast C-H bonds twice as bad in every model, errors growing with the step: ratios {lg['models']['9']['ratio']:.2f}, {lg['models']['11']['ratio']:.2f}, {lg['models']['15']['ratio']:.2f} at 9, 11, 15 fs; "
                f"the 11 fs model's gap is {lg['models']['11']['difference_A']:+.4f} A, and still the look does not read 'held' (difference '{lg['difference']['reading']}', ratio '{lg['ratio']['reading']}', look '{lg['reading']}'); "
                f"prediction 1 is not touched by these bonds being worse ('{r11['prediction_1']['reading']}')",
                all(abs(lg["models"][k]["ratio"] - 2.0) < 0.45 for k in ("9", "11", "15")) and lg["models"]["11"]["difference_A"] > 2 * lg["models"]["11"]["difference_uncertainty_A"]
                and lg["difference"]["larger_D_is_that_of_the_model_of_fs"] == 15.0 and lg["difference"]["reading"] != "held" and lg["ratio"]["reading"] != "held" and lg["reading"] != "held"
                and r11["prediction_1"]["reading"] != "held")

    # ---- rollouts that come apart
    apart9 = [r if r["step_fs"] != 9 else fake_run(z, cyc, ph, 9, "adds", eps, rng, broken=range(0, S, 5)) for r in law_runs]
    ra = sa.analyse(z, apart9, workers=1, n_draws=300, log=quiet)["by_molecules"][ALL]["prediction_1"]
    near_starts = np.unique(np.flatnonzero(near_ch) // 3); far_starts = np.unique(np.flatnonzero(far_ch) // 3)
    want_near = 1 - np.isin(near_starts, np.arange(0, S, 5)).mean(); want_far = 1 - np.isin(far_starts, np.arange(0, S, 5)).mean()
    ok &= check(f"one rollout in five of the 9 fs model comes apart at step 3: of the rollouts that hold near bonds {ra['models']['9']['share_of_rollouts_intact_near']:.3f} are intact after 10 steps, of those that hold far bonds "
                f"{ra['models']['9']['share_of_rollouts_intact_far']:.3f} (by hand {want_near:.3f} and {want_far:.3f}); prediction 1 gives no reading and names the 9 fs model",
                abs(ra["models"]["9"]["share_of_rollouts_intact_near"] - want_near) < 1e-9 and abs(ra["models"]["9"]["share_of_rollouts_intact_far"] - want_far) < 1e-9
                and ra["reading"].startswith("no reading: fewer than 0.9 of the rollouts that hold") and "[9.0]" in ra["reading"])
    # only starts WITHOUT C-H bonds come apart (the N-H molecules): prediction 1 keeps its reading
    apart_nh = [r if r["step_fs"] != 9 else fake_run(z, cyc, ph, 9, "adds", eps, np.random.default_rng(3), broken=range(90, S)) for r in law_runs]
    rb = sa.analyse(z, apart_nh, workers=1, n_draws=300, log=quiet)["by_molecules"][ALL]
    ok &= check(f"every rollout of the N-H molecules comes apart in the 9 fs model: prediction 1 (C-H) still reads '{rb['prediction_1']['reading']}', prediction 2 (N-H) has no reading",
                rb["prediction_1"]["reading"] == "held" and rb["prediction_1"]["models"]["9"]["share_of_rollouts_intact_near"] == 1.0 and rb["prediction_2"]["reading"].startswith("no reading"))

    # ---- predictions 1 and 2 on arrays made here: which reading counts, and the least number of molecules
    Dall = {"mols": np.arange(M), "draws": rng.integers(0, M, size=(300, M))}
    nearT = (T["kind"] == "C-H") & T["usable"] & (np.abs(T["cycle"] - 12.0) <= sa.NEAR_FS); farT = (T["kind"] == "C-H") & T["usable"] & (np.abs(T["cycle"] - 12.0) >= sa.FAR_FS)
    whole = {st: np.ones((4, 11, S), bool) for st in (9.0, 12.0, 15.0)}

    def made(sd_near, sd_far):
        e = rng.normal(size=(4, 11, 3 * S)) * sd_far
        e[:, :, nearT] = rng.normal(size=(4, 11, int(nearT.sum()))) * sd_near
        return e
    # the model in line: near twice as bad as far but both tiny; the comparison models: near and far alike and a hundred times larger
    Es = {12.0: made(2e-4, 1e-4), 9.0: made(1e-2, 1e-2), 15.0: made(1e-2, 1e-2)}
    q1 = sa.prediction_in_line(Es, whole, T, "C-H", 12.0, (9.0, 15.0), Dall)
    ok &= check(f"a ratio that reads 'held' (factor {q1['ratio']['statistic_as_a_factor']:.2f}) with a difference that does not ('{q1['difference']['reading']}', {q1['difference']['statistic_A']:+.5f} +- {q1['difference']['uncertainty_A']:.5f} A): "
                f"the prediction is undecided, so the reading is not taken from the ratio alone",
                q1["ratio"]["reading"] == "held" and q1["difference"]["reading"] != "held" and q1["reading"] == "undecided")
    for text, model, group in (("the near bonds of the 9 fs model", 9.0, nearT), ("the far bonds of the 15 fs model", 15.0, farT), ("the near bonds of the model in line", 12.0, nearT)):
        Ex = {k: v.copy() for k, v in Es.items()}
        keep = np.isin(T["mol"], np.unique(T["mol"][group])[:7])
        Ex[model][:, 10][:, group & ~keep] = np.nan
        q = sa.prediction_in_line(Ex, whole, T, "C-H", 12.0, (9.0, 15.0), Dall)
        ok &= check(f"values of {text} after 10 steps in 7 molecules only: no reading, naming that model", q["reading"].startswith("no reading: fewer than 8 molecules") and f"[{model}]" in q["reading"])

    # ---- the look and the groups of the curves on a table of bonds changed by hand: bonds that are not usable, numbers of steps in line at the limits
    T2 = dict(T); T2["steps_in_line"] = T["steps_in_line"].copy(); T2["usable"] = T["usable"].copy()
    col11, col12, col9 = T["steps_fs"].index(11.0), T["steps_fs"].index(12.0), T["steps_fs"].index(9.0)
    chb = np.flatnonzero(T["kind"] == "C-H")
    by_mol = [chb[T["mol"][chb] == m] for m in range(30)]                                      # the nine C-H bond rows of each of the 30 C-H molecules
    set11 = {}
    for m in range(30):                                                                       # column of the 11 fs step. Per molecule: its first state holds a bond in line only, its second bonds out of line only, its third both
        values = ((8, 7, 7, 2, 3, 4, 20, 2, 4), (9, 3, 3, 0, 4, 4, 9, 1, 3), (20, 4, 7, 1, 3, 3, 8, 0, 4))[m % 3]
        for j, b in enumerate(by_mol[m]):
            T2["steps_in_line"][b, col11] = values[j]; set11[b] = values[j]
    off = np.array([by_mol[0][0], by_mol[1][6], by_mol[2][3], by_mol[3][7], by_mol[4][4]])      # not usable: bonds in line 8 and 9 steps, 1 and 2 steps, and one of 4 steps
    T2["usable"][off] = False
    v11 = T2["steps_in_line"][:, col11]
    hand_near = np.array([T2["kind"][b] == "C-H" and T2["usable"][b] and v11[b] >= 8 for b in range(3 * S)]); hand_far = np.array([T2["kind"][b] == "C-H" and T2["usable"][b] and v11[b] <= 2 for b in range(3 * S)])
    whole11 = {st: np.ones((4, 11, S), bool) for st in (9.0, 11.0, 15.0)}
    Eh = {st: rng.normal(size=(4, 11, 3 * S)) * sd for st, sd in ((9.0, 0.003), (11.0, 0.004), (15.0, 0.005))}
    Eh[11.0][:, :, hand_near] *= 3.0
    qh = sa.look_in_line(Eh, whole11, T2, "C-H", 11.0, (9.0, 15.0), Dall)
    ok &= check(f"the look on a table changed by hand: in line are the usable C-H bonds with 8, 9 or 20 steps ({qh['near_bonds']}; by hand {int(hand_near.sum())}), not those with 7; out of line those with 0, 1 or 2 ({qh['far_bonds']}; by hand "
                f"{int(hand_far.sum())}), not those with 3 or 4; the five bonds that are not usable are in neither and not among the {qh['usable_bonds_of_the_kind']} usable; errors {qh['models']['11']['near_A']:.6f} and {qh['models']['11']['far_A']:.6f} A by hand too",
                qh["near_bonds"] == int(hand_near.sum()) == 30 * 2 - 2 and qh["far_bonds"] == int(hand_far.sum()) == 30 * 2 - 2 and qh["usable_bonds_of_the_kind"] == 270 - 5
                and all(T["start"][by_mol[m][j]] == T["start"][by_mol[m][0]] + j // 3 for m in (0, 7, 29) for j in range(9))
                and abs(qh["models"]["11"]["near_A"] - rms(Eh[11.0][:, 10][:, hand_near])) < 1e-12 and abs(qh["models"]["11"]["far_A"] - rms(Eh[11.0][:, 10][:, hand_far])) < 1e-12
                and abs(qh["models"]["15"]["near_A"] - rms(Eh[15.0][:, 10][:, hand_near])) < 1e-12 and qh["reading"] == "held"
                and not hand_near[off].any() and not hand_far[off].any() and (v11[off] >= 8).sum() == 2 and (v11[off] <= 2).sum() == 2)
    g9 = sa.groups_for(T2, col9); g11 = sa.groups_for(T2, col11)
    v12, v9 = T2["steps_in_line"][:, col12], T2["steps_in_line"][:, col9]
    is_ch = T2["kind"] == "C-H"
    ok &= check("the groups of the curves on that table: the two groups of the look are the look's bonds in the 9 fs model's groups and in the 11 fs model's; the group of the 12 fs step and the model's own groups leave out the bonds that are not usable",
                np.array_equal(g9[same11], hand_near) and np.array_equal(g9[out_same11], hand_far) and np.array_equal(g11[same11], hand_near) and np.array_equal(g11[out_same11], hand_far)
                and np.array_equal(g9[same], is_ch & T2["usable"] & (v12 >= 8)) and (is_ch & ~T2["usable"] & (v12 >= 8)).any()
                and np.array_equal(g11[f"C-H, in line with this step for {sa.IN_LINE} steps or more"], hand_near) and np.array_equal(g11[f"C-H, in line for {sa.OUT_OF_LINE} steps or fewer"], hand_far)
                and np.array_equal(g9[f"C-H, in line for {sa.OUT_OF_LINE} steps or fewer"], is_ch & T2["usable"] & (v9 <= 2)) and np.array_equal(g9["C-H, all"], is_ch) and g9["C-H, all"].sum() == 270)
    # rollouts lost: the shares are over the starts that hold the look's bonds, and too many lost takes the reading away
    near_starts11 = np.unique(T2["start"][hand_near]); far_starts11 = np.unique(T2["start"][hand_far])
    only_far = np.setdiff1d(far_starts11, near_starts11); only_near = np.setdiff1d(near_starts11, far_starts11)
    lost = {st: v.copy() for st, v in whole11.items()}; lost[15.0][:, 6:, only_far[:4]] = False; lost[15.0][1, 6:, only_near[0]] = False
    ql = sa.look_in_line(Eh, lost, T2, "C-H", 11.0, (9.0, 15.0), Dall)
    want_n = lost[15.0][:, 10][:, near_starts11].mean(); want_f = lost[15.0][:, 10][:, far_starts11].mean()
    ok &= check(f"the look with rollouts of the 15 fs model lost: of the rollouts that hold bonds in line {ql['models']['15']['share_of_rollouts_intact_near']:.4f} are intact after 10 steps (by hand {want_n:.4f}), of those that hold bonds out of line "
                f"{ql['models']['15']['share_of_rollouts_intact_far']:.4f} (by hand {want_f:.4f}); the two differ, and with both above 0.9 the look keeps a reading ('{ql['reading']}')",
                abs(ql["models"]["15"]["share_of_rollouts_intact_near"] - want_n) < 1e-12 and abs(ql["models"]["15"]["share_of_rollouts_intact_far"] - want_f) < 1e-12 and abs(want_n - want_f) > 1e-3
                and min(want_n, want_f) >= 0.9 and len(only_far) >= 12 and not ql["reading"].startswith("no reading") and ql["models"]["11"]["share_of_rollouts_intact_near"] == 1.0)
    lost2 = {st: v.copy() for st, v in whole11.items()}; lost2[15.0][:, 6:, only_far[:12]] = False
    ql2 = sa.look_in_line(Eh, lost2, T2, "C-H", 11.0, (9.0, 15.0), Dall)
    ok &= check(f"with {ql2['models']['15']['share_of_rollouts_intact_far']:.3f} of the rollouts that hold bonds out of line intact in the 15 fs model (and all of those that hold bonds in line): the look has no reading and names the 15 fs model",
                ql2["models"]["15"]["share_of_rollouts_intact_far"] < 0.9 and ql2["models"]["15"]["share_of_rollouts_intact_near"] == 1.0 and ql2["reading"].startswith("no reading: fewer than 0.9 of the rollouts that hold") and "[15.0]" in ql2["reading"])

    # ---- prediction 4, on arrays made here
    ch = T["kind"] == "C-H"
    e12 = rng.normal(size=(4, 26, 3 * S)) * 0.004; e15 = rng.normal(size=(4, 21, 3 * S)) * 0.004
    e12[:, 5] *= 0.25; e12[:, 15] *= 2.0                      # the 12 fs model: better at 60 fs (its step 5), worse at 180 fs (its step 15)
    full = {12.0: np.ones((4, 26, S), bool), 15.0: np.ones((4, 21, S), bool)}
    p4 = sa.compare_two({12.0: e12, 15.0: e15}, full, 12.0, 15.0, ch, T, Dall)
    ok &= check(f"prediction 4 is read at the last time both models reach within 200 fs ({p4['read_at_fs']:g} fs: 12 fs model {p4['times'][-1]['error_12fs_A']:.4f} A, 15 fs model {p4['times'][-1]['error_15fs_A']:.4f} A): failed, "
                f"although at 60 fs the 12 fs model is the better one ({p4['times'][0]['error_12fs_A']:.4f} against {p4['times'][0]['error_15fs_A']:.4f})",
                [t["time_fs"] for t in p4["times"]] == [60.0, 120.0, 180.0] and p4["read_at_fs"] == 180.0 and p4["reading"] == "failed" and p4["times"][0]["difference_A"] < 0
                and abs(p4["times"][-1]["error_12fs_A"] - rms(e12[:, 15][:, ch])) < 1e-12 and abs(p4["times"][-1]["error_15fs_A"] - rms(e15[:, 12][:, ch])) < 1e-12)
    e12b = e12.copy(); e12b[:, 15] = e12[:, 15] / 2.0
    gone = np.zeros(3 * S, bool); gone[: 3 * 20] = True       # the bonds of the first 20 starts: no longer used in the 12 fs model, with huge errors in the 15 fs model
    e12c = e12b.copy(); e12c[:, 15][:, gone] = np.nan
    e15c = e15.copy(); e15c[:, 12][:, gone] = 0.3
    p4c = sa.compare_two({12.0: e12c, 15.0: e15c}, full, 12.0, 15.0, ch, T, Dall)
    keep = ch & ~gone
    ok &= check(f"prediction 4 uses a bond only where both rollouts are intact: 15 fs model {p4c['times'][-1]['error_15fs_A']:.4f} A over the {p4c['times'][-1]['values']} values both have "
                f"(by hand {rms(e15[:, 12][:, keep]):.4f}; with its huge errors where the 12 fs model has none it would be {rms(e15c[:, 12][:, ch]):.4f})",
                abs(p4c["times"][-1]["error_15fs_A"] - rms(e15[:, 12][:, keep])) < 1e-12 and p4c["times"][-1]["values"] == 4 * keep.sum() and p4c["reading"] == "held")
    part = {12.0: full[12.0].copy(), 15.0: full[15.0]}; part[12.0][:, 6:, : S // 3] = False                 # 48 of the 90 starts that hold C-H bonds
    p4d = sa.compare_two({12.0: e12b, 15.0: e15}, part, 12.0, 15.0, ch, T, Dall)
    ok &= check(f"prediction 4 with 48 of the 90 starts that hold C-H bonds no longer intact at 180 fs in the 12 fs model (share {p4d['times'][-1]['share_of_rollouts_intact_12fs']:.3f}): no verdict, the shares are reported",
                abs(p4d["times"][-1]["share_of_rollouts_intact_12fs"] - 42 / 90) < 1e-9 and p4d["times"][-1]["share_of_rollouts_intact_15fs"] == 1.0 and p4d["reading"].startswith("no reading: fewer than 0.9")
                and "no verdict" in p4d["reading"])
    part15 = {12.0: full[12.0], 15.0: full[15.0].copy()}; part15[15.0][:, 6:, :20] = False
    p4e = sa.compare_two({12.0: e12b, 15.0: e15}, part15, 12.0, 15.0, ch, T, Dall)
    ok &= check(f"the same when it is the 15 fs model that loses rollouts (share {p4e['times'][-1]['share_of_rollouts_intact_15fs']:.3f}): no verdict",
                abs(p4e["times"][-1]["share_of_rollouts_intact_15fs"] - 70 / 90) < 1e-9 and p4e["reading"].startswith("no reading"))
    only_nh = {12.0: full[12.0].copy(), 15.0: full[15.0]}; only_nh[12.0][:, 6:, 90:] = False                # the starts without C-H bonds
    ok &= check("rollouts lost only among starts without C-H bonds do not take the reading away", sa.compare_two({12.0: e12b, 15.0: e15}, only_nh, 12.0, 15.0, ch, T, Dall)["reading"] == "held")
    # a 12 fs model worse by about one and a half times the uncertainty: held (failed needs more than twice)
    u0 = p4c["times"][-1]["difference_uncertainty_A"]; r15 = rms(e15[:, 12][:, ch]); r12 = rms(e12b[:, 15][:, ch])
    e12m = e12b.copy(); e12m[:, 15] *= (r15 + 1.5 * u0) / r12
    p4m = sa.compare_two({12.0: e12m, 15.0: e15}, full, 12.0, 15.0, ch, T, Dall)
    in_units = p4m["times"][-1]["difference_A"] / p4m["times"][-1]["difference_uncertainty_A"]
    ok &= check(f"a 12 fs model worse by {in_units:.2f} times the uncertainty of the difference: held (failed needs more than twice)", 1.05 < in_units < 1.95 and p4m["reading"] == "held")

    # ---- prediction 3 by itself
    steps = np.array([1.0, 4.0, 8.0, 9.0, 11.0, 12.0, 15.0, 16.0, 32.0, 64.0])
    smooth = 1e-4 * steps ** 1.5
    up = smooth.copy(); up[steps == 12.0] *= 1.3
    down = smooth.copy(); down[steps == 12.0] /= 1.3
    a, b, c = sa.smooth_check(steps, smooth), sa.smooth_check(steps, up), sa.smooth_check(steps, down)
    ok &= check(f"prediction 3: a pure power law is on the curve; the 12 fs model 1.3 times above it is off (factor {b['factor_from_the_curve']['12']:.2f}, limit {b['off_the_curve_is_a_factor_beyond']:.2f}); "
                f"1.3 times below it is off too (factor {c['factor_from_the_curve']['12']:.2f})",
                a["reading"] == "held" and a["models_off_the_curve_fs"] == [] and b["reading"] == "failed" and b["models_off_the_curve_fs"] == [12.0] and abs(b["factor_from_the_curve"]["12"] - 1.3) < 1e-9
                and c["reading"] == "failed" and c["models_off_the_curve_fs"] == [12.0] and abs(c["factor_from_the_curve"]["12"] - 1 / 1.3) < 1e-9)
    bend = np.exp(np.log(1e-4) + 1.2 * np.log(steps) + 0.25 * np.log(steps) ** 2)          # the slope changes smoothly from 1.2 to 2.9 between 1 and 32 fs
    d = sa.smooth_check(steps, bend)
    line = np.polyfit(np.log([8.0, 9.0, 15.0, 16.0]), np.log(bend[np.isin(steps, [8.0, 9.0, 15.0, 16.0])]), 1)
    ok &= check(f"a curve whose slope changes smoothly: on the curve (11 and 12 fs at {d['factor_from_the_curve']['11']:.3f} and {d['factor_from_the_curve']['12']:.3f}); "
                f"a straight line through its neighbours would have put 12 fs at {np.exp(np.log(bend[steps == 12.0][0]) - np.polyval(line, np.log(12.0))):.3f}",
                d["reading"] == "held" and all(abs(d["factor_from_the_curve"][k] - 1) < 1e-6 for k in ("11", "12")))
    scatter = smooth * np.where(np.isin(steps, [8.0, 15.0]), 1.12, np.where(np.isin(steps, [9.0, 16.0]), 1 / 1.12, 1.0))     # the six models of the curve scatter by 1.1 themselves
    e = scatter.copy(); e[steps == 12.0] *= 1.25
    f = sa.smooth_check(steps, e)
    ok &= check(f"when the six models of the curve scatter by a factor of {f['largest_factor_of_the_six_from_their_own_curve']:.2f} themselves, a 12 fs model {f['factor_from_the_curve']['12']:.2f} from the curve is not off "
                f"(limit {f['off_the_curve_is_a_factor_beyond']:.2f}, three times that scatter and more than 1.15)",
                f["reading"] == "held" and f["off_the_curve_is_a_factor_beyond"] > 1.2 and abs(np.log(f["factor_from_the_curve"]["12"])) > np.log(1.15))
    g1 = smooth.copy(); g1[steps == 12.0] *= 1.10
    g2 = smooth.copy(); g2[steps == 11.0] *= 1.20
    ok &= check(f"on a clean curve a 12 fs model 1.10 from it is on the curve (the limit is never below 1.15), and an 11 fs model 1.20 from it is off: {sa.smooth_check(steps, g2)['models_off_the_curve_fs']}",
                sa.smooth_check(steps, g1)["reading"] == "held" and sa.smooth_check(steps, g2)["models_off_the_curve_fs"] == [11.0] and sa.smooth_check(steps, g2)["reading"] == "failed")
    own6 = np.log(f["largest_factor_of_the_six_from_their_own_curve"])
    between = scatter.copy(); between[steps == 12.0] *= np.exp(2.5 * own6)                 # between twice and three times the six models' own largest distance
    over = scatter.copy(); over[steps == 12.0] *= np.exp(3.3 * own6)
    fb, fo = sa.smooth_check(steps, between), sa.smooth_check(steps, over)
    ok &= check(f"the limit is THREE times the largest distance of the six: a 12 fs model at 2.5 times that distance ({fb['factor_from_the_curve']['12']:.2f}) is on the curve, at 3.3 times ({fo['factor_from_the_curve']['12']:.2f}) it is off",
                2.5 * own6 > np.log(1.15) and fb["reading"] == "held" and fo["reading"] == "failed" and abs(np.log(fb["off_the_curve_is_a_factor_beyond"]) / own6 - 3) < 1e-6)
    ok &= check("prediction 3 without one of the six models of the curve: no reading", "no reading" in sa.smooth_check(steps[steps != 32.0], smooth[steps != 32.0])["reading"])

    # ---- the change model stays out of the predictions; refusals
    with_change = law_runs + [fake_run(z, cyc, ph, 12, "noise", 0.05, rng, change=True)]
    out_c = sa.analyse(z, with_change, workers=1, n_draws=300, log=quiet)
    rc = out_c["by_molecules"][ALL]
    ok &= check("a model that predicts the change of momentum, with large errors, at the same step as a momentum model: predictions 1, 3 and 4 are unchanged; it has its own curves and its own one-step line",
                rc["prediction_1"] == res["prediction_1"] and rc["prediction_3"] == res["prediction_3"] and rc["prediction_4"] == res["prediction_4"] and rc["look_fast_c_h"] == res["look_fast_c_h"]
                and "12 fs, predicts the change of momentum" in rc["models"] and "12" in rc["one_step_of_the_models_that_predict_the_change"]
                and out_c["models_that_predict_the_change_of_momentum_fs"] == [12.0])
    try:
        sa.analyse(z, law_runs + [fake_run(z, cyc, ph, 12, "exact", 0.0, rng)], workers=1, n_draws=50, log=quiet); refused = False
    except AssertionError:
        refused = True
    ok &= check("refused: two runs of the same kind with the same step", refused)
    other = fake_run(z, cyc, ph, 15, "exact", 0.0, rng); other["start_times_fs"] = np.array([0.0, 3.0, 6.0, 10.0])
    try:
        sa.analyse(z, [law_runs[0], other], workers=1, n_draws=50, log=quiet); refused = False
    except AssertionError:
        refused = True
    ok &= check("refused: runs made with different start times", refused)
    only_out = sa.analyse(z, [r for r in law_runs if r["step_fs"] in (11.0, 12.0)], workers=1, n_draws=50, log=quiet)
    only = only_out["by_molecules"][ALL]
    ok &= check("with the comparison models missing, predictions 1, 3 and 4 say so and give no reading, and the summary is still made",
                "missing" in only["prediction_1"]["reading"] and "missing" in only["prediction_3"]["C-H"]["reading"] and "missing" in only["prediction_4"]["reading"] and len(sa.summary(only_out)) > 6
                and "missing" in only["look_fast_c_h"]["reading_after_10_steps"]["reading"] and "missing" in only["look_fast_c_h"]["description_after_other_steps"]["20"]["verdict"]
                and "reading" not in only["look_fast_c_h"]["description_after_other_steps"]["20"])
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
