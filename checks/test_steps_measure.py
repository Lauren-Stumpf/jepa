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
            every bond alike.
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
CH_NEAR, CH_FAR = (11.9, 12.0, 12.1), (10.9, 13.2, 13.3)
NH_NEAR, NH_FAR = (10.9, 11.0, 11.1), (10.3, 11.7, 11.8)


def check(text, cond):
    print(("PASS  " if cond else "FAIL  ") + text)
    return bool(cond)


def world(rng, n_ch=30, n_nh=18):
    """The true paths. Molecules alternate: three near bonds, three far bonds, or a mix. Three states per molecule."""
    specs = []
    for i in range(n_ch):
        specs.append((6, [CH_NEAR, CH_FAR, (CH_NEAR[0], CH_FAR[0], CH_NEAR[2])][i % 3]))
    for i in range(n_nh):
        specs.append((7, [NH_NEAR, NH_FAR, (NH_NEAR[1], NH_FAR[1], NH_FAR[2])][i % 3]))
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


def fake_run(z, cyc, ph, step, law, eps, rng, rollout_fs=300.0, change=False, one_eps=None):
    """A made-up model's file in the layout of eval/steps_run_organic.py."""
    S = z["numbers"].shape[0]
    i0 = int(np.argmin(np.abs(TIMES))); per = int(step); K = int(rollout_fs // step)
    A = len(START_TIMES)
    RQ = np.zeros((A, K + 1, S, 4, 3)); RP = np.zeros_like(RQ)
    for a, ts in enumerate(START_TIMES):
        e = np.zeros((S, 3))
        for k in range(K + 1):
            t = ts + k * step
            RQ[a, k] = z["q"][i0 + int(t)]; RP[a, k] = z["p"][i0 + int(t)]
            for b in range(3):
                RQ[a, k, :, 1 + b, b] += e[:, b]
            e = e + (eps * np.cos(vb.TWO_PI * place(cyc, ph, t)) if law == "adds" else eps * rng.normal(size=(S, 3)) if law == "noise" else 0.0)
    one_eps = eps if one_eps is None else one_eps
    one_q = np.zeros((len(ONE_TIMES), S, 4, 3)); one_p = np.zeros_like(one_q)
    for i, t in enumerate(ONE_TIMES):
        one_q[i] = z["q"][i0 + int(t) + per]; one_p[i] = z["p"][i0 + int(t) + per]
        e = one_eps * np.cos(vb.TWO_PI * place(cyc, ph, t)) if law == "adds" else one_eps * rng.normal(size=(S, 3)) if law == "noise" else np.zeros((S, 3))
        for b in range(3):
            one_q[i, :, 1 + b, b] += e[:, b]
    q0 = RQ[:, 0].copy()
    return {"step_fs": float(step), "starts": S, "one_times_fs": ONE_TIMES, "one_q": one_q, "one_p": one_p, "start_times_fs": np.array(START_TIMES), "roll_steps": K,
            "roll_dq": (RQ - q0[:, None]).astype(np.float32), "roll_p": RP.astype(np.float32), "roll_q0": q0,
            "checks": {"passed": True}, "model": {"predicts_the_change_of_momentum": change}, "path": f"made-up {step:g} fs {law}{' change' if change else ''}"}


def main():
    ok = True
    rng = np.random.default_rng(1)
    quiet = lambda *a, **k: None      # noqa: E731
    z, cyc, ph = world(rng)
    S = z["numbers"].shape[0]

    # ---- names and JSON
    ok &= check("kinds: C4-H1 and C3-H1 are C-H, N3-H1 is N-H, O2-H1 is O-H, O1-C3 and C4-C4 are bonds between heavier atoms",
                [sa.kind_of(n) for n in ("C4-H1", "C3-H1", "N3-H1", "O2-H1", "O1-C3", "C4-C4")] == ["C-H", "C-H", "N-H", "O-H", sa.HEAVY, sa.HEAVY])
    ok &= check("values that are not numbers become null in the output", sa.clean({"a": np.array([1.0, np.nan]), 2: np.float64("inf"), "c": np.bool_(True), "d": np.int64(3)}) == {"a": [1.0, None], "2": None, "c": True, "d": 3})

    # ---- the bonds from the true paths
    T = sa.prepare_truth(z, [8.0, 9.0, 11.0, 12.0, 15.0, 16.0], START_TIMES, workers=1, log=quiet)
    flat_cyc = cyc.reshape(-1); heavy = np.repeat(z["numbers"][:, 0], 3)
    ok &= check(f"{len(T['kind'])} bonds found ({S} starts x 3), kinds by the heavy atom, three bonds per start in the order of the hydrogens",
                len(T["kind"]) == 3 * S and all(T["rows"][s] == slice(3 * s, 3 * s + 3) for s in range(S))
                and np.array_equal(T["kind"], np.where(heavy == 6, "C-H", "N-H")) and np.array_equal(T["start"], np.repeat(np.arange(S), 3)))
    ok &= check(f"cycle times recovered (largest difference {np.abs(T['cycle'] - flat_cyc).max():.3f} fs), every bond usable", np.abs(T["cycle"] - flat_cyc).max() < 0.05 and T["usable"].all())
    want = np.stack([place(cyc, ph, t).reshape(-1) for t in START_TIMES])
    diff = np.abs((T["place_at_start"] - want + 0.5) % 1.0 - 0.5)
    ok &= check(f"the place of the swing at each of the four start times is the made-up one (largest difference {diff.max():.3f} of a cycle)", T["place_at_start"].shape == (4, 3 * S) and diff.max() < 0.02)
    i12 = T["steps_fs"].index(12.0)
    exact12 = np.abs(flat_cyc - 12.0) < 0.04
    ok &= check(f"steps in line with a 12 fs step: bonds with a cycle of 12.0 fs at least 15, bonds of 10.9 fs at most 2 "
                f"({np.nanmin(T['steps_in_line'][exact12, i12]):.0f}; {np.nanmax(T['steps_in_line'][np.abs(flat_cyc - 10.9) < 0.04, i12]):.0f})",
                np.nanmin(T["steps_in_line"][exact12, i12]) >= 15 and np.nanmax(T["steps_in_line"][np.abs(flat_cyc - 10.9) < 0.04, i12]) <= 2)
    ok &= check(f"molecules: {len(T['molecules'])}, of which {int(T['molecule_never_seen'].sum())} never seen (those whose states are all in the test split)",
                len(T["molecules"]) == 48 and T["molecule_never_seen"].sum() == 24)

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
    law_runs = [fake_run(z, cyc, ph, s, "adds", eps, rng, one_eps=1e-4 * s ** 1.5) for s in (8, 9, 11, 12, 15, 16)]
    out = sa.analyse(z, law_runs, workers=1, n_draws=300, log=quiet)
    res = out["by_molecules"]["all molecules"]
    p1, p2 = res["prediction_1"], res["prediction_2"]
    m12 = p1["models"]["12"]
    # after 10 steps a bond exactly in line has 10 x eps x cos(place): over all places, 10 x eps / sqrt(2)
    ok &= check(f"errors that add up in line: C-H bonds near 12 fs have {m12['near_A']:.4f} A after 10 steps of the 12 fs model (10 x eps / sqrt 2 = {10 * eps / np.sqrt(2):.4f}), far ones {m12['far_A']:.4f}; "
                f"in the 9 fs model {p1['models']['9']['near_A']:.4f} and {p1['models']['9']['far_A']:.4f}",
                abs(m12["near_A"] / (10 * eps / np.sqrt(2)) - 1) < 0.12 and m12["far_A"] < 0.3 * m12["near_A"] and p1["models"]["9"]["near_A"] < 0.3 * m12["near_A"])
    ok &= check(f"prediction 1 reads 'held' (statistic {p1['statistic_A']:+.4f} +- {p1['statistic_uncertainty_A']:.4f} A; {p1['near_bonds']} near and {p1['far_bonds']} far bonds; ratio {m12['ratio']:.2f} against {p1['models']['15']['ratio']:.2f} at 15 fs)",
                p1["reading"] == "held" and p1["near_bonds"] == 150 and p1["far_bonds"] == 120 and m12["ratio"] > 3 and p1["models"]["15"]["ratio"] < 0.5 * m12["ratio"])
    ok &= check(f"prediction 2 (N-H, 11 fs) reads 'held' ({p2['statistic_A']:+.4f} +- {p2['statistic_uncertainty_A']:.4f} A; {p2['near_bonds']} near, {p2['far_bonds']} far)",
                p2["reading"] == "held" and p2["near_bonds"] == 72 and p2["far_bonds"] == 90 and p2["models"]["11"]["near_A"] > 1.5 * p2["models"]["11"]["far_A"])
    look = res["models"]["12 fs"]["direct_look"]
    inl = look[f"C-H, in line with this step for {sa.IN_LINE} steps or more"]["by_steps"]; outl = look[f"C-H, in line for {sa.OUT_OF_LINE} steps or fewer"]["by_steps"]
    ok &= check(f"the direct look, 12 fs model: for C-H bonds in line the part of the error that follows the starting place grows with the steps "
                f"({inl[0]['once_A']:.4f}, {inl[4]['once_A']:.4f}, {inl[9]['once_A']:.4f} A after 1, 5, 10 steps; eps = {eps}); for bonds out of line it stays below 4 x eps ({max(r['once_A'] for r in outl):.4f})",
                abs(inl[0]["once_A"] / eps - 1) < 0.1 and abs(inl[4]["once_A"] / (5 * eps) - 1) < 0.15 and inl[9]["once_A"] > 7 * eps and max(r["once_A"] for r in outl) < 4 * eps
                and inl[9]["once_A"] > 5 * inl[9]["once_uncertainty_A"])
    look9 = res["models"]["9 fs"]["direct_look"]["C-H, all"]["by_steps"]
    ok &= check(f"the direct look, 9 fs model, all C-H bonds: no growth (largest {max(r['once_A'] for r in look9):.4f} A)", max(r["once_A"] for r in look9) < 2.5 * eps)
    p3 = res["prediction_3"]["C-H"]
    ok &= check(f"prediction 3 on one-step errors made as 1e-4 x step^1.5: held, power {p3['power_of_the_step']:.2f}, the 11 and 12 fs models within {max(abs(p3['factor_from_the_line'][k] - 1) for k in ('11', '12')):.2f} of the line",
                p3["reading"] == "held" and abs(p3["power_of_the_step"] - 1.5) < 0.1 and all(abs(p3["factor_from_the_line"][k] - 1) < 0.1 for k in ("11", "12")))
    one12 = res["one_step"]["12"]["C-H"]
    ok &= check(f"one-step error of the 12 fs model, C-H: {one12['error_A']:.5f} A (made as 1e-4 x 12^1.5 x cos(place): {1e-4 * 12 ** 1.5 / np.sqrt(2):.5f}); {one12['values']} values",
                abs(one12["error_A"] / (1e-4 * 12 ** 1.5 / np.sqrt(2)) - 1) < 0.1 and one12["values"] == len(ONE_TIMES) * 270)
    hpos = res["one_step"]["12"]["position of hydrogens"]
    ok &= check(f"one-step position error of the hydrogens: {hpos['error_A']:.5f} A (the bond errors are along the bonds, so the same size over C-H and N-H together)",
                abs(hpos["error_A"] / (1e-4 * 12 ** 1.5 / np.sqrt(2)) - 1) < 0.1 and res["one_step"]["12"]["position of heavier atoms"]["error_A"] == 0.0)
    unseen = out["by_molecules"]["molecules never seen in training"]
    ok &= check(f"the same for the 24 molecules never seen: prediction 1 {unseen['prediction_1']['reading']}, with about half the values ({unseen['prediction_1']['models']['12']['near_values']} of {m12['near_values']})",
                unseen["molecules"] == 24 and unseen["prediction_1"]["reading"] == "held" and 0.35 < unseen["prediction_1"]["models"]["12"]["near_values"] / m12["near_values"] < 0.65
                and unseen["prediction_1"]["near_bonds"] == 75 and unseen["prediction_1"]["far_bonds"] == 60)
    cur = res["models"]["12 fs"]["curves"]
    g_in = cur["groups"][f"C-H, in line with this step for {sa.IN_LINE} steps or more"]
    ok &= check(f"curves, 12 fs model: {cur['rollouts_intact'][0]} of {cur['rollouts']} rollouts intact at the start and {cur['rollouts_intact'][-1]} at the end; the in-line C-H curve rises from 0 to {g_in['error_A'][20]:.4f} A at step 20",
                cur["rollouts"] == 4 * S and cur["rollouts_intact"][0] == 4 * S and g_in["error_A"][0] == 0.0 and g_in["error_A"][20] > 10 * eps and len(g_in["error_A"]) == 26 and g_in["uncertainty_A"][20] > 0)

    # ---- the same with errors that do not depend on the place: nothing may read as "held"
    noise_runs = [fake_run(z, cyc, ph, s, "noise", eps, rng) for s in (8, 9, 11, 12, 15, 16)]
    out_n = sa.analyse(z, noise_runs, workers=1, n_draws=300, log=quiet)
    rn = out_n["by_molecules"]["all molecules"]
    n12 = rn["prediction_1"]["models"]["12"]
    ok &= check(f"errors that do not depend on the place: near and far alike ({n12['near_A']:.4f} and {n12['far_A']:.4f} A after 10 steps; eps x sqrt 10 = {eps * np.sqrt(10):.4f}); "
                f"predictions 1 and 2 do not read 'held' ({rn['prediction_1']['reading']}, {rn['prediction_2']['reading']})",
                abs(n12["near_A"] / (eps * np.sqrt(10)) - 1) < 0.1 and abs(n12["ratio"] - 1) < 0.1 and rn["prediction_1"]["reading"] != "held" and rn["prediction_2"]["reading"] != "held")
    lk = rn["models"]["12 fs"]["direct_look"][f"C-H, in line with this step for {sa.IN_LINE} steps or more"]["by_steps"]
    ok &= check(f"and the direct look shows no pattern beyond its uncertainty at 10 steps ({lk[9]['once_A']:.4f} +- {lk[9]['once_uncertainty_A']:.4f} A)", lk[9]["once_A"] < 3 * lk[9]["once_uncertainty_A"])
    cn = rn["models"]["12 fs"]["curves"]["groups"]["C-H, all"]
    ok &= check(f"curves: the error grows as the square root of the steps ({cn['error_A'][4]:.4f}, {cn['error_A'][16]:.4f} A after 4 and 16 steps; made as {eps * 2:.4f} and {eps * 4:.4f})",
                abs(cn["error_A"][4] / (2 * eps) - 1) < 0.08 and abs(cn["error_A"][16] / (4 * eps) - 1) < 0.08)
    # prediction 4: equal noise per step gives the 12 fs model 15 steps and the 15 fs model 12 steps in 180 fs: sqrt(15/12) = 1.118 times the error
    p4 = rn["prediction_4"]
    ok &= check(f"prediction 4 at the times both models reach {[t['time_fs'] for t in p4['times']]}: 12 fs model {p4['times'][-1]['error_12fs_A']:.4f} A, 15 fs model {p4['times'][-1]['error_15fs_A']:.4f} A "
                f"(made as {eps * np.sqrt(15):.4f} and {eps * np.sqrt(12):.4f}); the 12 fs model is worse by more than twice the uncertainty: failed",
                [t["time_fs"] for t in p4["times"]] == [60.0, 120.0, 180.0] and abs(p4["times"][-1]["error_12fs_A"] / (eps * np.sqrt(15)) - 1) < 0.08
                and abs(p4["times"][-1]["error_15fs_A"] / (eps * np.sqrt(12)) - 1) < 0.08 and p4["reading"] == "failed")
    quiet12 = [r if r["step_fs"] != 12 else fake_run(z, cyc, ph, 12, "noise", eps * np.sqrt(12 / 15), rng) for r in noise_runs]
    p4b = sa.analyse(z, quiet12, workers=1, n_draws=300, log=quiet)["by_molecules"]["all molecules"]["prediction_4"]
    ok &= check(f"prediction 4 with the two models made equally good at 180 fs ({p4b['times'][-1]['difference_A']:+.5f} +- {p4b['times'][-1]['difference_uncertainty_A']:.5f} A): held", p4b["reading"] == "held")

    # ---- prediction 3 with a jump at 12 fs, and with a gentle curve and no jump
    steps = np.array([1.0, 4.0, 8.0, 9.0, 11.0, 12.0, 15.0, 16.0, 32.0, 64.0])
    smooth = 1e-4 * steps ** 1.5
    j = smooth.copy(); j[steps == 12.0] *= 1.3
    a, b = sa.smooth_check(steps, smooth), sa.smooth_check(steps, j)
    ok &= check(f"prediction 3 by itself: a pure power law has no jump; the 12 fs model 1.3 times above it is a jump (factor {b['factor_from_the_line']['12']:.2f}, limit {b['a_jump_is_a_factor_above']:.2f})",
                a["reading"] == "held" and a["models_with_a_jump_fs"] == [] and b["reading"] == "failed" and b["models_with_a_jump_fs"] == [12.0] and abs(b["factor_from_the_line"]["12"] - 1.3) < 1e-9)
    bent = 1e-4 * steps ** 1.5 * np.exp(-0.15 * np.log(steps / 11.5) ** 2 * 4)           # a smooth curve that bends: the middle lies above the line through its ends
    c = sa.smooth_check(steps, bent)
    ok &= check(f"a smooth curve that bends (11 and 12 fs lie {c['factor_from_the_line']['11']:.2f} and {c['factor_from_the_line']['12']:.2f} times the line, limit {c['a_jump_is_a_factor_above']:.2f}): no jump",
                c["reading"] == "held" and c["factor_from_the_line"]["12"] > 1.02)
    ok &= check("prediction 3 without one of the four models of the line: no reading", "no reading" in sa.smooth_check(steps[steps != 16.0], smooth[steps != 16.0])["reading"])

    # ---- the change model stays out of the predictions; refusals
    with_change = law_runs + [fake_run(z, cyc, ph, 12, "noise", 0.05, rng, change=True)]
    out_c = sa.analyse(z, with_change, workers=1, n_draws=300, log=quiet)
    rc = out_c["by_molecules"]["all molecules"]
    ok &= check("a model that predicts the change of momentum, with large errors, at the same step as a momentum model: predictions 1, 3 and 4 are unchanged; it has its own curves and its own one-step line",
                rc["prediction_1"]["models"] == res["prediction_1"]["models"] and rc["prediction_3"] == res["prediction_3"] and rc["prediction_4"] == res["prediction_4"]
                and "12 fs, predicts the change of momentum" in rc["models"] and "12" in rc["one_step_of_the_models_that_predict_the_change"]
                and out_c["models_that_predict_the_change_of_momentum_fs"] == [12.0])
    for text, runs in (("two runs of the same kind with the same step", law_runs + [fake_run(z, cyc, ph, 12, "exact", 0.0, rng)]),):
        try:
            sa.analyse(z, runs, workers=1, n_draws=50, log=quiet); refused = False
        except AssertionError:
            refused = True
        ok &= check(f"refused: {text}", refused)
    other = fake_run(z, cyc, ph, 15, "exact", 0.0, rng); other["start_times_fs"] = np.array([0.0, 3.0, 6.0, 10.0])
    try:
        sa.analyse(z, [law_runs[0], other], workers=1, n_draws=50, log=quiet); refused = False
    except AssertionError:
        refused = True
    ok &= check("refused: runs made with different start times", refused)
    only = sa.analyse(z, [r for r in law_runs if r["step_fs"] in (11.0, 12.0)], workers=1, n_draws=50, log=quiet)["by_molecules"]["all molecules"]
    ok &= check("with the comparison models missing, predictions 1, 3 and 4 say so and give no reading",
                "missing" in only["prediction_1"]["reading"] and "missing" in only["prediction_3"]["C-H"]["reading"] and "missing" in only["prediction_4"]["reading"])
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
