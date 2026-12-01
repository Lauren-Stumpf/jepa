"""
R10: the published FlashMD model, rolled out on our organic test with no corrections.
See experiments/R10/card.md.

Question: do the ways our own model deteriorates (R04, R08, R09) belong to FlashMD in general, or to
the way we trained ours? The published "universal" FlashMD model for 8 fs steps was trained by its
authors on dynamics made with the same force field as our organic data (PET-MAD 1.0), so it can be
put through exactly the same test.

What this script does. It reads the file saved by R04 (results/eval/r04/trajectories.npz): 126
starts, one molecule each, with the exact trajectory ("truth") at 25 times 8 fs apart. From every
start it rolls the published model out for 24 steps, feeding it its own output. The step is taken by
the authors' own integrator class (flashmd.ase.velocity_verlet.VelocityVerlet) with its energy
rescaling switched off. Nothing else corrects the rollout: no momentum fix, no thermostat, no random
rotation. The molecule is given to the model as it was given to ours: in the box of the data file,
periodic, with ASE's standard masses.

It writes a new file in the same layout as R04's, holding the truth, the chains of R04 that the
graphs use (our model and the controls), and the new chain "published" as differences from the
truth. eval/breakdown_organic.py and eval/energy_saved_organic.py then read that file unchanged.

It runs in the FlashMD environment (env.sh: flashmd 0.1.2, metatomic), where the published model
loads. Our own model does not load there, which is why its rollout is copied from R04's file.

Checks (printed, and saved in summary.json):
  1. wiring: after one step from a true state, the published model is much closer to the true next
     state than the molecule moved during that step (typical mistake below 0.3 x typical movement).
     A wrong unit or a wrong mass would make the two about equal.
  2. the same state stepped twice gives the same answer.
  3. the masses ASE gives the atoms are the masses the analysis scripts use.
  4. the chains copied from R04's file are unchanged.
A start whose rollout returns a value that is not a number is not followed further; its later entries
are NaN, it is named in summary.json, and the exit code is 2 (the analysis scripts need finite values).

  python eval/published_rollout_organic.py --selftest
  python eval/published_rollout_organic.py --traj results/eval/r04/trajectories.npz --model <flashmd_8fs.pt> --out_dir results/eval/r10
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_organic import GROUPS, MASS  # noqa: E402
from breakdown_water import FS  # noqa: E402

STRIDE_FS = 8.0
COPIED = ("model", "flip", "random", "one")       # chains of R04 kept in the new file
ELEMENT_CLASSES = {"hydrogens": lambda z: z == 1, "carbons": lambda z: z == 6, "heavier atoms": lambda z: z > 1}


def published_roller(model_path, device):
    """Returns (roll, info). roll(numbers, q0, p0, cell, n_steps) -> lists of positions and momenta, the start first.
    One step = one call of the authors' integrator with rescale_energy=False."""
    import ase
    import ase.units
    from flashmd.ase.velocity_verlet import VelocityVerlet
    from metatomic.torch import load_atomistic_model
    assert abs(ase.units.fs - FS) < 1e-12
    model = load_atomistic_model(model_path)
    names = [k for k in model.capabilities().outputs.keys() if "mtt::delta_" in k]
    assert len(names) == 1, f"expected one position output, found {names}"
    n_base = int(names[0].split("_")[1])
    base_fs = float(model.module.base_time_step)
    assert abs(n_base * base_fs - STRIDE_FS) < 1e-9, f"this model steps {n_base} x {base_fs} fs, not {STRIDE_FS} fs"
    info = {"model_file": os.path.abspath(model_path), "base_time_step_fs": base_fs, "base_steps_per_model_step": n_base,
            "dtype": str(model.capabilities().dtype), "device": str(device)}

    def roll(numbers, q0, p0, cell, n_steps):
        atoms = ase.Atoms(numbers=numbers, positions=q0, cell=cell, pbc=True)
        atoms.set_momenta(p0, apply_constraint=False)
        dyn = VelocityVerlet(atoms, timestep=STRIDE_FS * ase.units.fs, model=model, device=device, rescale_energy=False)
        Q, P = [np.array(q0, float)], [np.array(p0, float)]
        for _ in range(n_steps):
            dyn.step()
            Q.append(atoms.get_positions().copy())
            P.append(atoms.get_momenta().copy())
            if not (np.isfinite(Q[-1]).all() and np.isfinite(P[-1]).all()):
                break
        return Q, P
    return roll, info


def stub_roller(numbers, q0, p0, cell, n_steps):
    """Tests only: atoms fly in straight lines and every momentum shrinks by one part in a thousand per step."""
    m = np.array([MASS[int(z)] for z in numbers])[:, None]
    Q, P = [np.array(q0, float)], [np.array(p0, float)]
    for _ in range(n_steps):
        Q.append(Q[-1] + STRIDE_FS * FS * P[-1] / m)
        P.append(0.999 * P[-1])
    return Q, P


def run(z, cells, roll, log=print):
    """z: the arrays of R04's file. cells: the box of every start. Returns (arrays for the new file, summary)."""
    numbers = z["numbers"]
    S, nmax = numbers.shape
    present = numbers > 0
    n_atoms = present.sum(1)
    assert all(present[s, :n_atoms[s]].all() for s in range(S)), "a molecule's atoms are not the first entries of its row"
    xq, xp = z["truth_q"], z["truth_p"]
    T = xq.shape[0]
    K = T - 1
    assert abs(float(z["stride_fs"]) - STRIDE_FS) < 1e-12, "the saved trajectories are not 8 fs apart"
    assert np.isfinite(xq[:, present]).all() and np.isfinite(xp[:, present]).all(), "non-finite true values"

    dq = np.full((T, S, nmax, 3), np.nan, np.float32)
    dp = np.full((T, S, nmax, 3), np.nan, np.float32)
    stopped = {}
    t0 = time.time()
    for s in range(S):
        n = n_atoms[s]
        Q, P = roll(numbers[s, :n], xq[0, s, :n], xp[0, s, :n], np.asarray(cells[s], float), K)
        assert np.array_equal(Q[0], xq[0, s, :n]) and np.array_equal(P[0], xp[0, s, :n]), "the rollout does not start on the truth"
        good = len(Q) if np.isfinite(Q[-1]).all() and np.isfinite(P[-1]).all() else len(Q) - 1
        for k in range(good):
            dq[k, s, :n] = Q[k] - xq[k, s, :n]
            dp[k, s, :n] = P[k] - xp[k, s, :n]
        if good < T:
            stopped[int(s)] = int(good)                 # the first step that is not a number
            log(f"start {s}: the model returned a value that is not a number at step {good}; not followed further")
        if (s + 1) % 20 == 0 or s + 1 == S:
            log(f"{s + 1} of {S} starts rolled out, {time.time() - t0:.0f} s", flush=True)

    # what the saved file holds, and the copies from R04
    out = {k: z[k] for k in ("numbers", "split", "molecule", "frame", "stride_fs", "truth_q", "truth_p") if k in z}
    for c in COPIED:
        if f"{c}_dq" in z:
            out[f"{c}_dq"], out[f"{c}_dp"] = z[f"{c}_dq"], z[f"{c}_dp"]
    out["published_dq"], out["published_dp"] = dq, dp

    # distance from the true position, per group and class of atom, at every step: pooled root mean square (A)
    def distance_table(d):
        dist2 = (d.astype(float) ** 2).sum(-1)                                   # [T, S, nmax]
        tab = {}
        for gname, gsplit in GROUPS.items():
            g = np.flatnonzero(z["split"] == gsplit)
            g = np.array([s for s in g if s not in stopped], int)
            tab[gname] = {"starts": int(len(g))}
            for cname, pick in ELEMENT_CLASSES.items():
                sel = pick(numbers[g]) & present[g]
                tab[gname][cname] = np.sqrt(dist2[:, g][:, sel].mean(-1)).tolist() if sel.any() else None
        return tab

    summary = {"starts": int(S), "steps": int(K), "time_fs": (np.arange(T) * STRIDE_FS).tolist(),
               "stopped_at_step": stopped,
               "distance_from_true_position_A": {"published": distance_table(dq)}}
    if "model_dq" in z:
        summary["distance_from_true_position_A"]["model"] = distance_table(z["model_dq"][:, :S])

    # check 1: one step from a true state against how far the molecule moved in that step
    mistake = np.array([np.sqrt((dq[1, s, :n_atoms[s]].astype(float) ** 2).sum(-1).mean()) for s in range(S) if s not in stopped])
    moved = np.array([np.sqrt(((xq[1, s, :n_atoms[s]] - xq[0, s, :n_atoms[s]]) ** 2).sum(-1).mean()) for s in range(S) if s not in stopped])
    ok1 = bool(len(mistake) > 0 and np.median(mistake) < 0.3 * np.median(moved))
    log(f"check 1, wiring: typical one-step mistake {np.median(mistake):.4f} A, typical movement in one step {np.median(moved):.4f} A "
        f"(limit: mistake below 0.3 x movement): {'PASS' if ok1 else 'FAIL'}")
    summary["checks"] = {"one_step_mistake_typical_A": float(np.median(mistake)) if len(mistake) else None,
                         "one_step_movement_typical_A": float(np.median(moved)) if len(moved) else None,
                         "one_step_mistake_is_small": ok1}
    # check 2: the same state twice
    n = n_atoms[0]
    Qa, Pa = roll(numbers[0, :n], xq[0, 0, :n], xp[0, 0, :n], np.asarray(cells[0], float), 1)
    again = float(np.abs(Qa[1] - (xq[1, 0, :n] + dq[1, 0, :n])).max()) if 0 not in stopped else float("nan")
    ok2 = bool(again < 1e-4)
    log(f"check 2, the same state stepped twice: largest difference {again:.1e} A (limit 1e-4): {'PASS' if ok2 else 'FAIL'}")
    summary["checks"].update({"same_state_twice_largest_difference_A": again, "same_state_twice_agrees": ok2})
    return out, summary


def masses_agree():
    """ASE's standard masses (which the integrator gives the model, and with which the data were made) against the
    table the analysis scripts use."""
    import ase.data
    worst = max(abs(float(ase.data.atomic_masses[zn]) - mm) for zn, mm in MASS.items())
    return worst, bool(worst < 1e-3)


def selftest():
    """The bookkeeping, on made-up molecules with a made-up stepper (no model, no ASE needed)."""
    from breakdown_organic import analyse
    rng = np.random.default_rng(1)
    ok = True

    def report(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {name}: {'PASS' if cond else 'FAIL'}")

    t = 1.09 / np.sqrt(3)
    methane = np.array([[0, 0, 0], [t, t, t], [t, -t, -t], [-t, t, -t], [-t, -t, t]], float)
    coh = np.array([[0, 0, 0], [1.43, 0, 0], [1.75, 0.9, 0]], float)
    mols = [(np.array([6, 1, 1, 1, 1]), methane), (np.array([6, 8, 1]), coh)]
    T, nmax, order = 5, 5, [0, 0, 1, 1]
    S = len(order)
    numbers = np.zeros((S, nmax), np.int32)
    xq, xp = np.full((T, S, nmax, 3), np.nan), np.full((T, S, nmax, 3), np.nan)
    for s, mi in enumerate(order):
        zn, x = mols[mi]
        n = len(zn)
        numbers[s, :n] = zn
        m = np.array([MASS[int(v)] for v in zn])[:, None]
        p0 = rng.normal(size=(n, 3)) * np.sqrt(m * 8.617333262e-5 * 600.0)
        for k in range(T):                               # the made-up truth: straight flight with constant momenta
            xq[k, s, :n] = x + rng.normal(size=3) * (k == 0) + (xq[0, s, :n] - x if k else 0) + k * STRIDE_FS * FS * p0 / m
            xp[k, s, :n] = p0
    z = {"numbers": numbers, "truth_q": xq, "truth_p": xp, "split": np.array(["train", "train", "test", "test"]),
         "molecule": np.array(["m1", "m1", "m2", "m2"]), "frame": np.arange(S), "stride_fs": np.array(8.0)}
    model_d = np.where((numbers > 0)[None, :, :, None], 0.0, np.nan).astype(np.float32) * np.ones((T, 1, 1, 1), np.float32)
    z["model_dq"], z["model_dp"] = model_d.copy(), model_d.copy()
    cells = [np.eye(3) * 20.0] * S
    quiet = lambda *a, **k: None                                                 # noqa: E731

    out, summ = run(z, cells, stub_roller, log=quiet)
    present = numbers > 0
    d, dpm = out["published_dq"], out["published_dp"]
    report("the new chain starts on the truth and is NaN only where a molecule has no atom",
           (d[0][present] == 0).all() and (dpm[0][present] == 0).all() and np.isnan(d[:, ~present]).all()
           and np.isfinite(d[:, present]).all())
    # stub: positions follow the truth except for the shrinking momenta; momenta are 0.999^k of the truth
    k = 3
    expect_p = (0.999 ** k - 1.0) * xp[k]
    m_all = np.where(present, np.vectorize(lambda v: MASS.get(int(v), 1.0))(numbers), 1.0)[:, :, None]
    expect_q = (sum(0.999 ** j for j in range(k)) - k) * STRIDE_FS * FS * xp[0] / m_all
    report("the made-up stepper's positions and momenta are stored as differences from the truth at the right step",
           np.allclose(dpm[k][present], expect_p[present], rtol=1e-4, atol=1e-7)
           and np.allclose(d[k][present], expect_q[present], rtol=1e-3, atol=1e-7))
    report("the chains of R04 are copied unchanged and the truth is kept",
           np.array_equal(out["model_dq"], z["model_dq"], equal_nan=True) and out["truth_q"] is z["truth_q"])
    tab = summ["distance_from_true_position_A"]["published"]
    # the made-up stepper's first step equals the made-up truth (same momenta), so its distance starts to grow at step 2
    report("the distance table has both groups, is zero at the start and after the first step, and grows from step 2",
           set(tab) == set(GROUPS) and tab["unseen molecules"]["hydrogens"][0] == 0.0
           and tab["unseen molecules"]["hydrogens"][1] < 1e-6
           and tab["unseen molecules"]["hydrogens"][-1] > tab["unseen molecules"]["hydrogens"][2] > 0.0
           and tab["seen molecules (new states)"]["starts"] == 2 and summ["stopped_at_step"] == {})
    report("check 2 passes for a stepper that always gives the same answer", summ["checks"]["same_state_twice_agrees"])
    res = analyse(out, ["published", "model"], 20, 0, log=quiet)
    cool = res["groups"]["unseen molecules"]["chains"]["published"]["temperature_minus_truth_K"]["value"]
    true_t = res["groups"]["unseen molecules"]["true_temperature_K"]["value"]
    report("the new file is read by eval/breakdown_organic.py: momenta times 0.999 per step lower the temperature by the right amount",
           cool[0] == 0.0 and cool[-1] < cool[1] < 0.0
           and abs(cool[-1] - true_t[-1] * (0.999 ** (2 * (T - 1)) - 1.0)) < 1e-3 * true_t[-1])
    json.dumps(summ, allow_nan=True)

    # a stepper that breaks at step 2 for the second start only
    def breaking(numbers_, q0, p0, cell, n_steps):
        Q, P = stub_roller(numbers_, q0, p0, cell, n_steps)
        if np.allclose(q0, xq[0, 1, :len(numbers_)]):
            Q, P = Q[:3], P[:3]
            Q[2] = Q[2] * np.nan
        return Q, P
    out2, summ2 = run(z, cells, breaking, log=quiet)
    report("a start whose step 2 is not a number: named, NaN from that step on, the other starts unaffected",
           summ2["stopped_at_step"] == {1: 2} and np.isfinite(out2["published_dq"][:2, 1, :5]).all()
           and np.isnan(out2["published_dq"][2:, 1]).all() and np.array_equal(out2["published_dq"][:, 0], d[:, 0], equal_nan=True)
           and summ2["distance_from_true_position_A"]["published"]["seen molecules (new states)"]["starts"] == 1)

    # check 1 must fail for a stepper with a wrong unit (momenta 10 times too large)
    def wrong_unit(numbers_, q0, p0, cell, n_steps):
        Q, P = stub_roller(numbers_, q0, 10.0 * np.asarray(p0), cell, n_steps)
        return [np.array(q0, float)] + Q[1:], [np.array(p0, float)] + P[1:]
    _, summ3 = run(z, cells, wrong_unit, log=quiet)
    report("check 1 fails when the stepper's momenta are 10 times too large, and passes for the made-up stepper",
           summ3["checks"]["one_step_mistake_is_small"] is False and summ["checks"]["one_step_mistake_is_small"] is True)
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj")
    ap.add_argument("--model")
    ap.add_argument("--train_xyz", default="data/organic8/train.xyz")
    ap.add_argument("--test_xyz", default="data/organic8/test.xyz")
    ap.add_argument("--out_dir")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    from energy_saved_organic import read_cells
    os.makedirs(args.out_dir, exist_ok=True)
    print("built-in test of the bookkeeping")
    passed = selftest()
    with np.load(args.traj, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    cells = read_cells(z, args.train_xyz, args.test_xyz)
    print(f"boxes read for {len(cells)} starts", flush=True)
    worst, ok3 = masses_agree()
    print(f"check 3, masses: largest difference between ASE's masses and the analysis table {worst:.1e} amu (limit 1e-3): {'PASS' if ok3 else 'FAIL'}")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    roll, info = published_roller(args.model, device)
    print("model:", info, flush=True)
    out, summary = run(z, cells, roll)
    ok4 = all(np.array_equal(out[f"{c}_d{x}"], z[f"{c}_d{x}"], equal_nan=True) for c in COPIED for x in "qp" if f"{c}_dq" in z)
    print(f"check 4, the chains copied from R04's file are unchanged: {'PASS' if ok4 else 'FAIL'}")
    summary["checks"].update({"built_in_test": bool(passed), "masses_largest_difference_amu": worst, "masses_agree": ok3,
                              "copied_chains_unchanged": bool(ok4)})
    summary["model"] = info
    summary["source"] = os.path.abspath(args.traj)
    # saved by rename, so that a reader never sees a half-written file
    tmp = os.path.join(args.out_dir, "trajectories.tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, os.path.join(args.out_dir, "trajectories.npz"))
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f)
    for gname, tab in summary["distance_from_true_position_A"]["published"].items():
        ours = summary["distance_from_true_position_A"].get("model", {}).get(gname, {})
        for cname in ELEMENT_CLASSES:
            if tab[cname] is not None:
                print(f"{gname}, {cname}: distance from the true position at step 1 and at the last step: published "
                      f"{tab[cname][1]:.4f} A, {tab[cname][-1]:.3f} A" + (f"; our model {ours[cname][1]:.4f} A, {ours[cname][-1]:.3f} A" if ours.get(cname) else ""))
    good = passed and ok3 and ok4 and summary["checks"]["one_step_mistake_is_small"] and summary["checks"]["same_state_twice_agrees"]
    print("wrote", os.path.join(args.out_dir, "trajectories.npz"), "| all checks passed" if good else "| A CHECK FAILED")
    sys.exit(2 if summary["stopped_at_step"] else (0 if good else 1))


if __name__ == "__main__":
    main()
