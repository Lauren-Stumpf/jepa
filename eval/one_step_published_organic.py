"""
The mistake of ONE step of each published FlashMD model, against exact dynamics over the same time (a check of R11).

Why. R11 compares the published models with the exact trajectory only at the times that trajectory was saved, every
8 fs. For the 1 fs and 4 fs models the first comparison therefore comes after 8 and 2 model steps, and R11 found them
further from the truth there than one step of the 8 fs model. This script measures what R11 could not: for every model,
the state after a single step from a true state, against the exact state after the same time (1, 4, 8, 16, 32 or 64 fs).

Two stages, because the published models are in the cache of one node and the potential is in the cache of the other:

  model   (FlashMD environment, one graphics card)  for every step length, ONE step of the published model from each
          of R04's 126 starts, with the authors' integrator and no corrections (eval/published_rollout_organic.py's
          published_roller). The states are saved to <out_dir>/model_states.npz.
  exact   (worker processes with PET-MAD)            the exact state of every start after 1, 4, 8, 16, 32 and 64 fs
          (velocity Verlet, 0.25 fs steps, the settings of R04), then the comparison, written to <out_dir>/one_step.json.

What is compared, per step length, group of starts (seen or unseen molecules) and class of atom (hydrogens, heavier
atoms), pooled over all atoms as in R04 (root mean square):
  position_mistake_A        distance between the model's atom and the exact atom
  moved_A                   how far the atom really moved in that time (for scale)
  momentum_mistake_relative momentum difference divided by the size of the exact momentum
and per group:  temperature_minus_exact_K   temperature of the model's state minus that of the exact state (kelvin;
                the energy of motion of all atoms / (1.5 kB N)), the middle start and the mean over starts.

Checks
  a. the exact state after 8 fs equals the 8 fs state stored in R04's file (the same dynamics made both)
  b. one step of the 8 fs model is as far from the truth as R10 and R11 found at 8 fs (printed next to their numbers,
     which are read from <r11>/8fs/summary.json)
  c. eight exact pieces add up: the exact state after 64 fs is computed from the start in one piece, and the 1 fs
     state in one piece of 4 steps; nothing is chained, so one wrong piece cannot spoil another
Nothing is overwritten: an output file that exists stops the stage.

  python eval/one_step_published_organic.py --selftest
  python eval/one_step_published_organic.py --stage model --models 1=/path/flashmd_1fs.pt 4=... --out_dir results/eval/r11/one_step
  python eval/one_step_published_organic.py --stage exact --out_dir results/eval/r11/one_step --worker_gpus 0,1,2,3,4,5,6,7
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from breakdown_organic import GROUPS, MASS  # noqa: E402
from breakdown_water import FS, KB  # noqa: E402

STEPS = (1, 4, 8, 16, 32, 64)
RAW_FS = 0.25
CLASSES = {"hydrogens": lambda z: z == 1, "heavier atoms": lambda z: z > 1}


def load_starts(traj):
    with np.load(traj, allow_pickle=False) as f:
        z = {k: f[k] for k in ("numbers", "split", "molecule", "frame", "stride_fs", "truth_q", "truth_p")}
    assert float(z["stride_fs"]) == 8.0, "R04's file is expected to be saved every 8 fs"
    present = z["numbers"] > 0
    n = present.sum(1)
    assert all(present[s, :n[s]].all() for s in range(len(n))), "a molecule's atoms are not the first entries of its row"
    return z, n


def model_stage(z, n_atoms, cells, rollers, log=print):
    """rollers: {step in fs: roll}; roll(numbers, q0, p0, cell, 1) -> ([start, after one step], [same for momenta]).
    Returns the arrays for model_states.npz."""
    numbers, xq, xp = z["numbers"], z["truth_q"], z["truth_p"]
    S, nmax = numbers.shape
    out = {"numbers": numbers, "split": z["split"], "molecule": z["molecule"], "frame": z["frame"], "q0": xq[0].astype(float), "p0": xp[0].astype(float)}
    for step, roll in rollers.items():
        q, p = np.full((S, nmax, 3), np.nan), np.full((S, nmax, 3), np.nan)
        for s in range(S):
            n = n_atoms[s]
            Q, P = roll(numbers[s, :n], xq[0, s, :n], xp[0, s, :n], np.asarray(cells[s], float), 1)
            assert np.array_equal(Q[0], xq[0, s, :n]) and np.array_equal(P[0], xp[0, s, :n]), "the model step does not start on the truth"
            assert len(Q) == 2 and len(P) == 2, f"start {s}, {step} fs: expected the start and one state after it"
            q[s, :n], p[s, :n] = Q[1], P[1]
        bad = [s for s in range(S) if not (np.isfinite(q[s, :n_atoms[s]]).all() and np.isfinite(p[s, :n_atoms[s]]).all())]
        log(f"{step} fs: one model step from {S} starts" + (f"; starts with a value that is not a number: {bad}" if bad else ""), flush=True)
        out[f"q_{step}"], out[f"p_{step}"] = q, p
    return out


def exact_states(exact, z, n_atoms, cells, steps):
    """{step in fs: (q, p)} padded like the file: the exact state of every start after that time, each computed from the
    start in one piece. exact(states, n) advances every state by n steps of 0.25 fs."""
    numbers, xq, xp = z["numbers"], z["truth_q"], z["truth_p"]
    S, nmax = numbers.shape
    starts = [{"numbers": numbers[s, :n_atoms[s]], "masses": np.full(n_atoms[s], np.nan), "cell": np.asarray(cells[s], float)} for s in range(S)]
    out = {}
    for step in steps:
        n_raw = int(round(step / RAW_FS))
        assert abs(n_raw * RAW_FS - step) < 1e-12
        Q, P = exact([(starts[s], xq[0, s, :n_atoms[s]].astype(float), xp[0, s, :n_atoms[s]].astype(float)) for s in range(S)], n_raw)
        q, p = np.full((S, nmax, 3), np.nan), np.full((S, nmax, 3), np.nan)
        for s in range(S):
            q[s, :n_atoms[s]], p[s, :n_atoms[s]] = Q[s], P[s]
        assert np.isfinite(q[numbers > 0]).all() and np.isfinite(p[numbers > 0]).all(), f"the exact dynamics returned a value that is not a number at {step} fs"
        out[step] = (q, p)
    return out


def compare(z, m, ex, steps):
    """m: the arrays of model_states.npz. ex: from exact_states. Returns the result dict."""
    numbers, split = z["numbers"], z["split"]
    present = numbers > 0
    mass = np.where(present, np.vectorize(lambda v: MASS.get(int(v), 1.0))(numbers), 1.0)
    n_atoms = present.sum(1)
    q0 = z["truth_q"][0].astype(float)
    assert np.array_equal(m["numbers"], numbers) and np.array_equal(np.nan_to_num(m["q0"]), np.nan_to_num(q0)), "the model states were not made from these starts"

    def pooled(d2, sel):                                   # root mean square over the chosen atoms
        return float(np.sqrt(d2[sel].mean())) if sel.any() else None

    def temperature(p):                                    # per start: energy of motion / (1.5 kB N)
        k = np.where(present, (np.nan_to_num(p) ** 2).sum(-1) / (2 * mass), 0.0).sum(1)
        return k / (1.5 * KB * n_atoms)
    out = {"steps_fs": list(steps), "groups": {}}
    for gname, gsplit in GROUPS.items():
        g = split == gsplit
        rows = {}
        for step in steps:
            qm, pm = m[f"q_{step}"], m[f"p_{step}"]
            qe, pe = ex[step]
            ok = np.array([np.isfinite(qm[s, :n_atoms[s]]).all() and np.isfinite(pm[s, :n_atoms[s]]).all() for s in range(len(n_atoms))])
            use = g & ok
            row = {"starts": int(g.sum()), "starts_used": int(use.sum())}
            for cname, pick in CLASSES.items():
                sel = pick(numbers) & present & use[:, None]
                row[cname] = {"position_mistake_A": pooled(((qm - qe) ** 2).sum(-1), sel), "moved_A": pooled(((qe - q0) ** 2).sum(-1), sel),
                              "momentum_mistake_relative": (pooled(((pm - pe) ** 2).sum(-1), sel) / pooled((pe ** 2).sum(-1), sel)) if sel.any() else None}
            dT = (temperature(pm) - temperature(pe))[use]
            row["temperature_minus_exact_K"] = {"median": float(np.median(dT)), "mean": float(dT.mean())} if use.any() else None
            rows[str(step)] = row
        out["groups"][gname] = rows
    return out


# ---------------------------------------------------------------- built-in tests
def selftest():
    from petmad_worker import stub_forces, verlet
    ok = True

    def report(name, good):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {name}: {'PASS' if good else 'FAIL'}")
    rng = np.random.default_rng(0)
    rows = ([6, 1, 1, 1, 1], [6, 6, 8, 1, 1, 1, 1, 1, 1], [7, 1, 1, 1], [6, 8, 8, 1])
    S, nmax = 8, 10
    numbers = np.zeros((S, nmax), int)
    for s in range(S):
        numbers[s, :len(rows[s % 4])] = rows[s % 4]
    present = numbers > 0
    n_atoms = present.sum(1)
    mass = np.where(present, np.vectorize(lambda v: MASS.get(int(v), 1.0))(numbers), 1.0)
    q0 = np.where(present[..., None], rng.normal(scale=0.9, size=(S, nmax, 3)), np.nan)
    p0 = np.where(present[..., None], rng.normal(size=(S, nmax, 3)) * np.sqrt(mass * KB * 700.0)[..., None], np.nan)
    dt = RAW_FS * FS

    def fake_exact(states, n_raw):                         # the worker's velocity Verlet with its made-up forces and the analysis masses
        Q, P = [], []
        for st, q, p in states:
            assert np.isnan(st["masses"]).all()
            m_ = np.array([MASS[int(v)] for v in st["numbers"]])
            a, b = verlet(stub_forces, np.array(q, float), np.array(p, float), m_, n_raw, dt)
            Q.append(a); P.append(b)
        return Q, P
    # R04's layout: the truth at 0 and 8 fs (two more times are not needed here)
    tq, tp = np.full((2, S, nmax, 3), np.nan), np.full((2, S, nmax, 3), np.nan)
    tq[0], tp[0] = q0, p0
    for s in range(S):
        n = n_atoms[s]
        tq[1, s, :n], tp[1, s, :n] = verlet(stub_forces, q0[s, :n], p0[s, :n], mass[s, :n], 32, dt)
    z = {"numbers": numbers, "split": np.array(["train"] * 4 + ["test"] * 4), "molecule": np.array([f"m{s}" for s in range(S)]), "frame": np.arange(S),
         "stride_fs": np.array(8.0), "truth_q": tq, "truth_p": tp}
    cells = [np.eye(3) * 30.0] * S

    def made_up_model(step, shrink, shift):
        """One step of `step` fs: the exact state, then every momentum times `shrink` and every hydrogen moved by `shift` A along x."""
        def roll(numbers_, q, p, cell, n_frames):
            assert n_frames == 1
            m_ = np.array([MASS[int(v)] for v in numbers_])
            a, b = verlet(stub_forces, np.array(q, float), np.array(p, float), m_, int(round(step / RAW_FS)), dt)
            a = a + np.where((numbers_ == 1)[:, None], np.array([shift, 0.0, 0.0]), 0.0)
            return [np.array(q, float), a], [np.array(p, float), shrink * b]
        return roll
    m = model_stage(z, n_atoms, cells, {1: made_up_model(1, 1.0, 0.0), 8: made_up_model(8, 0.9, 0.02), 64: made_up_model(64, 1.1, 0.0)}, log=lambda *a, **k: None)
    report("model stage: one state per start and step length, padded like the file, the start kept",
           sorted(k for k in m if k[:2] in ("q_", "p_")) == ["p_1", "p_64", "p_8", "q_1", "q_64", "q_8"] and m["q_8"].shape == (S, nmax, 3)
           and np.isnan(m["q_8"][~present]).all() and np.isfinite(m["q_8"][present]).all() and np.array_equal(np.nan_to_num(m["q0"]), np.nan_to_num(q0)))
    ex = exact_states(fake_exact, z, n_atoms, cells, (1, 8, 64))
    report("exact stage: the state after 8 fs equals the 8 fs state of R04's layout, and each time is computed in one piece from the start",
           np.allclose(ex[8][0][present], tq[1][present], atol=1e-12) and np.allclose(ex[8][1][present], tp[1][present], atol=1e-12)
           and not np.allclose(ex[64][0][present], ex[8][0][present]))
    r = compare(z, m, ex, (1, 8, 64))
    g = r["groups"]["seen molecules (new states)"]
    # the 1 fs made-up model is exact; the 8 fs one puts every hydrogen 0.02 A off and shrinks every momentum by a tenth, which cools
    # every start by 19 hundredths of its temperature; the 64 fs one makes every momentum a tenth larger (21 hundredths warmer)
    T8 = np.array([(np.where(present[s], (np.nan_to_num(ex[8][1][s]) ** 2).sum(-1) / (2 * mass[s]), 0).sum()) / (1.5 * KB * n_atoms[s]) for s in range(4)])
    T64 = np.array([(np.where(present[s], (np.nan_to_num(ex[64][1][s]) ** 2).sum(-1) / (2 * mass[s]), 0).sum()) / (1.5 * KB * n_atoms[s]) for s in range(4)])
    report("comparison: an exact model has no mistake; a hydrogen shift of 0.02 A reads 0.02 A for hydrogens and 0 for heavier atoms; momenta "
           "a tenth too small read 0.1 of their size and a temperature 0.19 of the exact one lower; a tenth too large, 0.21 higher",
           g["1"]["hydrogens"]["position_mistake_A"] < 1e-12 and g["1"]["heavier atoms"]["momentum_mistake_relative"] < 1e-12
           and abs(g["1"]["temperature_minus_exact_K"]["mean"]) < 1e-9
           and abs(g["8"]["hydrogens"]["position_mistake_A"] - 0.02) < 1e-12 and g["8"]["heavier atoms"]["position_mistake_A"] < 1e-12
           and abs(g["8"]["hydrogens"]["momentum_mistake_relative"] - 0.1) < 1e-12 and abs(g["8"]["heavier atoms"]["momentum_mistake_relative"] - 0.1) < 1e-12
           and abs(g["8"]["temperature_minus_exact_K"]["mean"] + 0.19 * T8.mean()) < 1e-9 and abs(g["8"]["temperature_minus_exact_K"]["median"] + 0.19 * np.median(T8)) < 1e-9
           and abs(g["64"]["temperature_minus_exact_K"]["mean"] - 0.21 * T64.mean()) < 1e-9
           and g["8"]["starts"] == 4 and g["8"]["starts_used"] == 4 and g["8"]["hydrogens"]["moved_A"] > 0.01 and g["64"]["hydrogens"]["moved_A"] > g["1"]["hydrogens"]["moved_A"])
    # the pooled root mean square, by hand, for the heavier atoms' movement in 8 fs of the unseen group
    sel = (numbers > 1) & (z["split"] == "test")[:, None]
    by_hand = float(np.sqrt((((ex[8][0] - q0) ** 2).sum(-1))[sel].mean()))
    report("comparison: the values are pooled over all atoms of a class in a group", abs(r["groups"]["unseen molecules"]["8"]["heavier atoms"]["moved_A"] - by_hand) < 1e-12)
    # a start whose model state is not a number is left out and counted
    m2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
    m2["p_8"][1, 0, 0] = np.nan
    r2 = compare(z, m2, ex, (8,))
    report("a start whose model state is not a number is left out of its group and the count says so",
           r2["groups"]["seen molecules (new states)"]["8"]["starts_used"] == 3 and r2["groups"]["unseen molecules"]["8"]["starts_used"] == 4
           and abs(r2["groups"]["seen molecules (new states)"]["8"]["hydrogens"]["position_mistake_A"] - 0.02) < 1e-12)
    try:
        compare(z, {**m, "q0": m["q0"] + 1e-3}, ex, (8,))
        refused = False
    except AssertionError:
        refused = True
    report("model states that were made from other starts are refused", refused)
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(os.path.join(tmp, "t.npz"), **z)
        z2, n2 = load_starts(os.path.join(tmp, "t.npz"))
        report("load_starts reads the file and the number of atoms of every start", (n2 == n_atoms).all() and np.array_equal(z2["numbers"], numbers))
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("model", "exact"))
    ap.add_argument("--traj", default="results/eval/r04/trajectories.npz")
    ap.add_argument("--train_xyz", default="data/organic8/train.xyz")
    ap.add_argument("--test_xyz", default="data/organic8/test.xyz")
    ap.add_argument("--models", nargs="*", default=[], help="for the model stage: <step in fs>=<model file>, one per step length")
    ap.add_argument("--r11", default="results/eval/r11", help="for the exact stage: where R11's results are (its 8 fs numbers are printed next to this check's)")
    ap.add_argument("--out_dir", default="results/eval/r11/one_step")
    ap.add_argument("--worker_python", default="/storage3/lauren/code/flashmd/.venv/bin/python")
    ap.add_argument("--worker_gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--workers_per_gpu", type=int, default=3)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.stage:
        ap.error("give --stage model or --stage exact")
    from energy_saved_organic import read_cells
    z, n_atoms = load_starts(args.traj)
    cells = read_cells(z, args.train_xyz, args.test_xyz)
    states_path, result_path = os.path.join(args.out_dir, "model_states.npz"), os.path.join(args.out_dir, "one_step.json")
    if args.stage == "model":
        if os.path.exists(states_path):
            sys.exit(f"{states_path} exists; nothing is overwritten")
        files = dict(a.split("=", 1) for a in args.models)
        assert sorted(int(k) for k in files) == sorted(STEPS), f"give one model file for each of {STEPS} fs"
        import torch
        from published_rollout_organic import published_roller
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rollers, info = {}, {}
        for step in STEPS:
            rollers[step], info[step] = published_roller(files[str(step)], device, step_fs=float(step), sub=1)   # refuses a file whose own step is not `step`
            print(f"{step} fs: {info[step]}", flush=True)
        out = model_stage(z, n_atoms, cells, rollers)
        os.makedirs(args.out_dir, exist_ok=True)
        with open(states_path + ".tmp", "wb") as f:
            np.savez(f, **out)
        os.replace(states_path + ".tmp", states_path)
        with open(os.path.join(args.out_dir, "models.json"), "w") as f:
            json.dump({str(k): v for k, v in info.items()}, f, indent=1)
        print("wrote", states_path, flush=True)
        return
    if os.path.exists(result_path):
        sys.exit(f"{result_path} exists; nothing is overwritten")
    with np.load(states_path, allow_pickle=False) as f:
        m = {k: f[k] for k in f.files}
    from rollout_error_organic import Exact
    gpus = [int(g) for g in args.worker_gpus.split(",")] if args.worker_gpus else [None]
    logs = os.path.join(args.out_dir, "workers")
    os.makedirs(logs, exist_ok=True)
    exact = Exact(args.worker_python, gpus, args.workers_per_gpu, logs)
    try:
        ex = exact_states(exact, z, n_atoms, cells, STEPS)
    finally:
        exact.close()
    present = z["numbers"] > 0
    d8 = float(np.abs(ex[8][0] - z["truth_q"][1])[present].max())
    p8 = float(np.abs(ex[8][1] - z["truth_p"][1])[present].max() / np.abs(z["truth_p"][1][present]).max())
    out = compare(z, m, ex, STEPS)
    out["checks"] = {"exact_8_fs_against_R04_largest_position_difference_A": d8, "exact_8_fs_against_R04_largest_momentum_difference_relative": p8,
                     "exact_8_fs_equals_R04": bool(d8 < 1e-5 and p8 < 1e-5)}
    print(f"check a: the exact state after 8 fs against the 8 fs state of R04's file: largest difference {d8:.2e} A, momenta {p8:.2e} of the largest "
          f"(limit 1e-5 each): {'PASS' if out['checks']['exact_8_fs_equals_R04'] else 'FAIL'}", flush=True)
    r11 = os.path.join(args.r11, "8fs", "summary.json")
    if os.path.exists(r11):
        tab = json.load(open(r11))["distance_from_true_position_A"]["published"]
        for gname in GROUPS:
            mine = out["groups"][gname]["8"]["hydrogens"]["position_mistake_A"]
            theirs = tab[gname]["hydrogens"][1]
            out["checks"][f"8_fs_hydrogens_against_R11_{gname}"] = {"this_check_A": mine, "R11_A": theirs, "agree": bool(abs(mine - theirs) < 1e-4)}
            print(f"check b, {gname}: one step of the 8 fs model, hydrogens: {mine:.5f} A here, {theirs:.5f} A in R11: {'PASS' if abs(mine - theirs) < 1e-4 else 'FAIL'}", flush=True)
    with open(result_path + ".tmp", "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    os.replace(result_path + ".tmp", result_path)
    for gname in GROUPS:
        for step in STEPS:
            r = out["groups"][gname][str(step)]
            h, x = r["hydrogens"], r["heavier atoms"]
            print(f"{gname}, {step} fs: hydrogens {h['position_mistake_A']:.4f} A off after moving {h['moved_A']:.4f} A, momenta {h['momentum_mistake_relative']:.3f} of their size; "
                  f"heavier atoms {x['position_mistake_A']:.4f} A after {x['moved_A']:.4f} A, momenta {x['momentum_mistake_relative']:.3f}; "
                  f"temperature against exact {r['temperature_minus_exact_K']['median']:+.1f} K (middle start), {r['temperature_minus_exact_K']['mean']:+.1f} K (mean)", flush=True)
    print("wrote", result_path, flush=True)
    ok = out["checks"]["exact_8_fs_equals_R04"] and all(v["agree"] for k, v in out["checks"].items() if isinstance(v, dict))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
