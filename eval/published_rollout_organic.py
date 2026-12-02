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
     state than the molecule moved during that step: for hydrogens and for heavier atoms separately,
     the typical position mistake is below 0.3 x the typical movement, and the typical momentum
     mistake is below 0.3 x the typical size of the true momentum. A wrong unit or a wrong mass
     would make the two about equal. (A model that is simply poor could also fail this check; the
     file is saved all the same, so that it can be looked at.)
  2. the same state stepped twice gives the same positions and momenta.
  3. the masses ASE gives the atoms are the masses the analysis scripts use.
  4. the saved file, read back, holds R04's truth and R04's chains unchanged.
A start whose rollout returns a value that is not a number is not followed further; its later entries
are NaN, it is named in summary.json, and the exit code is 2 (the analysis scripts need finite values).

R11 uses the same script for the published models with other step lengths (--step_fs 1, 4, 16, 32
or 64; see experiments/R11/card.md). The truth of R04 is saved every 8 fs for 192 fs. A model with
shorter steps takes several steps between two saved times (8 steps of 1 fs, 2 steps of 4 fs) and is
compared at every saved time. A model with longer steps takes one step between two compared times
and is compared at every 2nd, 4th or 8th saved time (16, 32, 64 fs). The new file then holds the
truth and R04's chains at the compared times only, and its "stride_fs" is the time between them.
With --step_fs 8 (the default) the file is the one R10 made.

Exit codes: 0 all checks passed; 1 a check of the bookkeeping failed (built-in test, checks 2 to 4);
2 a start was not followed to the end; 3 only check 1 failed (the file is complete; a model with a
long step can make a one-step mistake above the limit of check 1 without any fault in the wiring).

  python eval/published_rollout_organic.py --selftest
  python eval/published_rollout_organic.py --traj results/eval/r04/trajectories.npz --model <flashmd_8fs.pt> --out_dir results/eval/r10
  python eval/published_rollout_organic.py --traj results/eval/r04/trajectories.npz --model <flashmd_32fs.pt> --step_fs 32 --out_dir results/eval/r11/32fs
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_organic import GROUPS, MASS  # noqa: E402
from breakdown_water import FS  # noqa: E402

STRIDE_FS = 8.0                                   # the time between two saved times of R04's file
COPIED = ("model", "flip", "random", "one")       # chains of R04 kept in the new file
TIME_KEYS = ("truth_q", "truth_p") + tuple(f"{c}_d{x}" for c in COPIED for x in "qp")     # arrays whose first axis is time
ELEMENT_CLASSES = {"hydrogens": lambda z: z == 1, "carbons": lambda z: z == 6, "heavier atoms": lambda z: z > 1}


def plan(step_fs, saved_fs):
    """How a model that steps step_fs is compared with a truth saved every saved_fs. Returns (every, sub): the rollout
    is compared at every `every`-th saved time and takes `sub` model steps between two compared times. One of the two
    lengths has to be a whole multiple of the other."""
    a, b = round(step_fs * 1000), round(saved_fs * 1000)
    if a <= 0 or b <= 0 or abs(a - step_fs * 1000) > 1e-6 or abs(b - saved_fs * 1000) > 1e-6:
        raise ValueError(f"step {step_fs} fs and saved spacing {saved_fs} fs have to be positive multiples of 0.001 fs")
    if b % a == 0:
        return 1, b // a
    if a % b == 0:
        return a // b, 1
    raise ValueError(f"a step of {step_fs} fs cannot be compared with a truth saved every {saved_fs} fs")


def thin(z, every):
    """The arrays of R04's file that this script uses, at every `every`-th saved time (the start is kept). "stride_fs"
    becomes the time between two kept times."""
    keep = ("numbers", "split", "molecule", "frame", "stride_fs") + TIME_KEYS
    assert every >= 1 and all(k in z for k in ("numbers", "stride_fs", "truth_q", "truth_p"))
    T = z["truth_q"].shape[0]
    assert (T - 1) // every >= 1, "fewer than two compared times"
    assert (T - 1) % every == 0, "the compared times would not end on the last saved time"
    out = {}
    for k in keep:
        if k not in z:
            continue
        if k in TIME_KEYS:
            assert z[k].shape[0] == T, f"{k} does not have one entry per saved time"
            out[k] = z[k] if every == 1 else z[k][::every]
        elif k == "stride_fs":
            out[k] = np.array(float(z[k]) * every)
        else:
            out[k] = z[k]
    return out


def record(step, state, q0, p0, n_frames, sub):
    """step(): one model step. state(): (positions, momenta) now. Returns the lists of positions and momenta at the
    start and after sub, 2 sub, ... model steps (n_frames entries after the start). The state is looked at after
    every model step: as soon as it holds a value that is not a number, no further model step is taken, that state
    is the last entry of the lists, and the lists end there."""
    assert n_frames >= 1 and sub >= 1
    Q, P = [np.array(q0, float)], [np.array(p0, float)]
    for _ in range(n_frames):
        for _ in range(sub):
            step()
            q, p = state()
            if not (np.isfinite(q).all() and np.isfinite(p).all()):
                break                                   # no model step is taken on a state that is not a number
        Q.append(np.array(q, float))
        P.append(np.array(p, float))
        if not (np.isfinite(Q[-1]).all() and np.isfinite(P[-1]).all()):
            break
    return Q, P


def published_roller(model_path, device, step_fs=STRIDE_FS, sub=1):
    """Returns (roll, info). roll(numbers, q0, p0, cell, n_frames) -> lists of positions and momenta, the start first,
    then one entry after every `sub` model steps. One model step = one call of the authors' integrator with
    rescale_energy=False and a time step of step_fs."""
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
    assert abs(n_base * base_fs - step_fs) < 1e-9, f"this model steps {n_base} x {base_fs} fs, not {step_fs} fs"
    info = {"model_file": os.path.abspath(model_path), "base_time_step_fs": base_fs, "base_steps_per_model_step": n_base,
            "step_fs": float(step_fs), "model_steps_between_compared_times": int(sub),
            "dtype": str(model.capabilities().dtype), "device": str(device)}

    def roll(numbers, q0, p0, cell, n_frames):
        atoms = ase.Atoms(numbers=numbers, positions=q0, cell=cell, pbc=True)
        atoms.set_momenta(p0, apply_constraint=False)
        dyn = VelocityVerlet(atoms, timestep=step_fs * ase.units.fs, model=model, device=device, rescale_energy=False)
        return record(dyn.step, lambda: (atoms.get_positions().copy(), atoms.get_momenta().copy()), q0, p0, n_frames, sub)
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
    """z: the arrays of R04's file (as they are, or thinned by thin()). cells: the box of every start.
    roll(numbers, q0, p0, cell, K) returns the states at the start and at the K following compared times.
    Returns (arrays for the new file, summary)."""
    numbers = z["numbers"]
    S, nmax = numbers.shape
    present = numbers > 0
    n_atoms = present.sum(1)
    assert all(present[s, :n_atoms[s]].all() for s in range(S)), "a molecule's atoms are not the first entries of its row"
    xq, xp = z["truth_q"], z["truth_p"]
    T = xq.shape[0]
    K = T - 1
    spacing = float(z["stride_fs"])                                              # time between two compared times (fs)
    assert spacing > 0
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

    summary = {"starts": int(S), "steps": int(K), "time_fs": (np.arange(T) * spacing).tolist(),
               "time_between_compared_times_fs": spacing, "stopped_at_step": stopped,
               "distance_from_true_position_A": {"published": distance_table(dq)}}
    if "model_dq" in z:
        summary["distance_from_true_position_A"]["model"] = distance_table(z["model_dq"][:, :S])

    # check 1: the state at the first compared time (one model step from a true state, or several for a model whose
    # step is shorter than the saved spacing) against how far the molecule moved in that time, per class of atom,
    # for positions (against the movement) and for momenta (against the size of the true momentum)
    followed = [s for s in range(S) if s not in stopped]
    rms = lambda a: float(np.sqrt((a.astype(float) ** 2).sum(-1).mean())) if a.size else float("nan")   # noqa: E731
    check1, ok1 = {}, len(followed) > 0
    for cname in ("hydrogens", "heavier atoms"):
        pick = ELEMENT_CLASSES[cname]
        rows = [(s, pick(numbers[s, :n_atoms[s]])) for s in followed]
        rows = [(s, a) for s, a in rows if a.any()]
        q_mistake = np.median([rms(dq[1, s, :n_atoms[s]][a]) for s, a in rows])
        q_moved = np.median([rms((xq[1, s, :n_atoms[s]] - xq[0, s, :n_atoms[s]])[a]) for s, a in rows])
        p_mistake = np.median([rms(dp[1, s, :n_atoms[s]][a]) for s, a in rows])
        p_size = np.median([rms(xp[1, s, :n_atoms[s]][a]) for s, a in rows])
        good = bool(q_mistake < 0.3 * q_moved and p_mistake < 0.3 * p_size)
        ok1 = ok1 and good
        check1[cname] = {"position_mistake_typical_A": float(q_mistake), "movement_in_one_step_typical_A": float(q_moved),
                         "momentum_mistake_typical": float(p_mistake), "true_momentum_typical": float(p_size)}
        log(f"check 1, wiring, {cname}: typical position mistake after {spacing:g} fs {q_mistake:.4f} A against a movement of {q_moved:.4f} A; "
            f"momentum mistake {p_mistake:.3f} against a momentum of {p_size:.3f} (limit: each below 0.3 x): {'PASS' if good else 'FAIL'}")
    summary["checks"] = {"one_step": check1, "one_step_mistake_is_small": bool(ok1)}
    # check 2: the same state twice (the first start that was followed to the end)
    if followed:
        s2 = followed[0]
        n = n_atoms[s2]
        Qa, Pa = roll(numbers[s2, :n], xq[0, s2, :n], xp[0, s2, :n], np.asarray(cells[s2], float), 1)
        again_q = float(np.abs(Qa[1] - xq[1, s2, :n] - dq[1, s2, :n]).max())
        again_p = float(np.abs(Pa[1] - xp[1, s2, :n] - dp[1, s2, :n]).max() / np.abs(xp[1, s2, :n]).max())
        ok2 = bool(again_q < 1e-4 and again_p < 1e-4)
        log(f"check 2, the same state stepped twice (start {s2}): largest difference {again_q:.1e} A in positions and {again_p:.1e} "
            f"of the largest momentum (limit 1e-4 each): {'PASS' if ok2 else 'FAIL'}")
    else:
        again_q = again_p = float("nan")
        ok2 = False
        log("check 2, the same state stepped twice: no start was followed to the end, not tested: FAIL")
    summary["checks"].update({"same_state_twice_largest_position_difference_A": again_q,
                              "same_state_twice_largest_momentum_difference_relative": again_p, "same_state_twice_agrees": ok2})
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

    # the distance table against a plain calculation, for a chain that puts every carbon 0.03 A, every oxygen 0.04 A and
    # every hydrogen 0.05 A or 0.12 A (alternating) from its true position
    def shifted(numbers_, q0, p0, cell, n_steps):
        Q, P = stub_roller(numbers_, q0, p0, cell, n_steps)
        h_seen = 0
        for i, zn in enumerate(numbers_):
            if zn == 1:
                size = 0.05 if h_seen % 2 == 0 else 0.12
                h_seen += 1
            else:
                size = 0.03 if zn == 6 else 0.04
            for k_ in range(1, len(Q)):
                Q[k_][i, 0] = Q[0][i, 0] + k_ * STRIDE_FS * FS * p0[i, 0] / MASS[int(zn)] + size      # the truth plus the shift
                Q[k_][i, 1:] = Q[0][i, 1:] + k_ * STRIDE_FS * FS * p0[i, 1:] / MASS[int(zn)]
        return Q, P
    _, summ_s = run(z, cells, shifted, log=quiet)
    tab_s = summ_s["distance_from_true_position_A"]["published"]
    seen_t, unseen_t = tab_s["seen molecules (new states)"], tab_s["unseen molecules"]
    root = lambda *v: float(np.sqrt(np.mean(np.square(v))))                      # noqa: E731
    report("the distance table is a root mean square, per class of atom: methane (C, 4 H) and C-O-H give the values worked out by hand",
           abs(seen_t["hydrogens"][2] - root(0.05, 0.12, 0.05, 0.12)) < 1e-6 and abs(seen_t["carbons"][2] - 0.03) < 1e-6
           and abs(seen_t["heavier atoms"][2] - 0.03) < 1e-6 and abs(unseen_t["hydrogens"][2] - 0.05) < 1e-6
           and abs(unseen_t["carbons"][2] - 0.03) < 1e-6 and abs(unseen_t["heavier atoms"][2] - root(0.03, 0.04)) < 1e-6)
    c1 = summ_s["checks"]["one_step"]
    report("check 1 reports the mistake and the true movement of each class separately",
           # typical = the median over the four starts of each start's root mean square (two methanes, two C-O-H)
           abs(c1["heavier atoms"]["position_mistake_typical_A"] - 0.5 * (0.03 + root(0.03, 0.04))) < 1e-6
           and abs(c1["hydrogens"]["position_mistake_typical_A"] - 0.5 * (root(0.05, 0.12, 0.05, 0.12) + 0.05)) < 1e-6
           and abs(c1["hydrogens"]["movement_in_one_step_typical_A"]
                   - np.median([np.sqrt(((xq[1, s_, :5][numbers[s_, :5] == 1] - xq[0, s_, :5][numbers[s_, :5] == 1]) ** 2).sum(-1).mean())
                                for s_ in range(S)])) < 1e-9)

    # check 2 must fail for a stepper that gives a different answer each time, in positions or in momenta alone
    calls = {"n": 0}

    def unsteady(numbers_, q0, p0, cell, n_steps, what="q"):
        Q, P = stub_roller(numbers_, q0, p0, cell, n_steps)
        calls["n"] += 1
        for k_ in range(1, len(Q)):
            if what == "q":
                Q[k_] = Q[k_] + 1e-3 * calls["n"]
            else:
                P[k_] = P[k_] * (1.0 + 1e-3 * calls["n"])
        return Q, P
    _, summ_u = run(z, cells, unsteady, log=quiet)
    _, summ_v = run(z, cells, lambda *a: unsteady(*a, what="p"), log=quiet)
    report("check 2 fails when the second answer differs from the first, in positions or in momenta",
           summ_u["checks"]["same_state_twice_agrees"] is False and summ_v["checks"]["same_state_twice_agrees"] is False)
    # check 1 must fail when only the momenta are wrong (positions right)
    def wrong_momenta(numbers_, q0, p0, cell, n_steps):
        Q, P = stub_roller(numbers_, q0, p0, cell, n_steps)
        return Q, [P[0]] + [0.5 * x for x in P[1:]]
    _, summ_w = run(z, cells, wrong_momenta, log=quiet)
    report("check 1 fails when the positions are right and the momenta are half what they should be",
           summ_w["checks"]["one_step_mistake_is_small"] is False)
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

    # ---- R11: models with other step lengths
    report("plan: steps of 1, 4 and 8 fs are compared at every saved time with 8, 2 and 1 model steps between; steps of 16, 32 and 64 fs "
           "at every 2nd, 4th and 8th saved time with one model step between",
           [plan(s_, 8.0) for s_ in (1, 4, 8, 16, 32, 64)] == [(1, 8), (1, 2), (1, 1), (2, 1), (4, 1), (8, 1)])

    def refuses(*a):
        try:
            plan(*a)
        except ValueError:
            return True
        return False
    report("plan refuses a step that does not fit the saved spacing (3 fs, 12 fs, 0 fs)",
           refuses(3, 8.0) and refuses(12, 8.0) and refuses(0, 8.0))
    zt = thin(z, 2)                                                             # 5 saved times -> times 0, 2 and 4
    report("thin keeps the start and every 2nd saved time of the truth and of the copied chains, doubles the spacing and passes the rest on",
           zt["truth_q"].shape[0] == 3 and np.array_equal(zt["truth_q"][1], xq[2], equal_nan=True)
           and np.array_equal(zt["truth_p"][2], xp[4], equal_nan=True) and zt["model_dq"].shape[0] == 3
           and float(zt["stride_fs"]) == 16.0 and zt["numbers"] is z["numbers"] and zt["split"] is z["split"]
           and thin(z, 1)["truth_q"] is z["truth_q"] and float(thin(z, 1)["stride_fs"]) == 8.0)
    count = {"n": 0}

    def one_more():
        count["n"] += 1
    Qr, Pr = record(one_more, lambda: (np.full((2, 3), float(count["n"])), np.full((2, 3), -float(count["n"]))),
                    np.zeros((2, 3)), np.zeros((2, 3)), 2, 3)
    report("record takes 3 model steps between two entries and returns the start plus one entry per compared time",
           count["n"] == 6 and len(Qr) == 3 and len(Pr) == 3 and Qr[0][0, 0] == 0.0 and Qr[1][0, 0] == 3.0 and Pr[2][0, 0] == -6.0)
    count["n"] = 0
    Qn, _ = record(one_more, lambda: (np.full((2, 3), np.nan if count["n"] >= 2 else 1.0), np.ones((2, 3))),
                   np.zeros((2, 3)), np.zeros((2, 3)), 5, 1)
    report("record stops after the first entry that is not a number", len(Qn) == 3 and count["n"] == 2)
    count["n"] = 0
    Qm, Pm = record(one_more, lambda: (np.full((2, 3), np.nan if count["n"] >= 13 else float(count["n"])), np.ones((2, 3))),
                    np.zeros((2, 3)), np.zeros((2, 3)), 5, 8)
    report("record with 8 model steps between entries: a state that is not a number at model step 13 ends the rollout there, "
           "with no model step taken on it",
           count["n"] == 13 and len(Qm) == 3 and len(Pm) == 3 and Qm[1][0, 0] == 8.0 and np.isnan(Qm[2]).all())
    count["n"] = 0
    Qi, Pi = record(one_more, lambda: (np.full((2, 3), float(count["n"])), np.full((2, 3), np.inf if count["n"] >= 13 else 1.0)),
                    np.zeros((2, 3)), np.zeros((2, 3)), 5, 8)
    report("the same when only a momentum is not a number (here: infinite) and every position is fine",
           count["n"] == 13 and len(Qi) == 3 and len(Pi) == 3 and Qi[2][0, 0] == 13.0 and np.isinf(Pi[2]).all() and Pi[1][0, 0] == 1.0)

    def refuses_thin(every_):
        try:
            thin(z, every_)
        except AssertionError:
            return True
        return False
    report("thin refuses a spacing that would not end on the last saved time (5 saved times, every 3rd)", refuses_thin(3) and not refuses_thin(4))
    # a truth that changes in time and chains that carry their time: 9 saved times, every 4th kept
    T9 = 9
    tq9 = np.arange(T9, dtype=float)[:, None, None, None] * np.ones((1, S, nmax, 3))
    z9 = {"numbers": numbers, "split": z["split"], "molecule": z["molecule"], "frame": z["frame"], "stride_fs": np.array(8.0),
          "truth_q": tq9, "truth_p": 10.0 * tq9, "model_dq": 100.0 * tq9, "model_dp": 1000.0 * tq9,
          "flip_dq": 7.0 * np.concatenate([tq9, tq9], axis=1), "flip_dp": 70.0 * np.concatenate([tq9, tq9], axis=1),
          "signs": np.zeros((T9 - 1, 2 * S)), "half_dq": tq9}
    z9t = thin(z9, 4)
    at = lambda a_: a_[:, 0, 0, 0].tolist()                                      # noqa: E731
    report("thin, time-coded arrays: the truth, its momenta and every copied chain are taken at saved times 0, 4 and 8; "
           "arrays this script does not use are left out",
           at(z9t["truth_q"]) == [0.0, 4.0, 8.0] and at(z9t["truth_p"]) == [0.0, 40.0, 80.0] and at(z9t["model_dq"]) == [0.0, 400.0, 800.0]
           and at(z9t["model_dp"]) == [0.0, 4000.0, 8000.0] and at(z9t["flip_dq"]) == [0.0, 28.0, 56.0] and at(z9t["flip_dp"]) == [0.0, 280.0, 560.0]
           and z9t["flip_dq"].shape[1] == 2 * S and float(z9t["stride_fs"]) == 32.0 and "signs" not in z9t and "half_dq" not in z9t)
    # a truth whose positions and momenta change in time, and a stepper that returns that truth plus a known offset:
    # the stored differences are the offsets only if each state is compared with the truth of the same time
    xq_v = xq * 1.0
    xp_v = xp * (1.0 + 0.25 * np.arange(T))[:, None, None, None]
    z_v = dict(z, truth_q=xq_v, truth_p=xp_v)
    for ev_ in (1, 2):
        zt_v = thin(z_v, ev_)

        def truth_plus(numbers_, q0, p0, cell, n_frames, zt_=zt_v):
            n_ = len(numbers_)
            s_ = [s__ for s__ in range(S) if np.array_equal(zt_["truth_q"][0, s__, :n_], q0) and (numbers[s__, :n_] == numbers_).all()]
            assert len(s_) == 1
            return ([np.array(q0, float)] + [zt_["truth_q"][k_, s_[0], :n_] + 0.02 for k_ in range(1, n_frames + 1)],
                    [np.array(p0, float)] + [zt_["truth_p"][k_, s_[0], :n_] * 1.01 for k_ in range(1, n_frames + 1)])
        out_v, _ = run(zt_v, cells, truth_plus, log=quiet)
        tp = zt_v["truth_p"]
        report(f"a truth that changes in time, compared at every {ev_} saved time(s): positions and momenta are stored against the truth of the same time",
               np.allclose(out_v["published_dq"][1:][:, present], 0.02, atol=1e-6)
               and np.allclose(out_v["published_dp"][1:][:, present], 0.01 * tp[1:][:, present], rtol=1e-4, atol=1e-7)
               and not np.allclose(0.01 * tp[1][present], 0.01 * tp[2][present], rtol=1e-2))

    def stub_with(step_fs_, sub_):
        """straight flight for step_fs_ per model step, every momentum times 0.999 per model step; sub_ model steps per entry"""
        def roll_(numbers_, q0, p0, cell, n_frames):
            m_ = np.array([MASS[int(v)] for v in numbers_])[:, None]
            st = {"q": np.array(q0, float), "p": np.array(p0, float)}

            def step_():
                st["q"] = st["q"] + step_fs_ * FS * st["p"] / m_
                st["p"] = 0.999 * st["p"]
            return record(step_, lambda: (st["q"].copy(), st["p"].copy()), q0, p0, n_frames, sub_)
        return roll_
    geo = lambda n_: sum(0.999 ** j for j in range(n_))                          # noqa: E731
    # a 16 fs model on the thinned file: 2 compared times, one model step between them
    ev, sb = plan(16.0, float(z["stride_fs"]))
    out_l, summ_l = run(thin(z, ev), cells, stub_with(16.0, sb), log=quiet)
    kk = 2
    report("a model with 16 fs steps: compared at 0, 16 and 32 fs, and its positions and momenta are stored against the truth at the same time",
           summ_l["time_fs"] == [0.0, 16.0, 32.0] and summ_l["steps"] == 2 and out_l["published_dq"].shape[0] == 3
           and out_l["truth_q"].shape[0] == 3 and float(out_l["stride_fs"]) == 16.0
           and np.allclose(out_l["published_dp"][kk][present], ((0.999 ** kk - 1.0) * xp[0])[present], rtol=1e-4, atol=1e-7)
           and np.allclose(out_l["published_dq"][kk][present], ((geo(kk) - kk) * 16.0 * FS * xp[0] / m_all)[present], rtol=1e-3, atol=1e-7))
    # a 4 fs model on the full file: every saved time, two model steps between them
    ev, sb = plan(4.0, float(z["stride_fs"]))
    out_s, summ_s4 = run(thin(z, ev), cells, stub_with(4.0, sb), log=quiet)
    kk = 3
    report("a model with 4 fs steps: compared at every saved time after two model steps each",
           summ_s4["time_fs"] == [0.0, 8.0, 16.0, 24.0, 32.0] and out_s["published_dq"].shape[0] == T
           and np.allclose(out_s["published_dp"][kk][present], ((0.999 ** (2 * kk) - 1.0) * xp[0])[present], rtol=1e-4, atol=1e-7)
           and np.allclose(out_s["published_dq"][kk][present], ((geo(2 * kk) - 2 * kk) * 4.0 * FS * xp[0] / m_all)[present], rtol=1e-3, atol=1e-7))
    res_l = analyse(out_l, ["published", "model"], 20, 0, log=quiet)
    cool_l = res_l["groups"]["unseen molecules"]["chains"]["published"]["temperature_minus_truth_K"]["value"]
    report("the thinned file is read by eval/breakdown_organic.py and its time axis is 0, 16, 32 fs",
           res_l["time_fs"] == [0.0, 16.0, 32.0] and len(cool_l) == 3 and cool_l[0] == 0.0 and cool_l[-1] < cool_l[1] < 0.0)
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj")
    ap.add_argument("--model")
    ap.add_argument("--train_xyz", default="data/organic8/train.xyz")
    ap.add_argument("--test_xyz", default="data/organic8/test.xyz")
    ap.add_argument("--out_dir")
    ap.add_argument("--step_fs", type=float, default=STRIDE_FS, help="the step of the model (fs)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    from energy_saved_organic import read_cells
    os.makedirs(args.out_dir, exist_ok=True)
    print("built-in test of the bookkeeping")
    passed = selftest()
    with np.load(args.traj, allow_pickle=False) as f:
        z_all = {k: f[k] for k in f.files}
    assert abs(float(z_all["stride_fs"]) - STRIDE_FS) < 1e-12, "the saved trajectories are not 8 fs apart"
    every, sub = plan(args.step_fs, float(z_all["stride_fs"]))
    z = thin(z_all, every)
    print(f"model step {args.step_fs:g} fs: compared at every {every} saved time(s), {float(z['stride_fs']):g} fs apart, "
          f"{z['truth_q'].shape[0] - 1} compared times after the start, {sub} model step(s) between two of them", flush=True)
    cells = read_cells(z, args.train_xyz, args.test_xyz)
    print(f"boxes read for {len(cells)} starts", flush=True)
    worst, ok3 = masses_agree()
    print(f"check 3, masses: largest difference between ASE's masses and the analysis table {worst:.1e} amu (limit 1e-3): {'PASS' if ok3 else 'FAIL'}")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    roll, info = published_roller(args.model, device, args.step_fs, sub)
    with open(args.model, "rb") as f:
        info["sha256"] = hashlib.sha256(f.read()).hexdigest()
    print("model:", info, flush=True)
    out, summary = run(z, cells, roll)
    # saved by rename, so that a reader never sees a half-written file
    tmp = os.path.join(args.out_dir, "trajectories.tmp.npz")
    final = os.path.join(args.out_dir, "trajectories.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, final)
    # check 4: the saved file, read back, against R04's file read again from disk (at the compared times)
    ok4 = True
    with np.load(final, allow_pickle=False) as new, np.load(args.traj, allow_pickle=False) as old_f:
        old = thin({k: old_f[k] for k in old_f.files}, every)
        for k in ["numbers", "split", "molecule", "frame", "stride_fs", "truth_q", "truth_p"] + [f"{c}_d{x}" for c in COPIED for x in "qp"]:
            if k in old:
                a, b = new[k], old[k]
                same = a.shape == b.shape and (np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b))
                ok4 = ok4 and bool(same)
        ok4 = ok4 and np.array_equal(new["published_dq"], out["published_dq"], equal_nan=True) \
            and np.array_equal(new["published_dp"], out["published_dp"], equal_nan=True)
    print(f"check 4, the saved file read back holds R04's truth and chains unchanged: {'PASS' if ok4 else 'FAIL'}")
    summary["checks"].update({"built_in_test": bool(passed), "masses_largest_difference_amu": worst, "masses_agree": ok3,
                              "copied_chains_unchanged": bool(ok4)})
    summary["model"] = info
    summary["source"] = os.path.abspath(args.traj)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f)
    for gname, tab in summary["distance_from_true_position_A"]["published"].items():
        ours = summary["distance_from_true_position_A"].get("model", {}).get(gname, {})
        for cname in ELEMENT_CLASSES:
            if tab[cname] is not None:
                print(f"{gname}, {cname}: distance from the true position at step 1 and at the last step: published "
                      f"{tab[cname][1]:.4f} A, {tab[cname][-1]:.3f} A" + (f"; our model {ours[cname][1]:.4f} A, {ours[cname][-1]:.3f} A" if ours.get(cname) else ""))
    books = passed and ok3 and ok4 and summary["checks"]["same_state_twice_agrees"]       # the bookkeeping and the wiring that does not depend on how good the model is
    small = summary["checks"]["one_step_mistake_is_small"]
    n_stopped = len(summary["stopped_at_step"])
    if n_stopped:
        verdict, code = f"| {n_stopped} START(S) NOT FOLLOWED TO THE END", 2
    elif not books:
        verdict, code = "| A CHECK FAILED", 1
    elif not small:
        verdict, code = "| ONLY CHECK 1 FAILED (the mistake at the first compared time is above its limit)", 3
    else:
        verdict, code = "| all checks passed", 0
    print("wrote", final, verdict)
    sys.exit(code)


if __name__ == "__main__":
    main()
