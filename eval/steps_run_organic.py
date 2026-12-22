"""
R15, the runs behind the measurement of the trained step models. See experiments/R15/card.md.

One call per trained model of the set of experiments/R12/card.md (flashmd_organic<S>_steps with S = 1, 4, 8, 9,
11, 12, 15, 16, 32 or 64 fs, and flashmd_organic1_steps_change). The model is stepped by itself: nothing rescales
its energy or corrects it in any other way.

  single steps   one step from the TRUE state at 0, 5, 10, ..., 195 fs after each of R04's 126 starts;
  rollouts       from the true state at 0, 3, 6 and 9 fs after each start, the model fed its own output, for
                 300 fs (as many whole steps as fit), every step saved. The four start times put the same bond
                 on four different places of its swing (a C-H bond swings once in about 12 fs).

The true states are those of the true paths of R14 (eval/vib_run_organic.py truth: exact dynamics with PET-MAD,
the potential the training data was made with, saved every 1 fs from 60 fs before each start to 1000 fs after
it). Every model gets the same true states, the same start times and the same total time; only its step differs.
A step is a whole number of fs, so every state a model reaches has a true state at the same time.

Which molecules: R04's 126 starts are 63 states of 21 molecules these models were trained on and 63 states of 21
molecules they never saw (the split of our first 8 fs model, which the set keeps).

Checks, printed and stored in the file:
  - the model's own step is the step of its config (the stepping function refuses otherwise);
  - wiring: for the heavier atoms, the true movement over one step and the true momentum after it are the model's
    times a factor near 1 (the best single factor has to lie between 0.5 and 2). A wrong mass scaling of the
    targets gives about 3.5 or 0.3 for carbon, and a model read with the wrong kind of momentum target (the
    momentum itself against its change) gives 0.3 or a negative factor. For the model that predicts the change
    of momentum the same is asked of the change of momentum over the step, where a wrong scaling of the change
    shows (the momentum itself hardly moves in 1 fs and would hide it). The factor is 1 / (1 + r x r) for a
    rightly wired model whose mistake is r times the true movement, so a model fails only when its mistake is
    as large as the movement itself;
  - the same state twice gives the same result (limit 1e-5, as eval/vib_run_organic.py);
  - every single step returned numbers.
  - no rollout was cut short by an error of the program (out of memory, a lost card): such a file is not a
    statement about the model, and the analysis does not take it.
Reported and not judged (a model with a long step may be right and still inaccurate): the size of the one-step
mistake against what happened during the step, for hydrogens and heavier atoms (root mean square over the three
components of every atom); and the rollouts that stopped being numbers, which are listed.
Exit code 0 if the checks pass, 1 if one fails (the file is written either way, with the checks in it).

Runs in the training environment (env_train.sh), one graphics card:
  python eval/steps_run_organic.py --truth results/eval/r14/organic_truth.npz \
      --model results/runs/flashmd_organic12_steps/model.pt --config configs/flashmd_organic12_steps.yaml \
      --out results/eval/r15/steps_12fs.npz
  python eval/steps_run_organic.py --selftest          # no model, no cluster
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

SAVE_FS = 1.0                # spacing of the saved true path
FACTOR_RANGE = (0.5, 2.0)    # wiring: the best single factor between the model's and the true movement and momentum of the heavier atoms
TWICE_LIMIT = 1e-5


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a, float) ** 2)))


# ---------------------------------------------------------------- the model
def make_step(model_path, config, device):
    """Returns (F, step_fs, info). F(numbers, cell, q, p) -> (q, p) one step later, plain positions (A) and
    momenta (ASE units). The targets of these models are mass-scaled with the masses of the config, and the
    change model predicts p0 + (p1 - p0) / sqrt(m): both are undone by eval/eval_onestep._metatrain_one_step."""
    import ase
    import yaml
    from eval.eval_onestep import _metatrain_one_step, load_flashmd
    cfg = yaml.safe_load(open(config))
    step_fs = float(cfg["architecture"]["training"]["timestep"])
    change = bool(cfg["architecture"]["model"].get("predict_momenta_as_difference", False))
    masses_z = {int(k): float(v) for k, v in cfg["architecture"]["training"]["masses"].items()}
    model = load_flashmd(model_path, step_fs, device)

    def F(numbers, cell, q, p):
        a = ase.Atoms(numbers=numbers, positions=q, cell=cell, pbc=True)
        a.set_momenta(p, apply_constraint=False)
        q1, p1 = _metatrain_one_step(a, model, step_fs, device, True, change, masses_z)     # raises if the model's own step is not step_fs
        return np.asarray(q1, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    info = {"model": os.path.abspath(model_path), "config": os.path.abspath(config), "step_fs": step_fs,
            "predicts_the_change_of_momentum": change, "masses": masses_z, "device": str(device)}
    return F, step_fs, info


# ---------------------------------------------------------------- the runs
def run(F, step_fs, z, one_step_every_fs=5.0, one_step_last_fs=195.0, start_times_fs=(0.0, 3.0, 6.0, 9.0), rollout_fs=300.0, max_starts=0, log=print, predicts_change=False):
    """z: the arrays of the true-path file (times_fs [T]; q, p [T, S, nmax, 3]; numbers [S, nmax], 0 = no atom;
    cells [S, 3, 3]). predicts_change: the model predicts the change of momentum (the wiring check then also asks
    for the change of momentum). Returns (arrays to save, checks)."""
    times, numbers, cells = np.asarray(z["times_fs"], float), z["numbers"], z["cells"]
    Tq, Tp = z["q"], z["p"]
    S, nmax = numbers.shape
    if max_starts:
        S = min(S, max_starts)
    n_atoms = (numbers > 0).sum(1)
    i0 = int(np.argmin(np.abs(times)))
    assert abs(times[i0]) < 1e-9 and np.allclose(np.diff(times), SAVE_FS, atol=1e-9), "the true path has to be saved every 1 fs and hold the time 0"
    per = int(round(step_fs / SAVE_FS))
    assert abs(per * SAVE_FS - step_fs) < 1e-9 and per >= 1, "the step has to be a whole number of fs"
    start_times = np.asarray(start_times_fs, float)
    assert all(abs(t / SAVE_FS - round(t / SAVE_FS)) < 1e-9 for t in start_times), "start times have to be whole numbers of fs"
    index = lambda t: i0 + int(round(t / SAVE_FS))            # noqa: E731

    # ---- single steps from true states
    one_times = np.arange(0.0, one_step_last_fs + 1e-9, one_step_every_fs)
    assert index(one_times[-1]) + per < len(times), "the true path is too short for the single steps"
    one_q = np.full((len(one_times), S, nmax, 3), np.nan); one_p = np.full_like(one_q, np.nan)
    t0 = time.time()
    for s in range(S):
        n = n_atoms[s]
        for i, t in enumerate(one_times):
            q1, p1 = F(numbers[s, :n], cells[s], Tq[index(t), s, :n], Tp[index(t), s, :n])
            one_q[i, s, :n], one_p[i, s, :n] = q1, p1
        if (s + 1) % 20 == 0 or s + 1 == S:
            log(f"single steps: {s + 1}/{S} starts, {time.time() - t0:.0f} s")

    # ---- the one-step mistake against what happened during the step (reported), and the wiring check
    f0 = np.array([index(t) for t in one_times])
    true_q, true_p, start_q, start_p = Tq[f0 + per][:, :S], Tp[f0 + per][:, :S], Tq[f0][:, :S], Tp[f0][:, :S]
    c1 = {}
    for name, sel in (("hydrogens", numbers[:S] == 1), ("heavier atoms", numbers[:S] > 1)):
        m = np.broadcast_to(sel[None, :, :, None], true_q.shape)
        if not m.any():
            continue
        c1[name] = {"position_mistake_A": rms(one_q[m] - true_q[m]), "moved_A": rms(true_q[m] - start_q[m]),
                    "momentum_mistake": rms(one_p[m] - true_p[m]), "momentum_changed_by": rms(true_p[m] - start_p[m]), "momentum_size": rms(true_p[m])}
        c1[name]["position_share"] = c1[name]["position_mistake_A"] / c1[name]["moved_A"]
        c1[name]["momentum_share"] = c1[name]["momentum_mistake"] / c1[name]["momentum_size"]
        log(f"one step, {name}: position mistake {c1[name]['position_mistake_A']:.2e} A against {c1[name]['moved_A']:.2e} A moved "
            f"({c1[name]['position_share']:.3f} of it); momentum mistake {c1[name]['momentum_share']:.3f} of the momentum size")
    real = np.broadcast_to((numbers[:S] > 0)[None, :, :, None], one_q.shape)
    finite = bool(np.isfinite(one_q[real]).all() and np.isfinite(one_p[real]).all())
    log(f"check, every single step returned numbers: {'PASS' if finite else 'FAIL'}")
    heavy = np.broadcast_to((numbers[:S] > 1)[None, :, :, None], true_q.shape)
    factors, wired = {}, finite
    if finite and heavy.any():
        mq, tq = (one_q - start_q)[heavy], (true_q - start_q)[heavy]          # the model's and the true movement over the step
        mp, tp = one_p[heavy], true_p[heavy]
        mc, tc = (one_p - start_p)[heavy], (true_p - start_p)[heavy]          # the model's and the true change of momentum over the step
        factors = {"movement": float((mq * tq).sum() / max((mq * mq).sum(), 1e-300)), "momentum": float((mp * tp).sum() / max((mp * mp).sum(), 1e-300)),
                   "change of momentum": float((mc * tc).sum() / max((mc * mc).sum(), 1e-300))}
        judged = ["movement", "momentum"] + (["change of momentum"] if predicts_change else [])
        wired = bool(all(FACTOR_RANGE[0] < factors[k] < FACTOR_RANGE[1] for k in judged))
        log(f"check, wiring: for the heavier atoms the true movement is {factors['movement']:.3f} times the model's, the true momentum {factors['momentum']:.3f} times, the true change of momentum "
            f"{factors['change of momentum']:.3f} times (judged: {', '.join(judged)}; each has to lie between {FACTOR_RANGE[0]} and {FACTOR_RANGE[1]}): {'PASS' if wired else 'FAIL'}")

    # ---- check: the same state twice
    n = n_atoms[0]
    a = F(numbers[0, :n], cells[0], Tq[i0, 0, :n], Tp[i0, 0, :n]); b = F(numbers[0, :n], cells[0], Tq[i0, 0, :n], Tp[i0, 0, :n])
    twice_q = float(np.max(np.abs(a[0] - b[0]) / np.maximum(np.abs(b[0]), 1.0)))
    twice_p = float(np.max(np.abs(a[1] - b[1])) / max(np.sqrt((b[1] ** 2).mean()), 1e-30))
    twice = bool(twice_q <= TWICE_LIMIT and twice_p <= TWICE_LIMIT)
    log(f"check, the same state twice: largest position difference {twice_q:.1e}, momentum {twice_p:.1e} (limit {TWICE_LIMIT:.0e}): {'PASS' if twice else 'FAIL'}")

    # ---- rollouts
    n_steps = int(np.floor(rollout_fs / step_fs + 1e-9))
    assert n_steps >= 1, "the rollout is shorter than one step"
    assert index(start_times.max()) + n_steps * per < len(times) and index(start_times.min()) >= 0, "the true path is too short for the rollouts"
    A = len(start_times)
    RQ = np.full((A, n_steps + 1, S, nmax, 3), np.nan); RP = np.full_like(RQ, np.nan)
    stopped = []
    t0 = time.time()
    for ai, ts in enumerate(start_times):
        for s in range(S):
            n = n_atoms[s]
            q, p = np.array(Tq[index(ts), s, :n], float), np.array(Tp[index(ts), s, :n], float)
            RQ[ai, 0, s, :n], RP[ai, 0, s, :n] = q, p
            for k in range(1, n_steps + 1):
                try:
                    q, p = F(numbers[s, :n], cells[s], q, p)
                except Exception as e:  # noqa: BLE001  one rollout that cannot go on must not lose the others; it is listed
                    stopped.append({"start_time_fs": float(ts), "start": int(s), "first_step_that_is_not_a_number": int(k), "the_model_raised": f"{type(e).__name__}: {str(e)[:200]}"})
                    break
                if not (np.isfinite(q).all() and np.isfinite(p).all()):
                    stopped.append({"start_time_fs": float(ts), "start": int(s), "first_step_that_is_not_a_number": int(k)})
                    break
                RQ[ai, k, s, :n], RP[ai, k, s, :n] = q, p
        log(f"rollouts from {ts:g} fs: {S} starts x {n_steps} steps, {time.time() - t0:.0f} s since the first")
    if stopped:
        log(f"{len(stopped)} of {A * S} rollout(s) stopped being a number or raised an error: {stopped[:10]}{' ...' if len(stopped) > 10 else ''}")
    raised = sum(1 for e in stopped if "the_model_raised" in e)
    log(f"check, no rollout was cut short by an error of the program ({raised} were): {'PASS' if raised == 0 else 'FAIL'}")
    checks = {"one_step_mistake": c1, "every_single_step_returned_numbers": finite, "wiring_factors_of_the_heavier_atoms": factors, "wiring_is_right": wired,
              "same_state_twice_agrees": twice, "same_state_twice_largest_difference": {"position_relative": twice_q, "momentum_share_of_spread": twice_p},
              "rollouts_that_stopped_being_numbers": stopped, "rollouts_cut_short_by_an_error_of_the_program": raised, "passed": bool(finite and wired and twice and raised == 0)}
    q0 = RQ[:, 0].copy()
    arrays = {"step_fs": step_fs, "starts": S, "one_times_fs": one_times, "one_q": one_q, "one_p": one_p,
              "start_times_fs": start_times, "roll_steps": n_steps, "roll_dq": (RQ - q0[:, None]).astype(np.float32), "roll_p": RP.astype(np.float32), "roll_q0": q0}
    return arrays, checks


def save(path, arrays, checks, info):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, checks=json.dumps(checks), model=json.dumps(info), **arrays)
    os.replace(tmp, path)


def read_rollouts(f):
    """The rollouts of a saved file as plain positions and momenta: [A, K + 1, S, nmax, 3] each."""
    return f["roll_q0"][:, None] + f["roll_dq"].astype(np.float64), f["roll_p"].astype(np.float64)


# ---------------------------------------------------------------- tests without a model
def made_up_truth(rng, n_starts=5, before_fs=10, after_fs=140, step_raw=4):
    """True paths of small made-up molecules under the stand-in potential of eval/petmad_worker.py (springs between
    all pairs), every 1 fs, in the layout of the true-path file. Returns (z, masses per start)."""
    import ase
    import ase.units
    from eval.petmad_worker import stub_forces, verlet
    dt = 0.25 * ase.units.fs
    mols = ([6, 1, 1, 1, 1], [8, 1, 1], [6, 6, 1, 1, 1, 1, 1, 1], [7, 1, 1, 1])
    nmax = max(len(m) for m in mols)
    T = before_fs + after_fs + 1
    Q = np.zeros((T, n_starts, nmax, 3)); P = np.zeros_like(Q)
    numbers = np.zeros((n_starts, nmax), int); masses = []
    for s in range(n_starts):
        z = np.array(mols[s % len(mols)]); n = len(z)
        m = ase.Atoms(numbers=z).get_masses()
        q = rng.normal(size=(n, 3)) * 0.8; p = rng.normal(size=(n, 3)) * np.sqrt(m)[:, None] * 0.05
        numbers[s, :n] = z; masses.append(m)
        # backwards from the start, then forwards (as eval/vib_run_organic.true_paths)
        qq, pp = q.copy(), -p.copy()
        for k in range(1, before_fs + 1):
            qq, pp = verlet(stub_forces, qq, pp, m, step_raw, dt)
            Q[before_fs - k, s, :n], P[before_fs - k, s, :n] = qq, -pp
        Q[before_fs, s, :n], P[before_fs, s, :n] = q, p
        qq, pp = q.copy(), p.copy()
        for k in range(1, after_fs + 1):
            qq, pp = verlet(stub_forces, qq, pp, m, step_raw, dt)
            Q[before_fs + k, s, :n], P[before_fs + k, s, :n] = qq, pp
    z = {"times_fs": np.arange(-before_fs, after_fs + 1, dtype=float), "q": Q, "p": P, "numbers": numbers,
         "cells": np.stack([np.eye(3) * (50.0 + s) for s in range(n_starts)])}
    return z, masses


def selftest():
    import ase
    import ase.units
    from eval.petmad_worker import stub_forces, verlet
    ok = True

    def check(text, cond):
        print(("PASS  " if cond else "FAIL  ") + text)
        return bool(cond)
    rng = np.random.default_rng(0)
    z, masses = made_up_truth(rng)
    dt = 0.25 * ase.units.fs
    quiet = lambda *a, **k: None      # noqa: E731
    calls, phase = [], ["single steps"]

    def exact(step):                                           # the exact dynamics of the stand-in potential as "model" with this step
        def F(numbers, cell, q, p):
            calls.append((phase[0], len(numbers), float(cell[0, 0])))
            return verlet(stub_forces, np.array(q, float), np.array(p, float), ase.Atoms(numbers=numbers).get_masses(), int(round(step * 4)), dt)
        return F
    def phases(text):                                          # the runner's own lines say where it is
        phase[0] = "single steps" if text.startswith("single steps") else "rollouts" if text.startswith(("check, the same state twice", "rollouts")) else phase[0]
    for step in (1.0, 3.0, 12.0):
        phase[0] = "single steps"
        arr, chk = run(exact(step), step, z, one_step_every_fs=5.0, one_step_last_fs=20.0, start_times_fs=(0.0, 3.0, 6.0), rollout_fs=100.0, log=phases)
        i0, per = 10, int(step)
        RQ, RP = read_rollouts(arr)
        K = arr["roll_steps"]
        good = K == int(100 // step) and RQ.shape[:3] == (3, K + 1, 5)
        worst_q = worst_p = 0.0
        for ai, ts in enumerate((0, 3, 6)):
            for s in range(5):
                n = int((z["numbers"][s] > 0).sum())
                for k in range(K + 1):
                    worst_q = max(worst_q, np.abs(RQ[ai, k, s, :n] - z["q"][i0 + ts + k * per, s, :n]).max())
                    worst_p = max(worst_p, np.abs(RP[ai, k, s, :n] - z["p"][i0 + ts + k * per, s, :n]).max())
                good &= bool(np.isnan(RQ[ai, :, s, n:]).all())
        ok &= check(f"step {step:g} fs, the exact dynamics as model: {K} steps; every rollout state is the true state at start time + k x step "
                    f"(largest difference {worst_q:.1e} A, momenta {worst_p:.1e}; float32 storage), places without an atom are empty", good and worst_q < 2e-6 and worst_p < 2e-5)
        one_ok = True
        for i, t in enumerate(arr["one_times_fs"]):
            for s in range(5):
                n = int((z["numbers"][s] > 0).sum())
                one_ok &= np.allclose(arr["one_q"][i, s, :n], z["q"][i0 + int(t) + per, s, :n], atol=1e-9) and np.allclose(arr["one_p"][i, s, :n], z["p"][i0 + int(t) + per, s, :n], atol=1e-9)
        ok &= check(f"step {step:g} fs: every single step from the true state at 0, 5, ..., 20 fs is the true state one step later; checks pass", one_ok and chk["passed"]
                    and chk["one_step_mistake"]["hydrogens"]["position_share"] < 1e-6)
    own = {(5, 50.0), (3, 51.0), (8, 52.0), (4, 53.0), (5, 54.0)}
    ok &= check("the model is given each molecule's own atoms and its own box, in the single steps and in the rollouts",
                {c[1:] for c in calls if c[0] == "single steps"} == own and {c[1:] for c in calls if c[0] == "rollouts"} == own)
    arr, chk = run(exact(4.0), 4.0, z, one_step_last_fs=20.0, rollout_fs=40.0, max_starts=2, log=quiet)
    ok &= check("with max_starts 2 only the first two starts are run", int(arr["starts"]) == 2 and arr["one_q"].shape[1] == 2 and arr["roll_dq"].shape[2] == 2 and chk["passed"])

    # the model is fed its own output: a model that adds 0.001 A to every x at each step is 0.001 x k off after k steps
    # only if step k starts from the state of step k - 1 (the potential does not depend on where the molecule is)
    def shifted(numbers, cell, q, p):
        q1, p1 = exact(4.0)(numbers, cell, q, p)
        return q1 + np.array([1e-3, 0.0, 0.0]), p1
    arr, chk = run(shifted, 4.0, z, one_step_last_fs=20.0, start_times_fs=(0.0, 3.0), rollout_fs=40.0, log=quiet)
    RQ, _ = read_rollouts(arr)
    off = np.array([np.nanmax(np.abs(RQ[1, k, 2, :8] - z["q"][10 + 3 + 4 * k, 2, :8] - np.array([1e-3 * k, 0.0, 0.0]))) for k in range(11)])
    ok &= check(f"a model that shifts every atom by 0.001 A per step: after k steps the rollout is the true state shifted by 0.001 x k (largest difference {off.max():.1e} A), so each step starts from the model's own last state",
                off.max() < 2e-6 and chk["passed"])

    # a model that does not move the atoms: reported (the mistake equals the movement); its wiring factor for the movement is 0 over 0, so the check fails
    still = lambda numbers, cell, q, p: (np.array(q, float), np.array(p, float))      # noqa: E731
    arr, chk = run(still, 4.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet)
    ok &= check(f"a model that leaves every atom where it is: position mistake {chk['one_step_mistake']['hydrogens']['position_share']:.2f} of the movement (reported); the wiring check fails",
                abs(chk["one_step_mistake"]["hydrogens"]["position_share"] - 1.0) < 1e-9 and not chk["wiring_is_right"] and not chk["passed"])

    # a model whose momenta lack the mass scaling for the heavier atoms (p / sqrt(m) in place of p)
    def unscaled(numbers, cell, q, p):
        q1, p1 = exact(4.0)(numbers, cell, q, p)
        return q1, p1 / np.sqrt(ase.Atoms(numbers=numbers).get_masses())[:, None]
    arr, chk = run(unscaled, 4.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet)
    f = chk["wiring_factors_of_the_heavier_atoms"]
    ok &= check(f"a model whose momenta lack the mass scaling: the true momentum of the heavier atoms is {f['momentum']:.2f} times the model's (sqrt of the mass, 3.4 to 4); the wiring check fails",
                3.3 < f["momentum"] < 4.1 and abs(f["movement"] - 1) < 1e-6 and not chk["wiring_is_right"] and not chk["passed"])

    # momenta with the mass scaling undone twice (p x sqrt(m)): the true momentum is 0.25 to 0.29 times the model's
    def twice_scaled(numbers, cell, q, p):
        q1, p1 = exact(4.0)(numbers, cell, q, p)
        return q1, p1 * np.sqrt(ase.Atoms(numbers=numbers).get_masses())[:, None]
    arr, chk = run(twice_scaled, 4.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet)
    ok &= check(f"a model whose momenta have the mass scaling undone twice: factor {chk['wiring_factors_of_the_heavier_atoms']['momentum']:.2f}; the wiring check fails",
                0.24 < chk["wiring_factors_of_the_heavier_atoms"]["momentum"] < 0.30 and not chk["wiring_is_right"])

    # the model that predicts the change, with the change left unscaled: p0 + (p1 - p0) / sqrt(m). The momentum itself looks right at 1 fs; its change does not
    def change_unscaled(numbers, cell, q, p):
        q1, p1 = exact(1.0)(numbers, cell, q, p)
        return q1, np.asarray(p) + (p1 - np.asarray(p)) / np.sqrt(ase.Atoms(numbers=numbers).get_masses())[:, None]
    arr, chk_m = run(change_unscaled, 1.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet)
    arr, chk_c = run(change_unscaled, 1.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet, predicts_change=True)
    fc = chk_c["wiring_factors_of_the_heavier_atoms"]
    ok &= check(f"a 1 fs change model whose change lacks the mass scaling: the momentum looks right (factor {fc['momentum']:.2f}), the change of momentum does not ({fc['change of momentum']:.2f}); "
                f"judged as a change model the wiring check fails (judged as a momentum model it would pass, which is why the change is asked of the change model)",
                abs(fc["momentum"] - 1) < 0.1 and 3.3 < fc["change of momentum"] < 4.1 and not chk_c["wiring_is_right"] and not chk_c["passed"] and chk_m["wiring_is_right"])
    arr, chk = run(exact(1.0), 1.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet, predicts_change=True)
    ok &= check("a rightly wired change model passes", chk["passed"] and abs(chk["wiring_factors_of_the_heavier_atoms"]["change of momentum"] - 1) < 1e-6)

    # a momentum model read as a model that predicts the change: p0 + (p_out - p0) x sqrt(m) in place of p_out x sqrt(m)
    def as_change(numbers, cell, q, p):
        q1, p1 = exact(4.0)(numbers, cell, q, p)
        sm = np.sqrt(ase.Atoms(numbers=numbers).get_masses())[:, None]
        return q1, np.asarray(p) + (p1 / sm - np.asarray(p)) * sm
    arr, chk = run(as_change, 4.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet)
    ok &= check(f"a momentum model read as one that predicts the change: wiring factor of the momentum {chk['wiring_factors_of_the_heavier_atoms']['momentum']:.2f}; the wiring check fails", not chk["wiring_is_right"] and not chk["passed"])

    # an inaccurate but rightly wired model (noise of 0.6 of every movement and momentum; the old limit of 0.5 on the mistake would have failed it)
    nrng = np.random.default_rng(5)

    def weak(numbers, cell, q, p):
        q1, p1 = exact(4.0)(numbers, cell, q, p)
        return q1 + 0.6 * (q1 - q) * nrng.normal(size=q1.shape), p1 * (1 + 0.6 * nrng.normal(size=p1.shape))
    arr, chk = run(weak, 4.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet)
    twice_only = [k for k in ("every_single_step_returned_numbers", "wiring_is_right") if not chk[k]]
    ok &= check(f"an inaccurate model that is wired rightly (mistake {chk['one_step_mistake']['heavier atoms']['position_share']:.2f} of the movement, {chk['one_step_mistake']['heavier atoms']['momentum_share']:.2f} of the momentum): "
                f"wiring factors {chk['wiring_factors_of_the_heavier_atoms']['movement']:.2f} and {chk['wiring_factors_of_the_heavier_atoms']['momentum']:.2f}; the wiring check passes",
                twice_only == [] and chk["one_step_mistake"]["heavier atoms"]["momentum_share"] > 0.5)

    # a model that gives another result the second time
    count = [0]

    def noisy(numbers, cell, q, p):
        count[0] += 1
        q1, p1 = exact(4.0)(numbers, cell, q, p)
        return q1 + 1e-4 * (count[0] % 2), p1
    arr, chk = run(noisy, 4.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet)
    ok &= check("a model that answers differently the second time: the same-state check fails", not chk["same_state_twice_agrees"] and not chk["passed"])

    # a model that stops giving numbers for the 8-atom molecule at its third step of a rollout
    seen = {}

    def breaks(numbers, cell, q, p):
        q1, p1 = exact(4.0)(numbers, cell, q, p)
        if len(numbers) == 8 and seen.get("rolling"):
            seen["n"] = seen.get("n", 0) + 1
            if seen["n"] == 3:
                q1 = q1 * np.nan
        return q1, p1
    logged = []

    def log(text):
        logged.append(text)
        if text.startswith("check, the same state twice"):
            seen["rolling"] = True                             # everything after this line is a rollout
    arr, chk = run(breaks, 4.0, z, one_step_last_fs=20.0, start_times_fs=(0.0,), rollout_fs=40.0, log=log)
    RQ, _ = read_rollouts(arr)
    st = chk["rollouts_that_stopped_being_numbers"]
    ok &= check(f"a rollout that stops being a number at its third step: listed ({st}), its first two steps kept, the rest empty, other rollouts complete, file checks still pass",
                st == [{"start_time_fs": 0.0, "start": 2, "first_step_that_is_not_a_number": 3}] and np.isfinite(RQ[0, :3, 2, :8]).all() and np.isnan(RQ[0, 3:, 2, :8]).all()
                and np.isfinite(RQ[0, :, 0, :5]).all() and chk["passed"])

    # a model that raises an error in one rollout
    seen2 = {}

    def raises(numbers, cell, q, p):
        if len(numbers) == 3 and seen2.get("rolling"):
            seen2["n"] = seen2.get("n", 0) + 1
            if seen2["n"] == 2:
                raise RuntimeError("made-up fault")
        return exact(4.0)(numbers, cell, q, p)

    def log2(text):
        if text.startswith("check, the same state twice"):
            seen2["rolling"] = True
    arr, chk = run(raises, 4.0, z, one_step_last_fs=20.0, start_times_fs=(0.0,), rollout_fs=40.0, log=log2)
    RQ, _ = read_rollouts(arr)
    st = chk["rollouts_that_stopped_being_numbers"]
    ok &= check("a model call that raises an error at the second step of one rollout: that rollout is listed with the error and keeps its first step, the others are complete and saved, "
                "and the file does not pass its checks (an error of the program is not a statement about the model)",
                len(st) == 1 and st[0]["start"] == 1 and st[0]["first_step_that_is_not_a_number"] == 2 and "made-up fault" in st[0]["the_model_raised"]
                and np.isfinite(RQ[0, :2, 1, :3]).all() and np.isnan(RQ[0, 2:, 1, :3]).all() and np.isfinite(RQ[0, :, 0, :5]).all()
                and chk["rollouts_cut_short_by_an_error_of_the_program"] == 1 and not chk["passed"])

    # saving and reading back
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        arr, chk = run(exact(4.0), 4.0, z, one_step_last_fs=20.0, rollout_fs=40.0, log=quiet)
        save(os.path.join(tmp, "x", "run.npz"), arr, chk, {"model": "made up", "step_fs": 4.0})
        with np.load(os.path.join(tmp, "x", "run.npz"), allow_pickle=False) as f:
            back = {k: f[k] for k in f.files}
        RQ2, RP2 = read_rollouts(back)
        ok &= check("a saved file reads back: the same rollouts, the step, the start times, the checks and the model's description",
                    np.array_equal(RQ2, read_rollouts(arr)[0], equal_nan=True) and float(back["step_fs"]) == 4.0 and list(back["start_times_fs"]) == [0.0, 3.0, 6.0, 9.0]
                    and json.loads(str(back["checks"]))["passed"] is True and json.loads(str(back["model"]))["model"] == "made up")

    # refusals
    for text, kw in (("a step that is not a whole number of fs", {"step": 2.5}), ("a rollout longer than the true path", {"rollout_fs": 500.0}),
                     ("single steps beyond the true path", {"one_step_last_fs": 200.0}), ("a start time that is not a whole number of fs", {"start_times_fs": (0.0, 2.5)})):
        step = kw.pop("step", 4.0)
        try:
            run(exact(step), step, z, **{"one_step_last_fs": 20.0, "rollout_fs": 40.0, **kw}, log=quiet)
            refused = False
        except AssertionError:
            refused = True
        ok &= check(f"refused: {text}", refused)
    print("selftest: PASS" if ok else "selftest: FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--truth", default="results/eval/r14/organic_truth.npz")
    ap.add_argument("--model")
    ap.add_argument("--config")
    ap.add_argument("--out")
    ap.add_argument("--one_step_every_fs", type=float, default=5.0)
    ap.add_argument("--one_step_last_fs", type=float, default=195.0)
    ap.add_argument("--start_times_fs", default="0,3,6,9")
    ap.add_argument("--rollout_fs", type=float, default=300.0)
    ap.add_argument("--max_starts", type=int, default=0, help="only the first few starts (timing a small batch)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.model and args.config and args.out):
        ap.error("--model, --config and --out are needed")
    if os.path.exists(args.out):
        print(f"{args.out} exists; nothing is overwritten"); return 1
    with np.load(args.truth, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    tc = json.loads(str(z["checks"])) if "checks" in z else {}
    if not tc.get("agrees_with_r04"):
        print(f"the true-path file {args.truth} does not say that it agrees with R04's true path; not used"); return 1
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    F, step_fs, info = make_step(args.model, args.config, device)
    info.update({"truth": os.path.abspath(args.truth), "tested_on": "R04's 126 starts: 63 states of 21 molecules these models were trained on, 63 of 21 they never saw; true states from exact PET-MAD dynamics"})
    print("model:", info, flush=True)
    log = lambda text: print(text, flush=True)      # noqa: E731
    arrays, checks = run(F, step_fs, z, args.one_step_every_fs, args.one_step_last_fs, tuple(float(x) for x in args.start_times_fs.split(",")), args.rollout_fs, args.max_starts, log,
                         predicts_change=info["predicts_the_change_of_momentum"])
    save(args.out, arrays, checks, info)
    print("wrote", args.out, "| all checks passed" if checks["passed"] else "| A CHECK FAILED")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
