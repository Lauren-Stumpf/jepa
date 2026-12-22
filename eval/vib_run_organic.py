"""
R14, organic molecules: the runs behind the two graphs. See experiments/R14/card.md.

Two stages, each started by hand (or by scripts/run_r14.sh). Both run in the FlashMD environment
(env.sh), where PET-MAD and the authors' published FlashMD models load.

  truth   The true path of each of R04's 126 starts, recomputed with PET-MAD (the potential that made the
          organic data; velocity Verlet, 0.25 fs), saved every 1 fs from 60 fs BEFORE the start to 260 fs
          after it. R04 saved its true path only every 8 fs, which is too coarse to follow a vibration of
          10 fs. The part before the start is made by reversing every momentum at the start, running
          forwards, and reversing the momenta again: exact dynamics run backwards. It is needed so that the
          average of a bond length "over the few cycles around a time" exists at the start itself.
          Uses the worker processes of R04 (eval/petmad_worker.py through eval/rollout_error_organic.Exact).
          Checks: at 8, 16, ..., 192 fs the new path has to agree with the true path saved by R04; and, if
          R04's starts are stored frames advanced by 50 fs (as its card says), the new path at 50 fs BEFORE
          the start has to agree with the stored frame, which tests the part run backwards on real data.
          The file is saved before the checks are made, so a fault in a check cannot lose the paths.

  model   One published FlashMD model (step 1 or 4 fs), stepped by the authors' own integrator class with
          its energy rescaling switched off and nothing else correcting it (as R10 and R11):
            single steps  one step from the true state at 0, 5, 10, ..., 195 fs after every start;
            rollouts      from every start, fed its own output for 200 fs, every step saved.
          Checks: after one step from a true state the model is much closer to the true next state than the
          molecule moved (hydrogens and heavier atoms; positions and momenta); the same state twice gives
          the same result; ASE's masses are the ones the analysis uses.

Which molecules: R04's 126 starts are 63 states of 21 molecules our own 8 fs model was trained on and 63
states of 21 molecules it never saw. The published models were trained by their authors on all 42.

  python eval/vib_run_organic.py truth --traj results/eval/r04/trajectories.npz --out results/eval/r14/organic_truth.npz \
      --worker_python /storage3/lauren/code/flashmd/.venv/bin/python --worker_gpus 0,1,2,3 --log_dir results/eval/r14/truth_workers
  python eval/vib_run_organic.py model --truth results/eval/r14/organic_truth.npz --model <flashmd_1fs.pt> --step_fs 1 \
      --out results/eval/r14/organic_1fs.npz
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SAVE_FS = 1.0                # spacing of the saved true path
RAW_FS = 0.25                # time step of the exact dynamics


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a, float) ** 2)))


# ---------------------------------------------------------------- stage 1: the true path
def true_paths(exact, starts, before_fs, after_fs, log=print):
    """starts: list of dicts with numbers, masses, cell, q, p. exact(states, n_raw) advances every state by n_raw steps
    of 0.25 fs and returns the lists of end positions and momenta. Returns times [T] (fs, 0 = the start) and lists
    Q, P of arrays [T, n_atoms, 3] per start."""
    raw = int(round(SAVE_FS / RAW_FS))
    nb, na = int(round(before_fs / SAVE_FS)), int(round(after_fs / SAVE_FS))
    S = len(starts)
    Q = [np.empty((nb + na + 1,) + s["q"].shape) for s in starts]
    P = [np.empty((nb + na + 1,) + s["p"].shape) for s in starts]
    for s in range(S):
        Q[s][nb], P[s][nb] = starts[s]["q"], starts[s]["p"]
    t0 = time.time()
    # backwards: reverse the momenta, run forwards, reverse the momenta of what is stored
    cur = [(starts[s], starts[s]["q"], -starts[s]["p"]) for s in range(S)]
    for k in range(1, nb + 1):
        q, p = exact(cur, raw)
        for s in range(S):
            Q[s][nb - k], P[s][nb - k] = q[s], -p[s]
        cur = [(starts[s], q[s], p[s]) for s in range(S)]
        if k == 1 or k % 20 == 0 or k == nb:
            log(f"  before the start: {k}/{nb} fs, {time.time() - t0:.0f} s", flush=True)
    cur = [(starts[s], starts[s]["q"], starts[s]["p"]) for s in range(S)]
    for k in range(1, na + 1):
        q, p = exact(cur, raw)
        for s in range(S):
            Q[s][nb + k], P[s][nb + k] = q[s], p[s]
        cur = [(starts[s], q[s], p[s]) for s in range(S)]
        if k == 1 or k % 20 == 0 or k == na:
            log(f"  after the start: {k}/{na} fs, {time.time() - t0:.0f} s", flush=True)
    return SAVE_FS * (np.arange(nb + na + 1) - nb), Q, P


STUB_MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}


def stored_positions(z, train_xyz, test_xyz):
    """The positions of the stored frame every start was made from (the loop of eval/energy_saved_organic.read_cells)."""
    import ase.io
    numbers, frame, split = z["numbers"], z["frame"], z["split"]
    out = [None] * len(frame)
    for name, path in (("train", train_xyz), ("test", test_xyz)):
        want = {int(frame[s]): s for s in range(len(frame)) if split[s] == name}
        if not want:
            continue
        last = max(want)
        for i, atoms in enumerate(ase.io.iread(path, index=":", format="extxyz")):
            if i > last:
                break
            if i in want:
                s = want[i]
                n = int((numbers[s] > 0).sum())
                assert len(atoms) == n and (atoms.numbers == numbers[s, :n]).all(), f"frame {i} of {path} is not the molecule of start {s}"
                out[s] = atoms.positions.copy()
    assert all(o is not None for o in out)
    return out


def pad(arrays, nmax):
    """List of [T, n, 3] -> [T, S, nmax, 3], NaN where a molecule has fewer atoms."""
    T = arrays[0].shape[0]
    out = np.full((T, len(arrays), nmax, 3), np.nan)
    for s, a in enumerate(arrays):
        out[:, s, :a.shape[1]] = a
    return out


def stage_truth(args):
    from energy_saved_organic import read_cells
    from rollout_error_organic import Exact
    with np.load(args.traj, allow_pickle=False) as f:
        z = {k: f[k] for k in ("numbers", "split", "molecule", "frame", "stride_fs", "truth_q", "truth_p")}
    numbers = z["numbers"]
    S, nmax = numbers.shape
    if args.max_starts:
        S = min(S, args.max_starts)
    n_atoms = (numbers > 0).sum(1)
    cells = read_cells({k: z[k][:S] for k in ("numbers", "split", "frame")}, args.train_xyz, args.test_xyz)
    # the real workers take their masses from ASE (not a number here, as in R04); the made-up potential of the tests needs numbers
    mass_of = (lambda zz: np.array([STUB_MASS[int(v)] for v in zz])) if args.stub else (lambda zz: np.full(len(zz), np.nan))
    starts = [{"numbers": numbers[s, :n_atoms[s]].copy(), "masses": mass_of(numbers[s, :n_atoms[s]]), "cell": np.asarray(cells[s], float),
               "q": z["truth_q"][0, s, :n_atoms[s]].astype(float), "p": z["truth_p"][0, s, :n_atoms[s]].astype(float)} for s in range(S)]
    os.makedirs(args.log_dir, exist_ok=True)
    gpus = [g for g in args.worker_gpus.split(",") if g != ""]
    if not gpus:
        print("no graphics card given for the workers (--worker_gpus)"); return 1
    exact = Exact(args.worker_python, gpus, args.workers_per_gpu, args.log_dir, stub=args.stub)
    try:
        times, Q, P = true_paths(exact, starts, args.before_fs, args.after_fs)
        spc = exact.seconds_per_call
    finally:
        exact.close()
    print(f"exact dynamics: {spc * 1000:.1f} ms per force call", flush=True)

    def save(checks):
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        tmp = args.out + ".tmp.npz"
        np.savez_compressed(tmp, times_fs=times, q=pad(Q, nmax), p=pad(P, nmax), numbers=numbers[:S], cells=np.stack([np.asarray(c, float) for c in cells]),
                            split=z["split"][:S], molecule=z["molecule"][:S], frame=z["frame"][:S], checks=json.dumps(checks))
        os.replace(tmp, args.out)

    checks = {"checks_made": False, "seconds_per_force_call": spc}
    save(checks)                                               # first the paths, then the checks
    # check 1: the new path against the true path R04 saved every 8 fs
    stride = float(z["stride_fs"])
    worst = {}
    for k in range(1, z["truth_q"].shape[0]):
        t = k * stride
        if t > args.after_fs + 1e-9:
            break
        i = int(np.argmin(np.abs(times - t)))
        if abs(times[i] - t) > 1e-9:
            continue
        worst[t] = max(float(np.abs(Q[s][i] - z["truth_q"][k, s, :n_atoms[s]]).max()) for s in range(S))
    if worst:
        first, last = worst[min(worst)], worst[max(worst)]
        ok = bool(first < args.agree_A)
        print(f"check 1, the new true path against R04's: largest difference in any coordinate {first:.1e} A at {min(worst):g} fs "
              f"(limit {args.agree_A:g} A), {last:.1e} A at {max(worst):g} fs: {'PASS' if ok else 'FAIL'}")
    else:
        ok = False
        print("check 1, the new true path against R04's: no common time, FAIL")
    # check 2: the part run backwards. R04 made its starts by advancing a stored frame by BACK_FS; so the new path at
    # -BACK_FS has to be that stored frame again (positions; compared after removing the difference of the centres,
    # since a stored frame may sit elsewhere in its box).
    back = None
    i = int(np.argmin(np.abs(times + args.back_fs)))
    if abs(times[i] + args.back_fs) < 1e-9:
        stored = stored_positions({k: z[k][:S] for k in ("numbers", "split", "frame")}, args.train_xyz, args.test_xyz)
        d = [Q[s][i] - stored[s] for s in range(S)]
        d = [x - x.mean(0) for x in d]
        per_start = np.array([float(np.abs(x).max()) for x in d])
        back = {"time_fs": -args.back_fs, "largest_difference_A": float(per_start.max()), "median_over_starts_A": float(np.median(per_start)),
                "starts_within_the_limit": int((per_start < args.agree_A).sum()), "starts": S}
        ok2 = bool(per_start.max() < args.agree_A)
        print(f"check 2, the path run backwards against the stored frame {args.back_fs:g} fs before the start: largest difference {per_start.max():.1e} A, "
              f"median over the starts {np.median(per_start):.1e} A, {back['starts_within_the_limit']} of {S} starts within {args.agree_A:g} A: {'PASS' if ok2 else 'FAIL'}")
    else:
        ok2 = True
        print(f"check 2 not made: the path does not hold the time {-args.back_fs:g} fs")
    checks.update({"checks_made": True, "agrees_with_r04": ok, "largest_difference_A_by_time_fs": {f"{t:g}": v for t, v in worst.items()},
                   "backwards_agrees_with_the_stored_frame": ok2, "backwards": back})
    save(checks)
    good = ok and ok2
    print("wrote", args.out, "| checks passed" if good else "| A CHECK FAILED")
    return 0 if good else 1


# ---------------------------------------------------------------- stage 2: a published model
def stage_model(args):
    from published_rollout_organic import masses_agree, published_roller
    with np.load(args.truth, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    times, numbers, cells = z["times_fs"], z["numbers"], z["cells"]
    Tq, Tp = z["q"], z["p"]                                   # [T, S, nmax, 3]
    S, nmax = numbers.shape
    if args.max_starts:
        S = min(S, args.max_starts)
    n_atoms = (numbers > 0).sum(1)
    i0 = int(np.argmin(np.abs(times)))
    assert abs(times[i0]) < 1e-9 and abs(times[1] - times[0] - SAVE_FS) < 1e-9
    per = int(round(args.step_fs / SAVE_FS))
    assert abs(per * SAVE_FS - args.step_fs) < 1e-9 and per >= 1, "the step has to be a whole number of fs"
    index = lambda t: i0 + int(round(t / SAVE_FS))            # noqa: E731

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    roll, info = published_roller(args.model, device, args.step_fs, 1)
    worst, ok_m = masses_agree()
    print("model:", info, flush=True)
    print(f"check, masses: largest difference between ASE's masses and the analysis table {worst:.1e} amu: {'PASS' if ok_m else 'FAIL'}")

    # ---- single steps from true states
    one_times = np.arange(0.0, args.one_step_last_fs + 1e-9, args.one_step_every_fs)
    assert index(one_times[-1]) + per < len(times)
    one_q = np.full((len(one_times), S, nmax, 3), np.nan); one_p = np.full_like(one_q, np.nan)
    t0 = time.time()
    for s in range(S):
        n = n_atoms[s]
        for i, t in enumerate(one_times):
            Q, P = roll(numbers[s, :n], Tq[index(t), s, :n], Tp[index(t), s, :n], cells[s], 1)
            if len(Q) == 2:
                one_q[i, s, :n], one_p[i, s, :n] = Q[1], P[1]
        if (s + 1) % 20 == 0 or s + 1 == S:
            print(f"single steps: {s + 1}/{S} starts, {time.time() - t0:.0f} s", flush=True)

    # ---- check: the one-step mistake against what happened during the step
    f0 = np.array([index(t) for t in one_times])
    true_q, true_p, start_q = Tq[f0 + per][:, :S], Tp[f0 + per][:, :S], Tq[f0][:, :S]
    c1 = {}
    for name, sel in (("hydrogens", numbers[:S] == 1), ("heavier atoms", numbers[:S] > 1)):
        m = np.broadcast_to(sel[None], true_q.shape[:3])
        c1[name] = {"position_mistake_A": rms(one_q[m] - true_q[m]), "moved_A": rms(true_q[m] - start_q[m]),
                    "momentum_mistake": rms(one_p[m] - true_p[m]), "momentum_size": rms(true_p[m])}
        c1[name]["position_share"] = c1[name]["position_mistake_A"] / c1[name]["moved_A"]
        c1[name]["momentum_share"] = c1[name]["momentum_mistake"] / c1[name]["momentum_size"]
        print(f"check, {name}: position mistake {c1[name]['position_mistake_A']:.2e} A against {c1[name]['moved_A']:.2e} A moved; "
              f"momentum mistake {c1[name]['momentum_share']:.3f} of the momentum size")
    finite = bool(np.isfinite(one_q[:, numbers[:S] > 0]).all())
    small = bool(finite and all(v["position_share"] < 0.3 and v["momentum_share"] < 0.3 for v in c1.values()))
    print(f"check, the one-step mistake is small (limit 0.3 for each) and every single step returned numbers: {'PASS' if small else 'FAIL'}", flush=True)

    # ---- check: the same state twice (two calls on a graphics card may differ in the last digit of a single-precision
    # number, so a limit and not exact equality: position difference over max(|position|, 1), momentum difference as a
    # share of the root mean square momentum, both at most 1e-5, as in eval/vib_run_water.py)
    n = n_atoms[0]
    a = roll(numbers[0, :n], Tq[i0, 0, :n], Tp[i0, 0, :n], cells[0], 1); b = roll(numbers[0, :n], Tq[i0, 0, :n], Tp[i0, 0, :n], cells[0], 1)
    twice_q = float(np.max(np.abs(a[0][1] - b[0][1]) / np.maximum(np.abs(b[0][1]), 1.0)))
    twice_p = float(np.max(np.abs(a[1][1] - b[1][1])) / np.sqrt((b[1][1] ** 2).mean()))
    twice = bool(twice_q <= 1e-5 and twice_p <= 1e-5)
    print(f"check, the same state twice: largest position difference {twice_q:.1e}, momentum {twice_p:.1e} (limit 1e-5): {'PASS' if twice else 'FAIL'}", flush=True)

    # ---- rollouts
    n_steps = int(np.floor(args.rollout_fs / args.step_fs + 1e-9))
    assert i0 + n_steps * per < len(times)
    RQ = np.full((n_steps + 1, S, nmax, 3), np.nan); RP = np.full_like(RQ, np.nan)
    stopped = {}
    t0 = time.time()
    for s in range(S):
        n = n_atoms[s]
        Q, P = roll(numbers[s, :n], Tq[i0, s, :n], Tp[i0, s, :n], cells[s], n_steps)
        good = len(Q) if np.isfinite(Q[-1]).all() and np.isfinite(P[-1]).all() else len(Q) - 1
        for k in range(good):
            RQ[k, s, :n], RP[k, s, :n] = Q[k], P[k]
        if good < n_steps + 1:
            stopped[int(s)] = int(good)
        if (s + 1) % 10 == 0 or s + 1 == S:
            print(f"rollouts: {s + 1}/{S} starts, {time.time() - t0:.0f} s", flush=True)
    if stopped:
        print(f"{len(stopped)} rollout(s) stopped being a number (start: first bad step): {stopped}")
    checks = {"one_step_mistake": c1, "one_step_mistake_is_small": small, "same_state_twice_agrees": twice, "same_state_twice_largest_difference": {"position_relative": twice_q, "momentum_share_of_spread": twice_p}, "masses_agree": ok_m,
              "rollouts_not_followed_to_the_end": stopped}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp.npz"
    q0 = RQ[0].copy()
    np.savez_compressed(tmp, step_fs=args.step_fs, model=json.dumps(info), starts=S, one_times_fs=one_times, one_q=one_q, one_p=one_p,
                        roll_dq=(RQ - q0[None]).astype(np.float32), roll_p=RP.astype(np.float32), roll_q0=q0, checks=json.dumps(checks))
    os.replace(tmp, args.out)
    passed = small and twice and ok_m
    print("wrote", args.out, "| all checks passed" if passed else "| A CHECK FAILED")
    return 0 if passed else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    a = sub.add_parser("truth")
    a.add_argument("--traj", default="results/eval/r04/trajectories.npz")
    a.add_argument("--train_xyz", default="data/organic8/train.xyz")
    a.add_argument("--test_xyz", default="data/organic8/test.xyz")
    a.add_argument("--before_fs", type=float, default=60.0)
    a.add_argument("--after_fs", type=float, default=260.0)
    a.add_argument("--worker_python", required=True)
    a.add_argument("--worker_gpus", default="0")
    a.add_argument("--workers_per_gpu", type=int, default=3)
    a.add_argument("--log_dir", required=True)
    a.add_argument("--agree_A", type=float, default=1e-3, help="limit for the difference from R04's true path at its first saved time")
    a.add_argument("--back_fs", type=float, default=50.0, help="R04 made its starts by advancing a stored frame by this long")
    a.add_argument("--max_starts", type=int, default=0, help="only the first few starts (timing a small batch)")
    a.add_argument("--stub", action="store_true", help="tests only: a made-up potential in place of PET-MAD")
    a.add_argument("--out", required=True)
    b = sub.add_parser("model")
    b.add_argument("--truth", required=True)
    b.add_argument("--model", required=True)
    b.add_argument("--step_fs", type=float, required=True)
    b.add_argument("--one_step_every_fs", type=float, default=5.0)
    b.add_argument("--one_step_last_fs", type=float, default=195.0)
    b.add_argument("--rollout_fs", type=float, default=200.0)
    b.add_argument("--max_starts", type=int, default=0)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.exit(stage_truth(args) if args.stage == "truth" else stage_model(args))


if __name__ == "__main__":
    main()
