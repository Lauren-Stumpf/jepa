"""
R14, water: what a water FlashMD model does to the fast vibrations. See experiments/R14/card.md.

This script only RUNS THE MODEL and saves what it produced. It needs a graphics card and the
training environment (env_train.sh). The truth is not computed here: the water runs are stored
every 0.25 fs, so the true state at any time is read from them by eval/vib_analyse_water.py.

For one model (step length 1, 4 or 16 fs) and the 28 water test runs (the same liquid as training;
runs never used in training) it saves:

  single steps   the model's output after ONE step from the true stored state at the times
                 0, 37, 74, ... fs of every test run. Bonds have cycle times spread around 9.3 fs and
                 are at different places in their cycle at any one time, so all places in the cycle
                 are covered. (37 fs is close to 4 cycles of 9.25 fs: one bond with exactly that
                 cycle time would be caught at the same place every time; the averages over all bonds
                 are not affected.)
  rollouts       from the true stored state at 100, 600, 1100 and 1600 fs of every test run
                 (112 starts), the model fed its own output for about 200 fs, every step saved.
                 (R02 started at 0, 500, 1000 and 1500 fs; here every start is moved 100 fs later,
                 because the analysis needs the true path on both sides of every time it looks at.)

No correction of any kind: no rotation, no momentum fix, no energy rescaling, no thermostat (as R01
to R11). A rollout whose state stops being a number is not stepped further (later entries are NaN).

The 1 fs model was trained to predict the CHANGE of each momentum (config:
predict_momenta_as_difference: true), the 4 and 16 fs models the momentum itself. The model's raw
output is turned into a momentum accordingly, exactly as eval/eval_onestep._metatrain_one_step does.

Checks (printed, saved in the file; the exit code is 1 if one fails):
  1. the batched step used here gives the same next state as eval_onestep._metatrain_one_step (the
     function that was checked against the stored training pairs) on 6 true states;
  2. after one step from a true state the model is much closer to the true next state than the
     state moved during the step, for hydrogens and oxygens separately, positions and momenta
     (a wrong unit, mass or momentum convention would make the two about equal);
  3. the same state stepped twice gives the same result, by the measure and limit of check 1 (two
     calls on a graphics card may differ in the last digit of a single-precision number).

  python eval/vib_run_water.py results/runs/flashmd_water1_scratch/model.pt configs/flashmd_water1_scratch.yaml \
      --step_fs 1 --out results/eval/r14/water_1fs.npz
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DT_FS = 0.25                 # spacing of the stored runs
N_FRAMES = 8001              # frames of a stored run (2000 fs)


def frame_of(t_fs):
    """Index of the stored frame at time t_fs (must be a multiple of 0.25 fs)."""
    f = t_fs / DT_FS
    assert abs(f - round(f)) < 1e-9, f"{t_fs} fs is not a multiple of {DT_FS} fs"
    return int(round(f))


def _read(run_dir):
    from eval.qtip4pf_ase import read_run
    r = read_run(run_dir)
    assert r["q"].shape[0] == N_FRAMES, f"{run_dir}: {r['q'].shape[0]} frames, expected {N_FRAMES}"
    return r["q"], r["p"], r["numbers"], r["cell"]


def load_runs(run_dirs, workers):
    """The stored test runs. Returns q, p [R, 8001, N, 3] (Angstrom; ASE momentum units), numbers [N], cell [3]."""
    with Pool(min(workers, len(run_dirs))) as pool:
        out = pool.map(_read, run_dirs)
    numbers, cell = out[0][2], out[0][3]
    assert all((o[2] == numbers).all() and np.allclose(o[3], cell) for o in out), "runs differ in atoms or box"
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out]), numbers, cell


def test_run_dirs(manifest, runs_root):
    names = json.load(open(manifest))["split"]["runs"]["test"]
    return names, [os.path.join(runs_root, n) for n in names]


def agreement(q_a, p_a, q_b, p_b):
    """How far two results for the same step are apart: the largest position difference over max(|position|, 1)
    (so relative for large coordinates, absolute in A for small ones), and the largest momentum difference as a
    share of the root mean square momentum. A value that is not a number comes out as not a number."""
    dq = np.abs(q_a - q_b) / np.maximum(np.abs(q_b), 1.0)
    dp = np.abs(p_a - p_b) / np.sqrt((p_b ** 2).mean())
    return float(np.max(dq)), float(np.max(dp))


def momentum_from_output(p_in, p_abs, masses, difference):
    """rollout_water._model_step returns (model output) * sqrt(m) as the next momentum, which is right for
    a model that predicts the momentum itself. For a model that predicts the change of the momentum
    the target was p0 + (p1 - p0) / sqrt(m), so p1 = p0 + (output - p0) * sqrt(m)."""
    if not difference:
        return p_abs
    sm = np.sqrt(masses)[None, :, None]
    return p_in + (p_abs / sm - p_in) * sm


def make_step(model, numbers, cell, masses, device, difference):
    from eval.rollout_water import _model_step
    boxes_of = lambda n: [np.diag(cell)] * n                         # noqa: E731

    def step(q, p):
        """q, p [B, N, 3] -> the model's next q, p. No correction of any kind."""
        q1, p_abs = _model_step(model, numbers, q, p, boxes_of(q.shape[0]), masses, device)
        return q1, momentum_from_output(p, p_abs, masses, difference)
    return step


def rollout(step, q0, p0, n_steps, batch, log=print):
    """Feed the model its own output. q0, p0 [S, N, 3]. Returns Q, P [n_steps + 1, S, N, 3]; a start whose state
    stops being a number is not stepped further and is NaN from then on."""
    S = q0.shape[0]
    Q = np.full((n_steps + 1,) + q0.shape, np.nan); P = np.full((n_steps + 1,) + p0.shape, np.nan)
    Q[0], P[0] = q0, p0
    alive = np.ones(S, bool)
    t0 = time.time()
    for k in range(n_steps):
        idx = np.where(alive)[0]
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            q1, p1 = step(Q[k, j], P[k, j])
            good = np.isfinite(q1).all((1, 2)) & np.isfinite(p1).all((1, 2))
            Q[k + 1, j[good]], P[k + 1, j[good]] = q1[good], p1[good]
            alive[j[~good]] = False
        if k == 0 or (k + 1) % 25 == 0 or k + 1 == n_steps:
            log(f"  rollout step {k + 1}/{n_steps}, {int(alive.sum())}/{S} starts followed, {time.time() - t0:.0f} s")
    return Q, P


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a, float) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("config")
    ap.add_argument("--step_fs", type=float, required=True)
    ap.add_argument("--runs_root", default="/storage3/lauren/data/water")
    ap.add_argument("--manifest", default="data/water/pairs/16fs/manifest.json", help="only its list of test runs is used")
    ap.add_argument("--one_step_every_fs", type=float, default=37.0)
    ap.add_argument("--one_step_last_fs", type=float, default=1739.0)
    ap.add_argument("--rollout_starts_fs", default="100,600,1100,1600",
                    help="not 0: the analysis needs the true path on both sides of every time it looks at")
    ap.add_argument("--rollout_fs", type=float, default=200.0)
    ap.add_argument("--batch", type=int, default=28)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--max_runs", type=int, default=0, help="use only the first few test runs (timing a small batch)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # The stored runs are read first, by worker processes, BEFORE torch is imported and the model is put on the
    # graphics card: the workers never see the graphics card (the rule of eval/rollout_error_water.py).
    names, dirs = test_run_dirs(args.manifest, args.runs_root)
    if args.max_runs:
        names, dirs = names[:args.max_runs], dirs[:args.max_runs]
    t0 = time.time()
    Q, P, numbers, cell = load_runs(dirs, args.workers)
    R, _, N, _ = Q.shape
    print(f"read {R} test runs ({N} atoms, box {cell[0]:.3f} A) in {time.time() - t0:.0f} s", flush=True)

    import ase
    import torch  # noqa: F401
    import yaml
    from eval.eval_onestep import _metatrain_one_step, load_flashmd
    from eval.qtip4pf_ase import config_masses

    cfg = yaml.safe_load(open(args.config))
    difference = bool(cfg["architecture"]["model"]["predict_momenta_as_difference"])
    assert abs(float(cfg["architecture"]["training"]["timestep"]) - args.step_fs) < 1e-9, "the config is for another step length"
    masses_z = config_masses(args.config)
    masses = np.array([masses_z[int(z)] for z in numbers])
    model = load_flashmd(args.model, args.step_fs, args.device)
    model_dt = float(model.module.timestep)
    assert abs(model_dt - args.step_fs) < 1e-6, f"the model steps {model_dt} fs, not {args.step_fs} fs"
    print(f"model {args.model}: step {model_dt:g} fs, predicts the {'change of the momentum' if difference else 'momentum itself'}", flush=True)
    step = make_step(model, numbers, cell, masses, args.device, difference)
    per_step = frame_of(args.step_fs)
    is_h = numbers == 1
    checks = {}

    # ---- check 1: the batched step against the single-system function that was checked on the stored pairs
    diff_q, diff_p = [], []
    for r, f in [(0, 0), (0, 4000), (R // 2, 148), (R // 2, 6000), (R - 1, 2000), (R - 1, 7000)]:
        a = ase.Atoms(numbers=numbers, positions=Q[r, f], cell=np.diag(cell), pbc=True)
        a.set_momenta(P[r, f], apply_constraint=False)
        q_ref, p_ref = _metatrain_one_step(a, model, args.step_fs, args.device, True, difference, masses_z)
        q_b, p_b = step(Q[r, f][None], P[r, f][None])
        dq_, dp_ = agreement(q_b[0], p_b[0], q_ref, p_ref)
        diff_q.append(dq_); diff_p.append(dp_)
    worst_q, worst_p = float(np.max(diff_q)), float(np.max(diff_p))          # np.max keeps a value that is not a number, wherever it stands
    checks["batched_step_agrees"] = bool(worst_q <= 1e-5 and worst_p <= 1e-5)
    checks["batched_step_largest_difference"] = {"position_relative": worst_q, "momentum_share_of_spread": worst_p}
    print(f"check 1, batched step against eval_onestep: largest position difference {worst_q:.1e}, momentum {worst_p:.1e} "
          f"(limit 1e-5): {'PASS' if checks['batched_step_agrees'] else 'FAIL'}", flush=True)

    # ---- single steps from true states
    times = np.arange(0.0, args.one_step_last_fs + 1e-9, args.one_step_every_fs)
    assert frame_of(times[-1]) + per_step < N_FRAMES
    one_q = np.empty((len(times), R, N, 3)); one_p = np.empty((len(times), R, N, 3))
    t0 = time.time()
    for i, t in enumerate(times):
        f = frame_of(t)
        for b in range(0, R, args.batch):
            one_q[i, b:b + args.batch], one_p[i, b:b + args.batch] = step(Q[b:b + args.batch, f], P[b:b + args.batch, f])
    print(f"single steps: {len(times)} times x {R} runs in {time.time() - t0:.0f} s", flush=True)

    # ---- check 2: the one-step mistake is small against what happened during the step
    f0 = np.array([frame_of(t) for t in times])
    true_q, true_p = np.swapaxes(Q[:, f0 + per_step], 0, 1), np.swapaxes(P[:, f0 + per_step], 0, 1)        # [times, R, N, 3]
    start_q = np.swapaxes(Q[:, f0], 0, 1)
    c2 = {}
    for name, sel in (("hydrogen", is_h), ("oxygen", ~is_h)):
        c2[name] = {"position_mistake_A": rms(one_q[:, :, sel] - true_q[:, :, sel]), "moved_A": rms(true_q[:, :, sel] - start_q[:, :, sel]),
                    "momentum_mistake": rms(one_p[:, :, sel] - true_p[:, :, sel]), "momentum_size": rms(true_p[:, :, sel])}
        c2[name]["position_share"] = c2[name]["position_mistake_A"] / c2[name]["moved_A"]
        c2[name]["momentum_share"] = c2[name]["momentum_mistake"] / c2[name]["momentum_size"]
    checks["one_step_mistake"] = c2
    checks["one_step_mistake_is_small"] = bool(all(v["position_share"] < 0.3 and v["momentum_share"] < 0.3 for v in c2.values()))
    for name, v in c2.items():
        print(f"check 2, {name}: position mistake {v['position_mistake_A']:.2e} A against {v['moved_A']:.2e} A moved; "
              f"momentum mistake {v['momentum_share']:.3f} of the momentum size")
    print(f"check 2 (limit 0.3 for each): {'PASS' if checks['one_step_mistake_is_small'] else 'FAIL'}", flush=True)

    # ---- check 3: the same state twice
    # Two calls on a graphics card may differ in the last digit of a single-precision number, which is 1.9e-6 A for a
    # position of 17.8 A (the stored positions are not wrapped into the box). So the measure and the limit of check 1
    # are used: the position difference over max(|position|, 1), the momentum difference as a share of the spread.
    qa, pa = step(Q[:2, 0], P[:2, 0]); qb, pb = step(Q[:2, 0], P[:2, 0])
    twice_q, twice_p = agreement(qa, pa, qb, pb)
    checks["same_state_twice_largest_difference"] = {"position_relative": twice_q, "momentum_share_of_spread": twice_p}
    checks["same_state_twice_agrees"] = bool(twice_q <= 1e-5 and twice_p <= 1e-5)
    print(f"check 3, the same state twice: largest position difference {twice_q:.1e}, momentum {twice_p:.1e} "
          f"(limit 1e-5): {'PASS' if checks['same_state_twice_agrees'] else 'FAIL'}", flush=True)

    # ---- rollouts
    starts_fs = [float(s) for s in args.rollout_starts_fs.split(",")]
    n_steps = int(np.floor(args.rollout_fs / args.step_fs + 1e-9))
    assert all(frame_of(s) + n_steps * per_step < N_FRAMES for s in starts_fs), "a rollout would run past the end of the stored run"
    run_of = np.repeat(np.arange(R), len(starts_fs)); start_of = np.tile(starts_fs, R)
    q0 = np.stack([Q[r, frame_of(s)] for r, s in zip(run_of, start_of)]); p0 = np.stack([P[r, frame_of(s)] for r, s in zip(run_of, start_of)])
    print(f"rollouts: {len(run_of)} starts, {n_steps} steps of {args.step_fs:g} fs ({n_steps * args.step_fs:g} fs)", flush=True)
    RQ, RP = rollout(step, q0, p0, n_steps, args.batch)
    stopped = {int(s): int(np.where(~np.isfinite(RQ[:, s]).all((1, 2)))[0][0]) for s in range(len(run_of)) if not np.isfinite(RQ[:, s]).all()}
    checks["rollouts_not_followed_to_the_end"] = stopped
    if stopped:
        print(f"{len(stopped)} rollout(s) stopped being a number (start: first bad step): {stopped}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp.npz"
    np.savez_compressed(
        tmp, step_fs=args.step_fs, momentum_as_difference=difference, model=os.path.abspath(args.model), runs=np.array(names),
        numbers=numbers, cell=cell, masses=masses,
        one_times_fs=times, one_q=one_q, one_p=one_p,
        roll_run=run_of, roll_start_fs=start_of, roll_dq=(RQ - q0[None]).astype(np.float32), roll_p=RP.astype(np.float32), roll_q0=q0,
        checks=json.dumps(checks))
    os.replace(tmp, args.out)
    passed = checks["batched_step_agrees"] and checks["one_step_mistake_is_small"] and checks["same_state_twice_agrees"]
    print("wrote", args.out, "| all checks passed" if passed else "| A CHECK FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
