"""
R01: how does error build up when a water FlashMD model is fed its own output? Short rollouts,
no corrections of any kind, every curve compared with exact dynamics from the same start.
See experiments/R01/card.md.

Notation: G is 16 fs of exact dynamics (q-TIP4P/f, velocity Verlet, 0.25 fs: eval/qtip4pf_ase.py).
F is one step of the model (eval/rollout_water.batched_step, default path: no rotation, no
momentum constraint, no energy correction, no thermostat). x0 is a stored frame of a test run.

Curves, all started from the same x0 and all compared with the truth at the same step:
  truth      x[k+1] = G(x[k])
  model      m[k+1] = F(m[k])                        the rollout
  one        o[1] = F(x0), then o[k+1] = G(o[k])     the model's first mistake only, carried on by
                                                     exact dynamics: how one real mistake grows
  half       h[1] = x[1] + (F(x0) - x[1]) / 2, then h[k+1] = G(h[k])
                                                     the same mistake at half its size
  flip       c[k+1] = G(c[k]) + s * (F(c[k]) - G(c[k])), s = +1 or -1 at random
                                                     the model's real mistake at every step (its
                                                     real size, at the state it is made in), with
                                                     its direction reversed at random. One sign
                                                     per start and step, the same for all atoms.
  same-sign  the flip rule with s = +1 always. This is the model rollout written another way and
             must reproduce it (check 2).

The window: the largest step up to which twice the error of "half" stays within 10% of the
error of "one", for positions and momenta of both elements. Inside it, errors are proportional to
the size of the mistake, so the comparison does not depend on that size.

Error of a curve at a step, per element: root mean square over atoms and starts of the distance
between the curve's position and the true position (A), also as a share of the root mean square
distance the true atoms have moved since the start; the same for momenta, as a share of the root
mean square true momentum. Uncertainty: resampling of the test runs (not of the starts: the starts
of one run are not independent).

Checks, printed with PASS or FAIL; the summary is written either way with the verdicts:
  1. the truth after one step matches the stored frame 16 fs later (limits of
     eval/qtip4pf_ase.check_against_ipi: position within 2 rounding steps of the stored file,
     momentum within 1% of the momentum spread);
  2. "same-sign" stays on the model rollout: at every step its distance from the model rollout is
     below 1% of the model's own error at that step (positions and momenta);
  3. the first step of "flip" has the same error size as the first step of the model (a reversed
     mistake has the same length): the mean squared errors agree within 1e-3 relative (the model
     is evaluated in different batches for the two, which changes its float32 rounding).

  python eval/rollout_error_water.py results/runs/flashmd_water16_scratch/model.pt configs/flashmd_water16_scratch.yaml \
      --out_dir results/eval/r01
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.qtip4pf_ase import QTIP4PF, config_masses, exact_dynamics, read_run, stored_quantum  # noqa: E402

STRIDE_FS = 16.0
RAW_PER_STEP = 64            # 16 fs / 0.25 fs
RAW_FS = 0.25
_calc = None


def _init():
    global _calc
    from multiprocessing.util import Finalize
    _calc = QTIP4PF()
    Finalize(None, _calc.close, exitpriority=10)   # stop the driver and remove its socket when the worker exits


def _exact(job):
    numbers, cell, masses, q, p = job
    return exact_dynamics(_calc, numbers, q, p, cell, masses, RAW_PER_STEP)


def G(pool, numbers, cell, masses, Q, P):
    """16 fs of exact dynamics for each state. Q, P: (S, N, 3)."""
    out = pool.map(_exact, [(numbers, cell, masses, Q[i], P[i]) for i in range(len(Q))], chunksize=2)
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def make_F(model, numbers, cell, masses, device, chunk=28):
    from eval.rollout_water import batched_step

    def F(Q, P):
        qs, ps = [], []
        for i in range(0, len(Q), chunk):
            q1, p1 = batched_step(model, numbers, Q[i:i + chunk], P[i:i + chunk], cell, masses, device)
            qs.append(q1); ps.append(p1)
        return np.concatenate(qs), np.concatenate(ps)
    return F


def sq_err(y, x, numbers):
    """Mean over the atoms of each element of the squared distance |y - x|^2. y, x: (S, N, 3). Returns (S, 2): H, O."""
    d2 = ((y - x) ** 2).sum(-1)
    return np.stack([d2[:, numbers == 1].mean(1), d2[:, numbers == 8].mean(1)], 1)


def summarise(E, scale, run_of, n_boot, rng):
    """E: {curve: (K+1, C, S, 2)} squared errors (C copies, S starts, 2 elements); scale: (K+1, S, 2) squared scale.
    Returns root mean square error as a share of the root mean square scale, per step and element,
    with a 68% interval from resampling runs."""
    runs = np.unique(run_of)
    by_run = [np.where(run_of == r)[0] for r in runs]
    picks = [np.concatenate([by_run[j] for j in rng.integers(0, len(runs), len(runs))]) for _ in range(n_boot)]
    out = {}
    for name, e in E.items():
        val = np.sqrt(e.mean((1, 2)) / scale.mean(1))                       # (K+1, 2)
        boot = np.stack([np.sqrt(e[:, :, pk].mean((1, 2)) / scale[:, pk].mean(1)) for pk in picks])
        out[name] = {"value": val, "low": np.percentile(boot, 16, 0), "high": np.percentile(boot, 84, 0),
                     "absolute": np.sqrt(e.mean((1, 2)))}
    return out, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("config")
    ap.add_argument("--runs_root", default="/storage3/lauren/data/water")
    ap.add_argument("--manifest", default="data/water/pairs/16fs/manifest.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_steps", type=int, default=32, help="16 fs steps per rollout (32 = 512 fs)")
    ap.add_argument("--starts_fs", default="0,500,1000,1500", help="start times within each stored run (fs)")
    ap.add_argument("--n_signs", type=int, default=4, help="independent random sign sequences per start for the flip curve")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    import shutil
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    pool = Pool(args.workers, initializer=_init)       # before torch is imported: the workers never see the graphics card

    import torch
    from eval.eval_onestep import load_flashmd
    from eval.rollout_water import check_order
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_flashmd(args.model, STRIDE_FS, device)
    masses_z = config_masses(args.config)
    run_names = json.load(open(args.manifest))["split"]["runs"][args.split]
    starts = [int(round(float(s) / RAW_FS)) for s in args.starts_fs.split(",")]

    X0q, X0p, stored_q, stored_p, run_of, start_of = [], [], [], [], [], []
    numbers = cell = None
    for b, name in enumerate(run_names):
        r = read_run(os.path.join(args.runs_root, name))
        if numbers is None:
            numbers, cell = r["numbers"], r["cell"]
            check_order(numbers)
        assert (r["numbers"] == numbers).all() and np.allclose(r["cell"], cell)
        for i in starts:
            assert i + RAW_PER_STEP < len(r["q"]), f"start {i} leaves no stored frame 16 fs later in {name}"
            X0q.append(r["q"][i].copy()); X0p.append(r["p"][i].copy())
            stored_q.append(r["q"][i + RAW_PER_STEP].copy()); stored_p.append(r["p"][i + RAW_PER_STEP].copy())
            run_of.append(b); start_of.append(i * RAW_FS)
        del r
    X0q, X0p = np.stack(X0q), np.stack(X0p)
    stored_q, stored_p = np.stack(stored_q), np.stack(stored_p)
    run_of = np.array(run_of)
    masses = np.array([masses_z[int(z)] for z in numbers])
    S, K, C = len(X0q), args.n_steps, args.n_signs
    F = make_F(model, numbers, cell, masses, device)
    g = lambda Q, P: G(pool, numbers, cell, masses, Q, P)  # noqa: E731
    rng = np.random.default_rng(args.seed)
    print(f"{S} starts from {len(run_names)} {args.split} runs, {K} steps of {STRIDE_FS} fs, {C} sign sequences per start", flush=True)

    # trajectories: (K+1, S, N, 3); flip: (K+1, C*S, N, 3) with copy c of start s at index c*S + s
    shape = (K + 1,) + X0q.shape
    xq, xp = np.empty(shape), np.empty(shape)
    mq, mp = np.empty(shape), np.empty(shape)
    oq, op = np.full(shape, np.nan), np.full(shape, np.nan)
    hq, hp = np.full(shape, np.nan), np.full(shape, np.nan)
    sq, sp = np.empty(shape), np.empty(shape)                        # same-sign
    cq, cp = np.empty((K + 1, C * S) + X0q.shape[1:]), np.empty((K + 1, C * S) + X0q.shape[1:])
    for a_q, a_p in ((xq, xp), (mq, mp), (sq, sp)):
        a_q[0], a_p[0] = X0q, X0p
    cq[0], cp[0] = np.tile(X0q, (C, 1, 1)), np.tile(X0p, (C, 1, 1))
    signs = rng.choice([-1.0, 1.0], size=(K, C * S))
    t0 = time.time()
    for k in range(K):
        xq[k + 1], xp[k + 1] = g(xq[k], xp[k])
        mq[k + 1], mp[k + 1] = F(mq[k], mp[k])
        if k == 0:
            oq[1], op[1] = mq[1], mp[1]
            hq[1], hp[1] = xq[1] + 0.5 * (mq[1] - xq[1]), xp[1] + 0.5 * (mp[1] - xp[1])
        else:
            oq[k + 1], op[k + 1] = g(oq[k], op[k])
            hq[k + 1], hp[k + 1] = g(hq[k], hp[k])
        # flip (C copies) and same-sign, in one exact batch and one model batch
        Q = np.concatenate([cq[k], sq[k]]); P = np.concatenate([cp[k], sp[k]])
        gq, gp = g(Q, P)
        fq, fp = F(Q, P)
        s = np.concatenate([signs[k], np.ones(S)])[:, None, None]
        nq, npm = gq + s * (fq - gq), gp + s * (fp - gp)
        cq[k + 1], cp[k + 1] = nq[:C * S], npm[:C * S]
        sq[k + 1], sp[k + 1] = nq[C * S:], npm[C * S:]
        print(f"step {k + 1}/{K} done, {time.time() - t0:.0f} s", flush=True)
    pool.close(); pool.join()

    # squared errors against the truth: {curve: (K+1, copies, S, 2)}
    def errs(yq, yp, copies=1):
        eq = np.stack([np.stack([sq_err(yq[k][c * S:(c + 1) * S], xq[k], numbers) for c in range(copies)]) for k in range(K + 1)])
        ep = np.stack([np.stack([sq_err(yp[k][c * S:(c + 1) * S], xp[k], numbers) for c in range(copies)]) for k in range(K + 1)])
        return eq, ep
    Eq, Ep = {}, {}
    for name, (yq, yp, copies) in {"model": (mq, mp, 1), "one": (oq, op, 1), "half": (hq, hp, 1),
                                   "flip": (cq, cp, C), "same-sign": (sq, sp, 1)}.items():
        Eq[name], Ep[name] = errs(yq, yp, copies)
    moved = np.stack([sq_err(xq[k], xq[0], numbers) for k in range(K + 1)])                # (K+1, S, 2)
    psize = np.stack([sq_err(xp[k], np.zeros_like(xp[k]), numbers) for k in range(K + 1)])
    Sq, picks = summarise(Eq, moved, run_of, args.n_boot, np.random.default_rng([args.seed, 1]))
    Sp, _ = summarise(Ep, psize, run_of, args.n_boot, np.random.default_rng([args.seed, 1]))

    # check 1: truth after one step against the stored frame
    rms = lambda d: float(np.sqrt((d ** 2).mean()))  # noqa: E731
    w_q = max(rms(xq[1][i] - stored_q[i]) / (2 * np.sqrt((stored_quantum(stored_q[i]) ** 2).mean())) for i in range(S))
    w_p = max(rms(xp[1][i] - stored_p[i]) / rms(stored_p[i]) for i in range(S))
    ok1 = bool(w_q <= 1.0 and w_p <= 1e-2)
    print(f"check 1, truth at 16 fs against the stored frame: largest position difference {w_q:.2f} of its limit, "
          f"largest momentum difference {w_p:.2e} of the momentum spread (limit 1e-2): {'PASS' if ok1 else 'FAIL'}")
    # check 2: same-sign stays on the model rollout
    dq = np.stack([sq_err(sq[k], mq[k], numbers) for k in range(1, K + 1)]).mean(1)       # (K, 2)
    dp = np.stack([sq_err(sp[k], mp[k], numbers) for k in range(1, K + 1)]).mean(1)
    rel_q = float(np.sqrt(dq / Eq["model"][1:].mean((1, 2))).max()); rel_p = float(np.sqrt(dp / Ep["model"][1:].mean((1, 2))).max())
    ok2 = bool(rel_q <= 1e-2 and rel_p <= 1e-2)
    print(f"check 2, same-sign against the model rollout: largest distance {rel_q:.2e} (positions) and {rel_p:.2e} (momenta) "
          f"of the model's own error at that step (limit 1e-2): {'PASS' if ok2 else 'FAIL'}")
    # check 3: first step of flip has the model's error size
    r3 = max(float(np.abs(Eq["flip"][1].mean((0, 1)) / Eq["model"][1].mean((0, 1)) - 1).max()),
             float(np.abs(Ep["flip"][1].mean((0, 1)) / Ep["model"][1].mean((0, 1)) - 1).max()))
    ok3 = bool(r3 <= 1e-3)
    print(f"check 3, first step of flip against first step of the model: largest relative difference in mean squared error {r3:.1e} "
          f"(limit 1e-3): {'PASS' if ok3 else 'FAIL'}")

    # the window: twice the error of "half" within 10% of the error of "one", positions and momenta, both elements
    ratio = np.stack([2 * Sq["half"]["absolute"][1:] / Sq["one"]["absolute"][1:],
                      2 * Sp["half"]["absolute"][1:] / Sp["one"]["absolute"][1:]], 1)   # (K, 2 kinds, 2 elements), steps 1..K
    inside = (np.abs(ratio - 1) <= 0.10).all((1, 2))
    window = int(K if inside.all() else np.argmin(inside))          # number of leading steps inside (step 1 is exactly 1)
    print(f"window: proportional up to step {window} ({window * STRIDE_FS:.0f} fs)" + ("" if window < K else " (the whole rollout; the true end is later)"))

    def build_up(Sx, Ex, scale, k):
        """model error / flip error at step k, per element, with a 68% interval from the same resamples."""
        val = Sx["model"]["absolute"][k] / Sx["flip"]["absolute"][k]
        boot = np.stack([np.sqrt(Ex["model"][k][:, pk].mean((0, 1)) / Ex["flip"][k][:, pk].mean((0, 1))) for pk in picks])
        return [{"element": el, "ratio": float(val[j]), "low": float(np.percentile(boot[:, j], 16)), "high": float(np.percentile(boot[:, j], 84))}
                for j, el in enumerate(("H", "O"))]

    kw = max(window, 1)
    lst = lambda a: [[float(v) for v in row] for row in a]  # noqa: E731
    summary = {
        "model": args.model, "split": args.split, "starts": S, "runs": len(run_names), "steps": K, "stride_fs": STRIDE_FS,
        "sign_sequences_per_start": C, "elements": ["H", "O"], "time_fs": [k * STRIDE_FS for k in range(K + 1)],
        "checks": {"truth_matches_stored_frame": ok1, "same_sign_reproduces_model": ok2, "flip_first_step_size": ok3},
        "window_steps": window, "window_fs": window * STRIDE_FS, "window_is_whole_rollout": bool(window >= K),
        "half_times_two_over_one": {"position": lst(ratio[:, 0]), "momentum": lst(ratio[:, 1])},
        "true_distance_moved_A": lst(np.sqrt(moved.mean(1))), "true_momentum_size": lst(np.sqrt(psize.mean(1))),
        "position_error_share_of_distance_moved": {n: {k2: lst(v) for k2, v in d.items()} for n, d in Sq.items()},
        "momentum_error_share_of_momentum_size": {n: {k2: lst(v) for k2, v in d.items()} for n, d in Sp.items()},
        "three_numbers": {
            "one_step_error": {"position_share": lst(Sq["model"]["value"][1:2])[0], "position_A": lst(Sq["model"]["absolute"][1:2])[0],
                               "momentum_share": lst(Sp["model"]["value"][1:2])[0]},
            "error_at_end_of_window": {"step": kw, "position_share": lst(Sq["model"]["value"][kw:kw + 1])[0],
                                       "position_A": lst(Sq["model"]["absolute"][kw:kw + 1])[0],
                                       "momentum_share": lst(Sp["model"]["value"][kw:kw + 1])[0]},
            "build_up_ratio_model_over_flip_at_end_of_window": {"position": build_up(Sq, Eq, moved, kw), "momentum": build_up(Sp, Ep, psize, kw)},
        },
        "build_up_ratio_by_step": {"position": [build_up(Sq, Eq, moved, k) for k in range(1, K + 1)],
                                   "momentum": [build_up(Sp, Ep, psize, k) for k in range(1, K + 1)]},
    }
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)
    f32 = lambda a: a.astype(np.float32)  # noqa: E731
    np.savez_compressed(
        os.path.join(args.out_dir, "trajectories.npz"), truth_q=xq, truth_p=xp,
        model_dq=f32(mq - xq), model_dp=f32(mp - xp), one_dq=f32(oq - xq), one_dp=f32(op - xp),
        half_dq=f32(hq - xq), half_dp=f32(hp - xp),
        flip_dq=f32(cq - np.tile(xq, (1, C, 1, 1))), flip_dp=f32(cp - np.tile(xp, (1, C, 1, 1))), signs=signs,
        numbers=numbers, cell=cell, masses=masses, run_of=run_of, start_fs=np.array(start_of), runs=np.array(run_names),
        stride_fs=STRIDE_FS, model=args.model)
    t = summary["three_numbers"]
    print(f"one-step error (H, O): position {t['one_step_error']['position_A']} A = {t['one_step_error']['position_share']} of the distance moved; "
          f"momentum {t['one_step_error']['momentum_share']} of the momentum size")
    print(f"at the end of the window (step {kw}): position share {t['error_at_end_of_window']['position_share']}, momentum share {t['error_at_end_of_window']['momentum_share']}")
    print(f"build-up ratio, model over flip, at step {kw}: {json.dumps(t['build_up_ratio_model_over_flip_at_end_of_window'])}")
    print(f"written {args.out_dir}/summary.json and trajectories.npz; {time.time() - t0:.0f} s")
    sys.exit(0 if ok1 and ok2 and ok3 else 1)


if __name__ == "__main__":
    main()
