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
  flip-half, same-sign-half
             the two rules above with every mistake halved: s = +1/2 or -1/2, and s = +1/2.
  random, random-half (only with --random_direction; experiments/R02/card.md)
             r[k+1] = G(r[k]) + T(F(r[k]) - G(r[k])), where T turns the mistake of every atom
             separately to a new, uniformly random direction and keeps its length. A new turn for
             every atom, start, copy and step; one atom's position mistake and momentum mistake get
             the same turn. Compared with flip, this also removes the pattern of the mistake: which
             atoms are wrong together, and which way a mistake points relative to its molecule.
             "random-half" is the same with every mistake halved (the same turns).

The window: the largest step up to which twice the error of "half" stays within 10% of the
error of "one", for positions and momenta of both elements. Inside it, errors are proportional to
the size of the mistake, so the comparison does not depend on that size.
The reading step: the window tests one mistake. The model and the flip curve make a mistake at
every step and reach larger errors than that. So two more curves repeat "same-sign" and "flip"
with every mistake halved (the same random signs), and the build-up ratio is computed at both
sizes. The numbers are read at the last step inside the window up to which the two ratios differ
by at most 0.05 (positions and momenta, both elements): there the ratio does not depend on the
size of the mistakes.
Also saved: the size of the model's mistake F - G at every step, along the flip chain and along
the model's own chain, so that a build-up ratio different from 1 can be separated into "direction"
and "the mistakes on the two chains were not the same size".

Error of a curve at a step, per element: root mean square over atoms and starts of the distance
between the curve's position and the true position (A), also as a share of the root mean square
distance the true atoms have moved since the start; the same for momenta, as a share of the root
mean square true momentum. Uncertainty: resampling of the test runs (not of the starts: the starts
of one run are not independent).

Checks, printed with PASS or FAIL; the summary is written either way with the verdicts:
  1. the truth after one step matches the stored frame 16 fs later (limits of
     eval/qtip4pf_ase.check_against_ipi: position within 2 rounding steps of the stored file,
     momentum within 1% of the momentum spread);
  2. "same-sign" stays on the model rollout: at every step inside the window its distance from
     the model rollout is below 1% of the model's own error at that step (positions and momenta).
     Later steps are reported, not judged: two model calls on the same input need not agree to the
     last digit on a graphics card, and exact dynamics magnifies any such difference;
  4. (only with --random_direction) the first step of "random" has the same error size as the
     first step of the model (a turned mistake has the same length), and a turned mistake is
     unrelated in direction to the original (mean cosine near 0);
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


def random_rotation_matrices(n, rng):
    """n rotation matrices (determinant +1) drawn uniformly from all rotations. Applied to a vector, one of them
    gives a vector of the same length pointing in a uniformly random direction."""
    Q, Rr = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    Q = Q * np.sign(np.einsum("nii->ni", Rr))[:, None, :]            # uniform over all orthogonal matrices
    Q[:, :, 0] *= np.sign(np.linalg.det(Q))[:, None]                 # reflections mapped onto rotations
    assert np.abs(np.einsum("nij,nkj->nik", Q, Q) - np.eye(3)).max() < 1e-10 and (np.linalg.det(Q) > 0).all()
    return Q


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
    ap.add_argument("--random_direction", action="store_true",
                    help="R02: also run the curve in which every atom's mistake is turned to a new random direction at every step")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    import shutil
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    os.makedirs(args.out_dir, exist_ok=True)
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
    shq, shp = np.empty(shape), np.empty(shape)                      # same-sign, every mistake halved
    cq, cp = np.empty((K + 1, C * S) + X0q.shape[1:]), np.empty((K + 1, C * S) + X0q.shape[1:])
    chq, chp = np.empty_like(cq), np.empty_like(cp)                  # flip, every mistake halved, the same signs
    for a_q, a_p in ((xq, xp), (mq, mp), (sq, sp), (shq, shp)):
        a_q[0], a_p[0] = X0q, X0p
    for a_q, a_p in ((cq, cp), (chq, chp)):
        a_q[0], a_p[0] = np.tile(X0q, (C, 1, 1)), np.tile(X0p, (C, 1, 1))
    R = C * S + S                                                    # rows of one group: C*S flip rows, then S same-sign rows
    RD = args.random_direction
    if RD:   # every atom's mistake turned to a new random direction at every step (C copies), and the same with every mistake halved
        rq, rp = np.empty_like(cq), np.empty_like(cp)
        rhq, rhp = np.empty_like(cq), np.empty_like(cp)
        for a_q, a_p in ((rq, rp), (rhq, rhp)):
            a_q[0], a_p[0] = np.tile(X0q, (C, 1, 1)), np.tile(X0p, (C, 1, 1))
        rng_rot = np.random.default_rng([args.seed, 2])              # separate from the signs: the flip curve is unchanged by this option
        mis_rq = np.empty((K, 2 * C * S, 2)); mis_rp = np.empty((K, 2 * C * S, 2))
        cos_sum, cos_n = 0.0, 0
    signs = rng.choice([-1.0, 1.0], size=(K, C * S))
    # guard: signs are balanced and unrelated from one step to the next (a constant or repeated sign would turn "flip" into the model)
    lim = 5.0 / np.sqrt(signs.size)        # five standard deviations of the mean of that many fair signs
    assert abs(signs.mean()) < lim and (K < 2 or abs((signs[1:] * signs[:-1]).mean()) < lim), "the random signs are not random"
    # size of the model's mistake F - G at each step, where it was made: rows 0..R-1 the full-size group
    # (flip chain, then the model's own chain), rows R..2R-1 the half-size group
    mis_q = np.empty((K, 2 * R, 2)); mis_p = np.empty((K, 2 * R, 2))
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
        # flip (C copies) and same-sign, at full size and with every mistake halved, in one exact batch and one model batch
        Q = np.concatenate([cq[k], sq[k], chq[k], shq[k]]); P = np.concatenate([cp[k], sp[k], chp[k], shp[k]])
        gq, gp = g(Q, P)
        fq, fp = F(Q, P)
        s = np.concatenate([signs[k], np.ones(S), 0.5 * signs[k], 0.5 * np.ones(S)])[:, None, None]   # sign times size
        mis_q[k], mis_p[k] = sq_err(fq, gq, numbers), sq_err(fp, gp, numbers)
        nq, npm = gq + s * (fq - gq), gp + s * (fp - gp)
        cq[k + 1], cp[k + 1] = nq[:C * S], npm[:C * S]
        sq[k + 1], sp[k + 1] = nq[C * S:R], npm[C * S:R]
        chq[k + 1], chp[k + 1] = nq[R:R + C * S], npm[R:R + C * S]
        shq[k + 1], shp[k + 1] = nq[R + C * S:], npm[R + C * S:]
        if RD:
            Q = np.concatenate([rq[k], rhq[k]]); P = np.concatenate([rp[k], rhp[k]])
            gq, gp = g(Q, P)
            fq, fp = F(Q, P)
            mis_rq[k], mis_rp[k] = sq_err(fq, gq, numbers), sq_err(fp, gp, numbers)
            # one rotation per atom, row and step; the full-size row and its half-size partner get the same rotations,
            # and an atom's position mistake and momentum mistake are turned by the same rotation
            rot = random_rotation_matrices(C * S * len(numbers), rng_rot).reshape(C * S, len(numbers), 3, 3)
            rot = np.concatenate([rot, rot])
            eq, ep = fq - gq, fp - gp
            tq, tp = np.einsum("rnij,rnj->rni", rot, eq), np.einsum("rnij,rnj->rni", rot, ep)
            cos_sum += float(((tq * eq).sum(-1) / np.maximum((eq ** 2).sum(-1), 1e-300)).sum()); cos_n += eq.shape[0] * eq.shape[1]
            sz = np.concatenate([np.ones(C * S), 0.5 * np.ones(C * S)])[:, None, None]
            nq, npm = gq + sz * tq, gp + sz * tp
            rq[k + 1], rp[k + 1] = nq[:C * S], npm[:C * S]
            rhq[k + 1], rhp[k + 1] = nq[C * S:], npm[C * S:]
        print(f"step {k + 1}/{K} done, {time.time() - t0:.0f} s", flush=True)
    pool.close(); pool.join()

    # squared errors against the truth: {curve: (K+1, copies, S, 2)}
    def errs(yq, yp, copies=1):
        eq = np.stack([np.stack([sq_err(yq[k][c * S:(c + 1) * S], xq[k], numbers) for c in range(copies)]) for k in range(K + 1)])
        ep = np.stack([np.stack([sq_err(yp[k][c * S:(c + 1) * S], xp[k], numbers) for c in range(copies)]) for k in range(K + 1)])
        return eq, ep
    Eq, Ep = {}, {}
    for name, (yq, yp, copies) in {"model": (mq, mp, 1), "one": (oq, op, 1), "half": (hq, hp, 1),
                                   "flip": (cq, cp, C), "same-sign": (sq, sp, 1),
                                   "flip-half": (chq, chp, C), "same-sign-half": (shq, shp, 1)}.items():
        Eq[name], Ep[name] = errs(yq, yp, copies)
    if RD:
        Eq["random"], Ep["random"] = errs(rq, rp, C)
        Eq["random-half"], Ep["random-half"] = errs(rhq, rhp, C)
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
    # the window: twice the error of "half" within 10% of the error of "one", positions and momenta, both elements
    ratio = np.stack([2 * Sq["half"]["absolute"][1:] / Sq["one"]["absolute"][1:],
                      2 * Sp["half"]["absolute"][1:] / Sp["one"]["absolute"][1:]], 1)   # (K, 2 kinds, 2 elements), steps 1..K
    inside = (np.abs(ratio - 1) <= 0.10).all((1, 2))
    window = int(K if inside.all() else np.argmin(inside))          # number of leading steps inside (step 1 is exactly 1)
    print(f"window: proportional up to step {window} ({window * STRIDE_FS:.0f} fs)" + ("" if window < K else " (the whole rollout; the true end is later)"))
    kw = max(window, 1)
    # the reading step. The window tests one mistake; the model and the flip curve make one at every step and reach
    # larger errors. So the build-up ratio is also computed with every mistake halved (same signs). The numbers are
    # read at the last step inside the window up to which the ratio at half size stays within 0.05 of the ratio at
    # full size, for positions and momenta of both elements.
    def ratio_by_step(Sx, num, den):
        return Sx[num]["absolute"][1:] / Sx[den]["absolute"][1:]                 # (K, 2), steps 1..K
    r_full = np.stack([ratio_by_step(Sq, "model", "flip"), ratio_by_step(Sp, "model", "flip")], 1)             # (K, 2 kinds, 2 elements)
    r_half = np.stack([ratio_by_step(Sq, "same-sign-half", "flip-half"), ratio_by_step(Sp, "same-sign-half", "flip-half")], 1)
    agree = (np.abs(r_full - r_half) <= 0.05).all((1, 2))[:kw]
    kr = int(kw if agree.all() else max(np.argmin(agree), 1))       # step 1 always agrees (both ratios are 1)
    print(f"reading step: {kr} ({kr * STRIDE_FS:.0f} fs): the last step inside the window up to which halving every mistake "
          f"changes the build-up ratio by at most 0.05")
    # check 2: same-sign stays on the model rollout (inside the window; later steps are reported, not judged:
    # exact dynamics magnifies any rounding difference between two model calls)
    dq = np.stack([sq_err(sq[k], mq[k], numbers) for k in range(1, K + 1)]).mean(1)       # (K, 2)
    dp = np.stack([sq_err(sp[k], mp[k], numbers) for k in range(1, K + 1)]).mean(1)
    c2_q = np.sqrt(dq / Eq["model"][1:].mean((1, 2))).max(1); c2_p = np.sqrt(dp / Ep["model"][1:].mean((1, 2))).max(1)   # (K,)
    rel_q, rel_p = float(c2_q[:kw].max()), float(c2_p[:kw].max())
    ok2 = bool(rel_q <= 1e-2 and rel_p <= 1e-2)
    print(f"check 2, same-sign against the model rollout, steps 1 to {kw}: largest distance {rel_q:.2e} (positions) and {rel_p:.2e} (momenta) "
          f"of the model's own error at that step (limit 1e-2): {'PASS' if ok2 else 'FAIL'}; at the last step {c2_q[-1]:.2e} and {c2_p[-1]:.2e}")
    # check 3: first step of flip has the model's error size
    r3 = max(float(np.abs(Eq["flip"][1].mean((0, 1)) / Eq["model"][1].mean((0, 1)) - 1).max()),
             float(np.abs(Ep["flip"][1].mean((0, 1)) / Ep["model"][1].mean((0, 1)) - 1).max()))
    ok3 = bool(r3 <= 1e-3)
    print(f"check 3, first step of flip against first step of the model: largest relative difference in mean squared error {r3:.1e} "
          f"(limit 1e-3): {'PASS' if ok3 else 'FAIL'}")

    # check 4 (only with --random_direction): turning a mistake keeps its length, so the first step of "random" has the
    # model's error size; and a turned mistake is unrelated in direction to the original (mean cosine near 0)
    ok4 = True
    if RD:
        r4q = float(np.abs(Eq["random"][1].mean((0, 1)) / Eq["model"][1].mean((0, 1)) - 1).max())
        r4p = float(np.abs(Ep["random"][1].mean((0, 1)) / Ep["model"][1].mean((0, 1)) - 1).max())
        mean_cos = cos_sum / cos_n
        ok4 = bool(max(r4q, r4p) <= 1e-3 and abs(mean_cos) <= 5.0 / np.sqrt(3.0 * cos_n))    # the cosine of a random direction has variance 1/3
        print(f"check 4, first step of random against first step of the model: largest relative difference in mean squared error "
              f"{max(r4q, r4p):.1e} (limit 1e-3); mean cosine between a turned mistake and the original {mean_cos:+.1e} "
              f"(limit {5.0 / np.sqrt(3.0 * cos_n):.1e}): {'PASS' if ok4 else 'FAIL'}")

    def build_up(Sx, Ex, scale, k, num="model", den="flip"):
        """model error / flip error at step k, per element, with a 68% interval from the same resamples."""
        val = Sx[num]["absolute"][k] / Sx[den]["absolute"][k]
        boot = np.stack([np.sqrt(Ex[num][k][:, pk].mean((0, 1)) / Ex[den][k][:, pk].mean((0, 1))) for pk in picks])
        return [{"element": el, "ratio": float(val[j]), "low": float(np.percentile(boot[:, j], 16)), "high": float(np.percentile(boot[:, j], 84))}
                for j, el in enumerate(("H", "O"))]

    lst = lambda a: [[float(v) for v in row] for row in a]  # noqa: E731
    summary = {
        "model": args.model, "split": args.split, "starts": S, "runs": len(run_names), "steps": K, "stride_fs": STRIDE_FS,
        "sign_sequences_per_start": C, "elements": ["H", "O"], "time_fs": [k * STRIDE_FS for k in range(K + 1)],
        "checks": {"truth_matches_stored_frame": ok1, "same_sign_reproduces_model": ok2, "flip_first_step_size": ok3,
                   "random_first_step_size_and_direction": ok4 if RD else None},
        "window_steps": window, "window_fs": window * STRIDE_FS, "window_is_whole_rollout": bool(window >= K),
        "half_times_two_over_one": {"position": lst(ratio[:, 0]), "momentum": lst(ratio[:, 1])},
        "true_distance_moved_A": lst(np.sqrt(moved.mean(1))), "true_momentum_size": lst(np.sqrt(psize.mean(1))),
        "position_error_share_of_distance_moved": {n: {k2: lst(v) for k2, v in d.items()} for n, d in Sq.items()},
        "momentum_error_share_of_momentum_size": {n: {k2: lst(v) for k2, v in d.items()} for n, d in Sp.items()},
        "three_numbers": {
            "one_step_error": {"position_share": lst(Sq["model"]["value"][1:2])[0], "position_A": lst(Sq["model"]["absolute"][1:2])[0],
                               "momentum_share": lst(Sp["model"]["value"][1:2])[0]},
            "error_at_reading_step": {"step": kr, "position_share": lst(Sq["model"]["value"][kr:kr + 1])[0],
                                      "position_A": lst(Sq["model"]["absolute"][kr:kr + 1])[0],
                                      "momentum_share": lst(Sp["model"]["value"][kr:kr + 1])[0]},
            "build_up_ratio_model_over_flip_at_reading_step": {"position": build_up(Sq, Eq, moved, kr), "momentum": build_up(Sp, Ep, psize, kr)},
            "build_up_ratio_model_over_flip_at_end_of_window": {"position": build_up(Sq, Eq, moved, kw), "momentum": build_up(Sp, Ep, psize, kw)},
        },
        "reading_step": kr, "reading_fs": kr * STRIDE_FS,
        "build_up_ratio_with_every_mistake_halved_by_step": {
            "position": [build_up(Sq, Eq, moved, k, "same-sign-half", "flip-half") for k in range(1, K + 1)],
            "momentum": [build_up(Sp, Ep, psize, k, "same-sign-half", "flip-half") for k in range(1, K + 1)]},
        "check_2_same_sign_distance_over_model_error_by_step": {"position": [float(v) for v in c2_q], "momentum": [float(v) for v in c2_p]},
        # size of the model's mistake F - G (root mean square per element: H, O) at steps 0..K-1, where it was made:
        # along the random-direction chain and along the model's own chain
        "mistake_size": {"steps": list(range(K)),
                         "position_A": {"flip_chain": lst(np.sqrt(mis_q[:, :C * S].mean(1))), "model_chain": lst(np.sqrt(mis_q[:, C * S:R].mean(1)))},
                         "momentum": {"flip_chain": lst(np.sqrt(mis_p[:, :C * S].mean(1))), "model_chain": lst(np.sqrt(mis_p[:, C * S:R].mean(1)))}},
        "seed": args.seed, "starts_fs": args.starts_fs, "build_up_ratio_steps": list(range(1, K + 1)),
        "build_up_ratio_by_step": {"position": [build_up(Sq, Eq, moved, k) for k in range(1, K + 1)],
                                   "momentum": [build_up(Sp, Ep, psize, k) for k in range(1, K + 1)]},
    }
    if RD:
        ks = range(1, K + 1)
        summary["mistake_size"]["position_A"]["random_chain"] = lst(np.sqrt(mis_rq[:, :C * S].mean(1)))
        summary["mistake_size"]["momentum"]["random_chain"] = lst(np.sqrt(mis_rp[:, :C * S].mean(1)))
        # names: "flip" = the whole box's mistake kept or reversed; "random" = every atom's mistake turned to a random direction
        summary["random_direction"] = {
            "model_over_random_by_step": {"position": [build_up(Sq, Eq, moved, k, "model", "random") for k in ks],
                                          "momentum": [build_up(Sp, Ep, psize, k, "model", "random") for k in ks]},
            "model_over_random_with_every_mistake_halved_by_step": {
                "position": [build_up(Sq, Eq, moved, k, "same-sign-half", "random-half") for k in ks],
                "momentum": [build_up(Sp, Ep, psize, k, "same-sign-half", "random-half") for k in ks]},
            "flip_over_random_by_step": {"position": [build_up(Sq, Eq, moved, k, "flip", "random") for k in ks],
                                         "momentum": [build_up(Sp, Ep, psize, k, "flip", "random") for k in ks]},
            "flip_over_random_with_every_mistake_halved_by_step": {
                "position": [build_up(Sq, Eq, moved, k, "flip-half", "random-half") for k in ks],
                "momentum": [build_up(Sp, Ep, psize, k, "flip-half", "random-half") for k in ks]},
            "mean_cosine_turned_against_original": cos_sum / cos_n}

    def no_nan(o):       # standard JSON has no NaN: step 0 (nothing moved yet, no error yet) becomes null
        if isinstance(o, dict):
            return {k2: no_nan(v) for k2, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [no_nan(v) for v in o]
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    json.dump(no_nan(summary), open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1, allow_nan=False)
    f32 = lambda a: a.astype(np.float32)  # noqa: E731
    extra = {}
    if RD:
        tile = lambda a: np.tile(a, (1, C, 1, 1))  # noqa: E731
        extra = dict(random_dq=f32(rq - tile(xq)), random_dp=f32(rp - tile(xp)), random_half_dq=f32(rhq - tile(xq)),
                     random_half_dp=f32(rhp - tile(xp)), mistake_sq_random_q=mis_rq, mistake_sq_random_p=mis_rp)
    np.savez_compressed(
        os.path.join(args.out_dir, "trajectories.npz"), truth_q=xq, truth_p=xp,
        model_dq=f32(mq - xq), model_dp=f32(mp - xp), one_dq=f32(oq - xq), one_dp=f32(op - xp),
        half_dq=f32(hq - xq), half_dp=f32(hp - xp),
        flip_dq=f32(cq - np.tile(xq, (1, C, 1, 1))), flip_dp=f32(cp - np.tile(xp, (1, C, 1, 1))), signs=signs,
        flip_half_dq=f32(chq - np.tile(xq, (1, C, 1, 1))), flip_half_dp=f32(chp - np.tile(xp, (1, C, 1, 1))),
        same_sign_half_dq=f32(shq - xq), same_sign_half_dp=f32(shp - xp),
        mistake_sq_q=mis_q, mistake_sq_p=mis_p,
        numbers=numbers, cell=cell, masses=masses, run_of=run_of, start_fs=np.array(start_of), runs=np.array(run_names),
        stride_fs=STRIDE_FS, model=args.model, **extra)
    t = summary["three_numbers"]
    print(f"one-step error (H, O): position {t['one_step_error']['position_A']} A = {t['one_step_error']['position_share']} of the distance moved; "
          f"momentum {t['one_step_error']['momentum_share']} of the momentum size")
    r4 = lambda v: [round(float(a), 4) for a in v]  # noqa: E731
    print(f"at the reading step ({kr}): position share {r4(t['error_at_reading_step']['position_share'])}, momentum share {r4(t['error_at_reading_step']['momentum_share'])}")
    for kind in ("position", "momentum"):
        print(f"build-up ratio (model over the same mistakes kept or reversed at random), {kind}, at step {kr}: " + "; ".join(
            f"{d['element']} {d['ratio']:.3f} ({d['low']:.3f} to {d['high']:.3f})" for d in t["build_up_ratio_model_over_flip_at_reading_step"][kind]))
        if RD:
            for key, label in (("model_over_random_by_step", "model over every atom's mistake turned at random"),
                               ("flip_over_random_by_step", "kept-or-reversed over turned at random")):
                print(f"ratio ({label}), {kind}, at step {kr}: " + "; ".join(
                    f"{d['element']} {d['ratio']:.3f} ({d['low']:.3f} to {d['high']:.3f})" for d in summary["random_direction"][key][kind][kr - 1]))
    print(f"written {args.out_dir}/summary.json and trajectories.npz; {time.time() - t0:.0f} s")
    sys.exit(0 if ok1 and ok2 and ok3 and ok4 else 1)


if __name__ == "__main__":
    main()
