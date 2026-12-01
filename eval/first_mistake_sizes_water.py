"""
R06: one mistake at the first step, at several sizes, then exact dynamics. See experiments/R06/card.md.

Reads a trajectories.npz written by eval/rollout_error_water.py (R02): the exact trajectory x[k] from
each start ("truth") and the model's first step F(x[0]), saved as F(x[0]) - x[1]. No model and no
graphics card are needed: only exact dynamics (q-TIP4P/f, processors).

For every size s in --sizes and every start:
    c[1] = x[1] + s * (F(x[0]) - x[1])         the model's first mistake, made s times as large
    c[k+1] = G(c[k])                           then exact 16 fs steps
and the chain is compared with the truth at the same step. s = 1 is the "one" curve of R01/R02 and
s = 0.5 is its "half" curve; s = 0 is the truth itself.

Checks, printed with PASS or FAIL:
  1. size 0 stays on the saved truth (largest distance below 1e-6 A): exact dynamics here is the same
     as in the run that saved the file;
  2. sizes 1 and 0.5 reproduce the saved "one" and "half" curves: root mean square error within 0.1%
     at steps 1 to 8. (The start differs from the saved chain by the rounding of the saved difference,
     about 1e-9 A, which the liquid magnifies; the gap at every step is written to the summary.)

Output: summary.json (per size, element and step: root mean square and median distance from the truth,
root mean square momentum difference, 95% interval from resampling the runs) and trajectories.npz
(the chains as differences from the truth). A partial trajectories file is written every few steps.

  python eval/first_mistake_sizes_water.py --traj results/eval/r02/trajectories.npz --out_dir results/eval/r06
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_water import Runs  # noqa: E402


def run(z, sizes, exact, out_dir, n_boot=1000, seed=0, save_every=4, log=print):
    """z: the arrays of the R02 file. exact: an object with step(Q, P) -> (Q1, P1, ok). Returns the summary."""
    xq, xp = z["truth_q"], z["truth_p"]                                          # (T, S, N, 3)
    T, S, N = xq.shape[:3]
    numbers, run_of = z["numbers"], z["run_of"]
    d1q, d1p = z["model_dq"][1].astype(float), z["model_dp"][1].astype(float)   # the model's first mistake
    sizes = np.array(sizes, float)
    A = len(sizes)
    Q = xq[1][None] + sizes[:, None, None, None] * d1q[None]                    # (A, S, N, 3)
    P = xp[1][None] + sizes[:, None, None, None] * d1p[None]
    dq = np.full((T, A, S, N, 3), np.nan, np.float32)
    dp = np.full((T, A, S, N, 3), np.nan, np.float32)
    dq[0], dp[0] = 0.0, 0.0
    dq[1], dp[1] = Q - xq[1], P - xp[1]
    alive = np.ones((A, S), bool)
    t0 = time.time()
    for k in range(1, T - 1):
        Q1, P1, ok = exact.step(Q.reshape(A * S, N, 3), P.reshape(A * S, N, 3))
        Q, P = Q1.reshape(A, S, N, 3), P1.reshape(A, S, N, 3)
        alive &= ok.reshape(A, S)
        dq[k + 1], dp[k + 1] = Q - xq[k + 1], P - xp[k + 1]
        log(f"step {k + 1} of {T - 1}: {int(alive.sum())} of {A * S} chains running, {time.time() - t0:.0f} s", flush=True)
        if (k + 1) % save_every == 0 and k + 1 < T - 1:
            np.savez(os.path.join(out_dir, "trajectories_partial.npz"), sizes=sizes, steps_done=k + 1, dq=dq[:k + 2], dp=dp[:k + 2])
    np.savez_compressed(os.path.join(out_dir, "trajectories.npz"), sizes=sizes, dq=dq, dp=dp, alive=alive,
                        run_of=run_of, numbers=numbers, stride_fs=z["stride_fs"])

    is_h = numbers == 1
    summary = {"sizes": sizes.tolist(), "starts": int(S), "steps": int(T - 1),
               "time_fs": (np.arange(T) * float(z["stride_fs"])).tolist(),
               "interval": "95% from resampling the runs", "chains_that_failed": int((~alive).sum()), "by_size": {}}
    for a, s in enumerate(sizes):
        good = alive[a]
        entry = {"starts_used": int(good.sum())}
        if not good.any():                                                       # every chain of this size failed
            summary["by_size"][f"{s:g}"] = entry
            continue
        for e, mask in (("H", is_h), ("O", ~is_h)):
            dist = np.linalg.norm(dq[:, a][:, good][:, :, mask].astype(float), axis=-1)          # (T, starts, atoms)
            pm = (dp[:, a][:, good][:, :, mask].astype(float) ** 2).sum(-1)
            r = Runs(run_of[good], n_boot, seed)
            entry[e] = {"position_root_mean_square_A": r.mean((dist ** 2).mean(-1), root=True),
                        "position_median_A": np.median(dist.reshape(T, -1), -1).tolist(),
                        "momentum_root_mean_square": r.mean(pm.mean(-1), root=True)}
        summary["by_size"][f"{s:g}"] = entry

    checks = {}
    if 0.0 in sizes:
        a = int(np.flatnonzero(sizes == 0.0)[0])
        gap = float(np.nanmax(np.linalg.norm(dq[:, a], axis=-1)))
        checks["size_0_largest_distance_from_saved_truth_A"] = gap
        checks["size_0_stays_on_the_truth"] = bool(alive[a].all() and gap < 1e-6)
        log(f"check 1: size 0 against the saved truth, largest distance {gap:.1e} A  {'PASS' if checks['size_0_stays_on_the_truth'] else 'FAIL'}")
    for s, name in ((1.0, "one"), (0.5, "half")):
        if s in sizes and f"{name}_dq" in z:
            a = int(np.flatnonzero(sizes == s)[0])
            saved = z[f"{name}_dq"][1:].astype(float)                           # step 0 of these chains is undefined in the file
            gaps = []                                                            # per element: relative gap at steps 1, 2, ...
            for mask in (is_h, ~is_h):
                here = np.sqrt((np.linalg.norm(dq[1:, a][:, :, mask].astype(float), axis=-1) ** 2).mean((-1, -2)))
                ref = np.sqrt((np.linalg.norm(saved[:, :, mask], axis=-1) ** 2).mean((-1, -2)))
                gaps.append(np.abs(here - ref) / ref)
            gaps = np.max(gaps, 0)                                               # NaN where a chain of this size failed
            early = gaps[:8]                                                     # judged on steps 1 to 8: later, the liquid magnifies
            passed = bool(alive[a].all() and np.isfinite(early).all() and early.max() < 1e-3)    # the rounding of the saved start
            checks[f"size_{s:g}_against_saved_{name}_relative_gap_by_step"] = [None if not np.isfinite(g) else float(g) for g in gaps]
            checks[f"size_{s:g}_reproduces_saved_{name}"] = passed
            log(f"check 2: size {s:g} against the saved '{name}' curve, relative gap of the root mean square error: largest in steps "
                f"1 to 8 {np.nanmax(early):.1e} (limit 1e-3), largest in all steps {np.nanmax(gaps):.1e}  {'PASS' if passed else 'FAIL'}")
    summary["checks"] = checks
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, allow_nan=False)
    log(f"wrote {out_dir}/summary.json, {time.time() - t0:.0f} s")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--sizes", default="0,0.125,0.25,0.5,1,2,4,8")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    import shutil
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    from eval.exact_pool_water import ExactWater
    os.makedirs(args.out_dir, exist_ok=True)
    with np.load(args.traj, allow_pickle=False) as f:
        z = {k: f[k] for k in ("truth_q", "truth_p", "model_dq", "model_dp", "one_dq", "half_dq", "numbers", "cell", "masses",
                               "run_of", "stride_fs")}
    exact = ExactWater(args.workers, z["numbers"], z["cell"], z["masses"])
    try:
        s = run(z, [float(x) for x in args.sizes.split(",")], exact, args.out_dir, args.n_boot, args.seed)
    finally:
        exact.close()
    sys.exit(0 if all(v for k, v in s["checks"].items() if isinstance(v, bool)) else 1)


if __name__ == "__main__":
    main()
