"""
R08, total energy (water): the total energy of the states saved by R02. See experiments/R08/card.md.

Exact dynamics keeps the total energy (kinetic + potential) of a box constant. This script computes
it for the saved exact trajectory ("truth", a check: it must stay constant) and for the saved
rollouts of the model and of the controls. The potential energy comes from the force field that
made the data (q-TIP4P/f, eval/qtip4pf_ase.py); no model and no graphics card are needed.

Reported per chain and step, as chain minus truth at the same step, with a 95% interval from
resampling the runs:
    kinetic, potential and total energy per atom, each divided by 1.5 kB so that it reads in kelvin.
    In these units the kinetic part is the temperature difference of R08's first signal. If the total
    falls with the kinetic part, energy is lost. If the total stays at zero while the kinetic part
    falls, energy has only moved from motion into the arrangement of the atoms.
Check: the truth keeps its total energy (largest change from its start below 0.5 K in these units).
Chains saved with several copies per start are read at their first copy.

  python eval/energy_saved_water.py --traj results/eval/r02/trajectories.npz --out results/eval/r08/energy_water.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_water import KB, Runs  # noqa: E402


def run(z, chains, exact, n_boot=1000, seed=0, log=print):
    xq, xp = z["truth_q"], z["truth_p"]
    T, S, N = xq.shape[:3]
    masses = z["masses"].astype(float)
    runs = Runs(z["run_of"], n_boot, seed)
    unit = N * 1.5 * KB                                                          # eV per box -> kelvin per atom

    def energies(q, p):
        pot = exact.energy(q.reshape(T * S, N, 3)).reshape(T, S)
        kin = ((p ** 2).sum(-1) / (2 * masses)).sum(-1)
        return kin, pot

    kt, vt = energies(xq, xp)
    assert np.isfinite(vt).all(), "the force field returned no energy for a state of the exact trajectory"
    drift = np.abs((kt + vt) - (kt + vt)[0]) / unit                             # (T, S)
    ok = bool(drift.max() < 0.5)
    log(f"check: the truth keeps its total energy, largest change from the start {drift.max():.3f} K per atom "
        f"(typical {np.median(drift[1:]):.3f})  {'PASS' if ok else 'FAIL'}")
    out = {"starts": int(S), "steps": int(T - 1), "time_fs": (np.arange(T) * float(z["stride_fs"])).tolist(),
           "unit": "energy per atom divided by 1.5 kB (kelvin)", "interval": "95% from resampling the runs",
           "truth": {"total_change_from_start_K": runs.mean((kt + vt - (kt + vt)[0]) / unit),
                     "largest_change_from_start_K": float(drift.max()),
                     "kinetic_K": runs.mean(kt / unit), "potential_change_from_start_K": runs.mean((vt - vt[0]) / unit)},
           "chains": {}, "checks": {"truth_keeps_its_total_energy": ok}}
    for c in chains:
        dq, dp = z[f"{c}_dq"][:, :S].astype(float), z[f"{c}_dp"][:, :S].astype(float)                # first copy
        assert np.isfinite(dq[1:]).all() and np.isfinite(dp[1:]).all(), f"{c}: non-finite values after step 0"
        if np.isnan(dq[0]).all() and np.isnan(dp[0]).all():                     # "one" and "half" are undefined at step 0
            dq[0], dp[0] = 0.0, 0.0
        assert (dq[0] == 0).all() and (dp[0] == 0).all(), f"{c}: does not start on the truth"
        kc, vc = energies(xq + dq, xp + dp)
        failed = ~np.isfinite(vc)
        if failed.any():
            log(f"{c}: the force field returned no energy for {int(failed.sum())} states; their starts are left out")
        good = ~failed.any(0)                                                    # starts with an energy at every step
        r = Runs(z["run_of"][good], n_boot, seed)
        out["chains"][c] = {"starts_used": int(good.sum()),
                            "kinetic_minus_truth_K": r.mean(((kc - kt) / unit)[:, good]),
                            "potential_minus_truth_K": r.mean(((vc - vt) / unit)[:, good]),
                            "total_minus_truth_K": r.mean(((kc + vc - kt - vt) / unit)[:, good])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--chains", default="model,random,flip,one")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import shutil
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    from eval.exact_pool_water import ExactWater
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with np.load(args.traj, allow_pickle=False) as f:
        chains = [c for c in args.chains.split(",") if f"{c}_dq" in f.files]
        keys = ["truth_q", "truth_p", "numbers", "cell", "masses", "run_of", "stride_fs"] + [f"{c}_d{x}" for c in chains for x in "qp"]
        z = {k: f[k] for k in keys}
    exact = ExactWater(args.workers, z["numbers"], z["cell"], z["masses"])
    try:
        out = run(z, chains, exact, args.n_boot, args.seed)
    finally:
        exact.close()
    out["source"] = args.traj
    with open(args.out, "w") as f:
        json.dump(out, f, allow_nan=False)
    print("wrote", args.out)
    sys.exit(0 if out["checks"]["truth_keeps_its_total_energy"] else 1)


if __name__ == "__main__":
    main()
