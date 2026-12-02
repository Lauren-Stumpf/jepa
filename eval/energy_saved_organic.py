"""
R08, total energy (organic molecules): the total energy of the states saved by R04. See
experiments/R08/card.md.

Exact dynamics keeps the total energy (kinetic + potential) of a molecule constant. This script
computes it for the saved exact trajectory ("truth", a check: it must stay constant) and for the
saved rollouts of the model and of the controls. The potential energy comes from PET-MAD 1.0.0, the
potential that made the data, through the worker processes of eval/petmad_worker.py (asked to take 0
steps, so that they only evaluate the state they are sent). Kinetic energy uses ASE's standard
masses, as the exact dynamics did. The box of each start is read again from the data files.

Reported per group (molecules seen in training; molecules never seen), chain and step, as chain
minus truth at the same step, with a 95% interval from resampling the molecules:
    kinetic, potential and total energy per atom, each divided by 1.5 kB so that it reads in kelvin
    (pooled over the atoms of the group, as the temperature of R08). If the total falls with the
    kinetic part, energy is lost. If the total stays at zero while the kinetic part falls, energy has
    only moved from motion into the arrangement of the atoms.
Check: the truth keeps its total energy (for every start, the largest change from its start is
below 0.5 K in these units).
Chains saved with several copies per start are read at their first copy.

Several saved files can be given at once (--traj a.npz b.npz --out_dir A B): the worker processes, which take minutes
to start, are then started once and each file gets its own result in its own folder. A state whose energy was already
computed in the same call (the exact trajectory is the same in every file of R11; every chain starts on it) is not
computed again: a state is recognised by its atoms, its box and its positions, bit for bit.

A result is written under a temporary name and then renamed, so a file energy_organic.json that exists is complete.
A folder is created only when its result is written (the first folder also earlier: it holds the workers' own logs).
If one file fails, the failure is printed and the next file is tried, unless the pool of workers itself failed.

Exit code: 0 = every result written and the truth keeps its total energy in every file; 1 = every result written, the
truth's energy check failed for at least one file; 3 = at least one file has no result (this includes a failure
before the first file: a file that cannot be read, worker processes that do not start); 2 = wrong arguments.

  python eval/energy_saved_organic.py --traj results/eval/r04/trajectories.npz --out_dir results/eval/r08 \
      --worker_gpus 0,1,2,3,4,5,6,7
"""

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_organic import GROUPS, MASS  # noqa: E402
from breakdown_water import KB, Runs  # noqa: E402


def read_cells(z, train_xyz, test_xyz):
    """The box of every start, from the frame it was started from (the saved file does not hold it)."""
    import ase.io
    numbers, frame, split = z["numbers"], z["frame"], z["split"]
    cells = [None] * len(frame)
    for name, path in (("train", train_xyz), ("test", test_xyz)):
        want = {int(frame[s]): s for s in range(len(frame)) if split[s] == name}
        assert len(want) == int((split == name).sum()), "two starts share a frame"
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
                cells[s] = atoms.cell.array.copy()
    assert all(c is not None for c in cells)
    return cells


def run(z, cells, exact, chains, n_boot=1000, seed=0, log=print, known=None):
    """exact: called as exact(states, 0) with states = [(start dict, q, p), ...]; afterwards exact.last_energies holds
    the potential energy (eV) of every state.
    known: a dict that carries potential energies from one call of run to the next. The potential energy depends only
    on the atoms, the box and the positions, so a state with exactly the same three is not sent to the workers twice."""
    known = {} if known is None else known
    numbers = z["numbers"]
    S, nmax = numbers.shape
    present = numbers > 0
    n_atoms = present.sum(1)
    mass = np.ones((S, nmax))
    for zn, mm in MASS.items():
        mass[numbers == zn] = mm
    xq, xp = z["truth_q"], z["truth_p"]
    T = xq.shape[0]
    # the workers take 0 steps here, so the masses sent to them are not used; they are sent explicitly all the same
    starts = [{"numbers": numbers[s, :n_atoms[s]], "masses": mass[s, :n_atoms[s]], "cell": np.asarray(cells[s], float)}
              for s in range(S)]
    pad0 = lambda a: np.where(present[None, :, :, None], a, 0.0)                 # noqa: E731
    unit = 1.5 * KB * n_atoms                                                    # (S,) eV per molecule -> kelvin per atom

    tag = [starts[s]["numbers"].tobytes() + starts[s]["cell"].tobytes() for s in range(S)]   # the atoms and the box of a start

    def energies(q, p, what):
        t0 = time.time()
        keys, fresh = [], {}
        for t in range(T):
            for s in range(S):
                key = (tag[s], np.ascontiguousarray(q[t, s, :n_atoms[s]], dtype=np.float64).tobytes())
                keys.append(key)
                if key not in known and key not in fresh:
                    fresh[key] = (starts[s], q[t, s, :n_atoms[s]], p[t, s, :n_atoms[s]])
        if fresh:
            exact(list(fresh.values()), 0)
            got = [float(e) for e in exact.last_energies]
            assert len(got) == len(fresh), "the workers returned a different number of energies than states sent"
            known.update(zip(fresh.keys(), got))
        pot = np.array([known[k] for k in keys], float).reshape(T, S)
        kin = ((pad0(p) ** 2).sum(-1) / (2 * mass)).sum(-1)
        log(f"{what}: {len(keys)} states, {len(fresh)} of them evaluated now (the others have the positions of a state "
            f"evaluated earlier in this call), {time.time() - t0:.0f} s", flush=True)
        return kin, pot

    kt, vt = energies(xq, xp, "truth")
    assert np.isfinite(vt).all(), "no energy for a state of the exact trajectory"
    drift = np.abs((kt + vt) - (kt + vt)[0]) / unit                             # (T, S)
    ok = bool(drift.max() < 0.5)
    log(f"check: the truth keeps its total energy, largest change from the start {drift.max():.3f} K per atom "
        f"(typical start {np.median(drift.max(0)):.3f})  {'PASS' if ok else 'FAIL'}")
    out = {"starts": int(S), "steps": int(T - 1), "time_fs": (np.arange(T) * float(z["stride_fs"])).tolist(),
           "unit": "energy per atom divided by 1.5 kB (kelvin)", "interval": "95% from resampling the molecules",
           "checks": {"truth_keeps_its_total_energy": ok, "truth_largest_change_from_start_K": float(drift.max()),
                      "truth_typical_largest_change_per_start_K": float(np.median(drift.max(0)))},
           "truth_largest_change_per_start_K": drift.max(0).tolist(), "groups": {}}
    E = {}
    for c in chains:
        a, b = z[f"{c}_dq"], z[f"{c}_dp"]
        assert a.shape[1] % S == 0 and a.shape == b.shape
        dq, dp = pad0(a[:, :S].astype(float)), pad0(b[:, :S].astype(float))     # first copy
        assert (dq[0] == 0).all() and (dp[0] == 0).all(), f"{c}: does not start on the truth"
        E[c] = energies(pad0(xq) + dq, pad0(xp) + dp, c)
    for gname, gsplit in GROUPS.items():
        g = np.flatnonzero(z["split"] == gsplit)
        if len(g) == 0:
            continue
        names, cluster = np.unique(z["molecule"][g], return_inverse=True)
        den = unit[g][None, :] * np.ones((T, 1))
        G = {"starts": int(len(g)), "molecules": int(len(names)), "chains": {}}
        for c in chains:
            kc, vc = E[c]
            good = np.isfinite(vc[:, g]).all(0)                                  # starts with an energy at every step
            if not good.all():
                log(f"{gname}, {c}: no energy for some state of {int((~good).sum())} starts; they are left out")
            r = Runs(cluster[good], n_boot, seed)
            gg = g[good]
            G["chains"][c] = {"starts_used": int(good.sum()),
                              "kinetic_minus_truth_K": r.ratio((kc - kt)[:, gg], den[:, good]),
                              "potential_minus_truth_K": r.ratio((vc - vt)[:, gg], den[:, good]),
                              "total_minus_truth_K": r.ratio((kc + vc - kt - vt)[:, gg], den[:, good])}
        out["groups"][gname] = G
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True, nargs="+", help="one saved file, or several that share one pool of workers")
    ap.add_argument("--train_xyz", default="data/organic8/train.xyz")
    ap.add_argument("--test_xyz", default="data/organic8/test.xyz")
    ap.add_argument("--chains", default="model,random,flip,one")
    ap.add_argument("--worker_python", default="/storage3/lauren/code/flashmd/.venv/bin/python")
    ap.add_argument("--worker_gpus", default="", help="comma-separated graphics cards for the workers; empty = inherit")
    ap.add_argument("--workers_per_gpu", type=int, default=3)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True, nargs="+", help="one folder per saved file, in the same order")
    args = ap.parse_args()
    if len(args.traj) != len(args.out_dir):
        ap.error("one output folder for every saved file")
    if len({os.path.abspath(o) for o in args.out_dir}) != len(args.out_dir):
        ap.error("two saved files share an output folder")
    from eval.rollout_error_organic import Exact
    try:
        # every file is read before the workers are started, so that a missing file or chain is noticed at once
        jobs = []
        for traj, out_dir in zip(args.traj, args.out_dir):
            with np.load(traj, allow_pickle=False) as f:
                chains = [c for c in args.chains.split(",") if f"{c}_dq" in f.files]
                keys = ["numbers", "split", "molecule", "frame", "stride_fs", "truth_q", "truth_p"] + [f"{c}_d{x}" for c in chains for x in "qp"]
                z = {k: f[k] for k in keys}
            cells = read_cells(z, args.train_xyz, args.test_xyz)
            print(f"{traj}: boxes read for {len(cells)} starts, chains {chains}", flush=True)
            jobs.append((traj, out_dir, z, cells, chains))
        gpus = [int(g) for g in args.worker_gpus.split(",")] if args.worker_gpus else [None]
        os.makedirs(args.out_dir[0], exist_ok=True)                                     # the workers' own logs go to the first folder
        exact = Exact(args.worker_python, gpus, args.workers_per_gpu, args.out_dir[0])
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("FAILED before the first file (reading the files or starting the worker processes): no result was written", flush=True)
        sys.exit(3)
    kept, failed, known = True, [], {}
    try:
        for n, (traj, out_dir, z, cells, chains) in enumerate(jobs):
            try:
                out = run(z, cells, exact, chains, args.n_boot, args.seed, known=known)
                out["source"] = traj
                os.makedirs(out_dir, exist_ok=True)
                path = os.path.join(out_dir, "energy_organic.json")
                with open(path + ".tmp", "w") as f:
                    json.dump(out, f, allow_nan=False)
                os.replace(path + ".tmp", path)                                         # a result file that exists is complete
            except Exception as e:  # noqa: BLE001  (reported; the other files are still tried)
                traceback.print_exc()
                failed.append(traj)
                print(f"{traj}: FAILED, no result was written for this file", flush=True)
                if isinstance(e, RuntimeError) and str(e).startswith("exact dynamics"):
                    rest = [j[0] for j in jobs[n + 1:]]                                 # the pool of workers itself failed
                    failed += rest
                    print(f"the worker processes failed, so the files after it are not tried: {rest}", flush=True)
                    break
                continue
            print("wrote", path, flush=True)
            kept = kept and out["checks"]["truth_keeps_its_total_energy"]
    finally:
        exact.close()
    if failed:
        print(f"no result for {len(failed)} of {len(jobs)} files: {failed}", flush=True)
        sys.exit(3)
    sys.exit(0 if kept else 1)


if __name__ == "__main__":
    main()
