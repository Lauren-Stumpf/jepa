"""
R09: roll the organic model out for a long time with no corrections and record when and how the
molecules stop behaving like molecules. See experiments/R09/card.md. The water version is
eval/long_rollout_water.py (R07); the quantities are the same where they exist for a single molecule.

Starts: the starts of the R04 file (one molecule each). G is 8 fs of exact dynamics with PET-MAD
1.0.0 (worker processes of eval/petmad_worker.py); F is one step of the model, as in R04.

At every step, for the model's state m[k] of each molecule (no reference path needed):
  total energy    kinetic (ASE's standard masses) + PET-MAD potential; exact dynamics keeps it constant
  temperature     kinetic energy per atom / 1.5 kB
  speed           |total momentum - total momentum at the start| / mass, in A per picosecond
  bonds           each bond's length divided by its length at the start: mean, longest, shortest. The
                  bonds are found from the saved true trajectory (eval/breakdown_organic.find_bonds)
  closest pair    the smallest distance between two atoms
At "measured" steps (every step for the first --every_first, then the first --block steps of every
--block_every), one exact step G(m[k]) and the model's mistake e[k] = F(m[k]) - G(m[k]), per class of
atoms (hydrogens; heavier atoms), for positions and momenta: root mean square size; how alike it is
to the mistakes 1, 2 and 3 steps earlier (sum of e[k] . e[k-j] over the atoms, divided by the sizes);
the share of the true step present in the model's step, sum(F . G) / sum(G . G) for momenta and for
the displacement from m[k].

A molecule stops being followed (step and reason recorded) when the model returns a value that is
not a number, when there is no energy for its state, when a bond is more than twice its starting
length, or when two atoms are closer than 0.5 A. The first step at which a bond exceeds 1.5 times its
starting length is recorded separately.

Checks, printed with PASS or FAIL:
  1. the model's first step equals the first step saved by R04 (largest gap below 1e-4 A);
  2. one exact step from each start equals the saved truth at step 1 (largest distance below 1e-4 A).

Everything is saved every --save_every steps (rollout.npz, summary.json).

  python eval/long_rollout_organic.py results/runs/flashmd_organic8_scratch/model.pt configs/flashmd_organic8_scratch.yaml \
      --traj results/eval/r04/trajectories.npz --out_dir results/eval/r09 --worker_gpus 1,2,3,4,5,6,7
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_organic import GROUPS, MASS, find_bonds  # noqa: E402
from breakdown_water import FS, KB  # noqa: E402

STRIDE_FS = 8.0
RAW_PER_STEP = 32
LAGS = (1, 2, 3)
CLASSES = ("hydrogens", "heavier atoms")


def is_measured(k, every_first, block, block_every):
    return k < every_first or (k % block_every) < block


def run(z, cells, F, exact, out_dir, n_steps=625, every_first=32, block=2, block_every=16, save_every=25, snap_every=25,
        model_name="", log=print):
    """z: arrays of the R04 file. cells: the box of each start. F(states) -> (list of q, list of p) with
    states = [(start dict, q, p), ...]. exact(states, n_raw) -> the same after n_raw steps of 0.25 fs, and
    exact.last_energies = potential energy (eV) of every end state."""
    numbers = z["numbers"]
    S, nmax = numbers.shape
    n_at = (numbers > 0).sum(1)
    mass = [np.array([MASS[int(v)] for v in numbers[s, :n_at[s]]]) for s in range(S)]
    starts = [{"numbers": numbers[s, :n_at[s]], "masses": mass[s], "cell": np.asarray(cells[s], float)} for s in range(S)]
    cls = [(numbers[s, :n_at[s]] == 1, numbers[s, :n_at[s]] != 1) for s in range(S)]
    xq, xp = z["truth_q"], z["truth_p"]
    Q = [xq[0, s, :n_at[s]].copy() for s in range(S)]
    P = [xp[0, s, :n_at[s]].copy() for s in range(S)]
    bonds = [find_bonds(xq[:, s, :n_at[s]], numbers[s, :n_at[s]])[:2] for s in range(S)]
    L0 = [np.linalg.norm(Q[s][i] - Q[s][j], axis=-1) for s, (i, j) in enumerate(bonds)]
    P0 = [P[s].sum(0) for s in range(S)]
    unit = 1.5 * KB * n_at                                                       # eV per molecule -> kelvin per atom
    checks = {}

    names = ("potential_eV", "kinetic_eV", "speed_A_per_ps", "bond_ratio_mean", "bond_ratio_longest", "bond_ratio_shortest",
             "closest_pair_A")
    D = {k: np.full((n_steps + 1, S), np.nan) for k in names}
    M = {k: np.full((n_steps, S, 2), np.nan) for k in ("mistake_position_A", "mistake_momentum", "share_of_true_momentum",
                                                         "share_of_true_displacement")}
    O = {k: np.full((n_steps, S, len(LAGS), 2), np.nan) for k in ("alike_position", "alike_momentum")}
    alive = np.ones(S, bool)
    alive_at = np.zeros((n_steps + 1, S), bool)
    broke_step, stretched_step = np.full(S, -1), np.full(S, -1)
    broke_why = [""] * S
    snap_q, snap_p, snap_steps = [], [], []
    hist = {}                                                                    # step -> {start: (e_q, e_p)}
    t0 = time.time()

    def kill(rows, k, why):
        for s in rows:
            alive[s], broke_step[s], broke_why[s] = False, k, why
            log(f"step {k} ({k * STRIDE_FS:.0f} fs): start {s} ({z['split'][s]} {z['molecule'][s]}) stops: {why}", flush=True)

    def save(k_done):
        np.savez_compressed(os.path.join(out_dir, "rollout.tmp.npz"), steps_done=k_done, stride_fs=STRIDE_FS, numbers=numbers,
                            split=z["split"], molecule=z["molecule"], alive_at=alive_at, broke_step=broke_step,
                            broke_why=np.array(broke_why), stretched_step=stretched_step, snap_steps=np.array(snap_steps),
                            snap_q=np.array(snap_q, np.float32).reshape(-1, S, nmax, 3), snap_p=np.array(snap_p, np.float32).reshape(-1, S, nmax, 3),
                            **{f"state_{k}": v for k, v in D.items()}, **M, **O)
        os.replace(os.path.join(out_dir, "rollout.tmp.npz"), os.path.join(out_dir, "rollout.npz"))

        def mean(a):                                                             # mean over the starts that have a value
            fin = np.isfinite(a)
            tot, cnt = np.where(fin, a, 0.0).sum(1), fin.sum(1)
            return [float(t / c) if c > 0 else None for t, c in zip(tot, cnt)]

        def pooled(num, rows):                                                   # sum of an energy / sum of 1.5 kB x atoms
            a = num[:, rows]
            fin = np.isfinite(a)
            tot, den = np.where(fin, a, 0.0).sum(1), (fin * unit[rows][None]).sum(1)
            return [float(t / d) if d > 0 else None for t, d in zip(tot, den)]
        e = D["potential_eV"] + D["kinetic_eV"]
        summary = {"model": model_name, "starts": int(S), "steps_planned": int(n_steps), "steps_done": int(k_done),
                   "stride_fs": STRIDE_FS, "checks": checks, "seconds": time.time() - t0, "groups": {}}
        for gname, gsplit in GROUPS.items():
            g = np.flatnonzero(z["split"] == gsplit)
            if len(g) == 0:
                continue
            summary["groups"][gname] = {
                "starts": int(len(g)), "starts_still_followed": alive_at[:, g].sum(1).tolist(),
                "broke": [{"start": int(s), "molecule": str(z["molecule"][s]), "atoms": int(n_at[s]), "step": int(broke_step[s]),
                           "time_fs": float(broke_step[s] * STRIDE_FS), "why": broke_why[s]} for s in g if broke_step[s] >= 0],
                "first_bond_beyond_1.5_times_its_start_length_fs": [float(stretched_step[s] * STRIDE_FS) for s in g if stretched_step[s] >= 0],
                "pooled_over_followed_starts": {"total_energy_change_K": pooled(e - e[0], g),
                                                "kinetic_energy_change_K": pooled(D["kinetic_eV"] - D["kinetic_eV"][0], g),
                                                "temperature_K": pooled(D["kinetic_eV"], g)},
                "mean_over_followed_starts": {k: mean(D[k][:, g]) for k in names[2:]},
                "mean_at_measured_steps": {
                    **{f"{k}_{c}": mean(v[:, g, j]) for k, v in M.items() for j, c in enumerate(CLASSES)},
                    **{f"{k}_{c}_lag{lag}": mean(v[:, g, i, j]) for k, v in O.items() for i, lag in enumerate(LAGS)
                       for j, c in enumerate(CLASSES)}}}
        with open(os.path.join(out_dir, "summary.tmp.json"), "w") as f:
            json.dump(summary, f, allow_nan=False)
        os.replace(os.path.join(out_dir, "summary.tmp.json"), os.path.join(out_dir, "summary.json"))

    k = 0
    try:
        for k in range(n_steps + 1):
            idx = [s for s in range(S) if alive[s]]
            if not idx:
                log(f"step {k}: no molecule is followed any more", flush=True)
                break
            # the state
            exact([(starts[s], Q[s], P[s]) for s in idx], 0)
            pot = np.array(exact.last_energies, float)
            kill([s for s, v in zip(idx, pot) if not np.isfinite(v)], k, "no energy for the model's state")
            for s, v in zip(idx, pot):
                if not alive[s]:
                    continue
                alive_at[k, s] = True
                D["potential_eV"][k, s] = v
                D["kinetic_eV"][k, s] = ((P[s] ** 2).sum(-1) / (2 * mass[s])).sum()
                D["speed_A_per_ps"][k, s] = np.linalg.norm(P[s].sum(0) - P0[s]) / mass[s].sum() * FS * 1000.0
                i, j = bonds[s]
                if len(i):                                                           # a molecule without a bond has no bond values
                    ratio = np.linalg.norm(Q[s][i] - Q[s][j], axis=-1) / L0[s]
                    D["bond_ratio_mean"][k, s], D["bond_ratio_longest"][k, s], D["bond_ratio_shortest"][k, s] = ratio.mean(), ratio.max(), ratio.min()
                    if stretched_step[s] < 0 and ratio.max() > 1.5:
                        stretched_step[s] = k
                d = np.linalg.norm(Q[s][:, None] - Q[s][None], axis=-1)
                D["closest_pair_A"][k, s] = d[np.triu_indices(len(d), 1)].min()
            kill([s for s in idx if alive[s] and D["bond_ratio_longest"][k, s] > 2.0], k, "a bond is more than twice its starting length")
            kill([s for s in idx if alive[s] and D["closest_pair_A"][k, s] < 0.5], k, "two atoms are closer than 0.5 A")
            idx = [s for s in idx if alive[s]]
            if k % snap_every == 0:
                sq, sp = np.full((S, nmax, 3), np.nan, np.float32), np.full((S, nmax, 3), np.nan, np.float32)
                for s in idx:
                    sq[s, :n_at[s]], sp[s, :n_at[s]] = Q[s], P[s]
                snap_q.append(sq); snap_p.append(sp); snap_steps.append(k)
            if k == n_steps or not idx:
                break
            # the model's step
            Fq, Fp = F([(starts[s], Q[s], P[s]) for s in idx])
            fin = [bool(np.isfinite(a).all() and np.isfinite(b).all()) for a, b in zip(Fq, Fp)]
            if k == 0 and "model_dq" in z:
                first = float(np.max(np.array([np.abs((Fq[j] - xq[1, s, :n_at[s]]) - z["model_dq"][1, s, :n_at[s]]).max()
                                               for j, s in enumerate(idx)]))) if all(fin) else float("inf")
                checks["first_model_step_against_saved_rollout_largest_gap_A"] = float(first) if np.isfinite(first) else None
                checks["first_model_step_equals_saved_rollout"] = bool(np.isfinite(first) and first < 1e-4)
                log(f"check 1: the model's first step against the saved rollout, largest gap {first:.1e} A  {'PASS' if first < 1e-4 else 'FAIL'}", flush=True)
            # the exact step from the same state, and the model's mistake there
            if is_measured(k, every_first, block, block_every):
                Gq, Gp = exact([(starts[s], Q[s], P[s]) for s in idx], RAW_PER_STEP)
                if k == 0:
                    gap = float(np.max(np.array([np.linalg.norm(Gq[j] - xq[1, s, :n_at[s]], axis=-1).max() for j, s in enumerate(idx)])))
                    checks["exact_step_against_saved_truth_largest_distance_A"] = float(gap) if np.isfinite(gap) else None
                    checks["exact_step_reproduces_saved_truth"] = bool(np.isfinite(gap) and gap < 1e-4)
                    log(f"check 2: one exact step against the saved truth, largest distance {gap:.1e} A  {'PASS' if gap < 1e-4 else 'FAIL'}", flush=True)
                hist[k] = {}
                for j, s in enumerate(idx):
                    if not (fin[j] and np.isfinite(Gq[j]).all() and np.isfinite(Gp[j]).all()):
                        continue
                    eq, ep = Fq[j] - Gq[j], Fp[j] - Gp[j]
                    hist[k][s] = (eq, ep)
                    for c, mask in enumerate(cls[s]):
                        if not mask.any():
                            continue
                        a, b = eq[mask], ep[mask]
                        M["mistake_position_A"][k, s, c] = np.sqrt((a ** 2).sum(-1).mean())
                        M["mistake_momentum"][k, s, c] = np.sqrt((b ** 2).sum(-1).mean())
                        M["share_of_true_momentum"][k, s, c] = (Fp[j][mask] * Gp[j][mask]).sum() / (Gp[j][mask] ** 2).sum()
                        gd, fd = (Gq[j] - Q[s])[mask], (Fq[j] - Q[s])[mask]
                        M["share_of_true_displacement"][k, s, c] = (fd * gd).sum() / (gd ** 2).sum()
                        for li, lag in enumerate(LAGS):
                            if k - lag in hist and s in hist[k - lag]:
                                pq, pp = hist[k - lag][s][0][mask], hist[k - lag][s][1][mask]
                                O["alike_position"][k, s, li, c] = (a * pq).sum() / np.sqrt((a ** 2).sum() * (pq ** 2).sum())
                                O["alike_momentum"][k, s, li, c] = (b * pp).sum() / np.sqrt((b ** 2).sum() * (pp ** 2).sum())
                for old in [j for j in hist if j < k - max(LAGS)]:
                    del hist[old]
            kill([s for j, s in enumerate(idx) if not fin[j]], k, "the model returned a value that is not a number")
            for j, s in enumerate(idx):
                if alive[s]:
                    Q[s], P[s] = Fq[j], Fp[j]
            if (k + 1) % save_every == 0:
                save(k + 1)
                now = np.isfinite(D["kinetic_eV"][k])
                e_now = ((D["potential_eV"][k] + D["kinetic_eV"][k] - D["potential_eV"][0] - D["kinetic_eV"][0])[now]).sum() / unit[now].sum()
                log(f"step {k + 1} ({(k + 1) * STRIDE_FS / 1000:.2f} ps): {int(alive.sum())} of {S} molecules followed; temperature "
                    f"{D['kinetic_eV'][k][now].sum() / unit[now].sum():.0f} K; total energy change {e_now:+.1f} K per atom; "
                    f"{time.time() - t0:.0f} s", flush=True)
    finally:                                                                     # also after a failure: keep what there is
        save(min(k, n_steps))
    log(f"finished: {int(alive.sum())} of {S} molecules followed to the end; {time.time() - t0:.0f} s", flush=True)
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("config")
    ap.add_argument("--traj", required=True, help="trajectories.npz of R04: the starts and the saved truth")
    ap.add_argument("--train_xyz", default="data/organic8/train.xyz")
    ap.add_argument("--test_xyz", default="data/organic8/test.xyz")
    ap.add_argument("--n_steps", type=int, default=625)
    ap.add_argument("--every_first", type=int, default=32)
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--block_every", type=int, default=16)
    ap.add_argument("--save_every", type=int, default=25)
    ap.add_argument("--worker_python", default="/storage3/lauren/code/flashmd/.venv/bin/python")
    ap.add_argument("--worker_gpus", default="", help="comma-separated graphics cards for the exact-dynamics workers; empty = inherit")
    ap.add_argument("--workers_per_gpu", type=int, default=3)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    from energy_saved_organic import read_cells
    from eval.rollout_error_organic import Exact, make_F
    os.makedirs(args.out_dir, exist_ok=True)
    with np.load(args.traj, allow_pickle=False) as f:
        z = {k: f[k] for k in ("numbers", "split", "molecule", "frame", "stride_fs", "truth_q", "truth_p", "model_dq")}
    assert float(z["stride_fs"]) == STRIDE_FS
    cells = read_cells(z, args.train_xyz, args.test_xyz)
    print(f"boxes read for {len(cells)} starts", flush=True)
    gpus = [int(g) for g in args.worker_gpus.split(",")] if args.worker_gpus else [None]
    exact = Exact(args.worker_python, gpus, args.workers_per_gpu, args.out_dir, chunk=1, timeout=300.0)
    try:
        import torch
        F, _ = make_F(args.model, args.config, "cuda" if torch.cuda.is_available() else "cpu")
        checks = run(z, cells, F, exact, args.out_dir, args.n_steps, args.every_first, args.block, args.block_every, args.save_every,
                     model_name=args.model)
    finally:
        exact.close()
    sys.exit(0 if all(v for v in checks.values() if isinstance(v, bool)) else 1)


if __name__ == "__main__":
    main()
