"""
R07: roll a water model out for a long time with no corrections and record when and how it stops
behaving like the liquid. See experiments/R07/card.md.

At long times the model's path cannot be compared with the true path (any two paths of the liquid
separate). Everything recorded here stays meaningful however long the rollout is:

  state     quantities of the model's state m[k] that need no reference path: total energy (kinetic
            + q-TIP4P/f potential; exact dynamics would keep it constant), the temperature of all
            atoms, of H, of O and of the three kinds of motion, bond lengths and angle (mean, spread,
            longest and shortest bond), nearest-neighbour distances, total momentum
            (eval/breakdown_water.state_quantities, reviewed in R05 and R08).
  mistake   at "measured" steps, one exact 16 fs step G(m[k]) from the model's own state, and the
            model's one-step mistake there: e[k] = F(m[k]) - G(m[k]). Recorded per start and element
            (H, O), for positions and momenta: its root mean square size; how alike it is to the
            mistakes 1, 2 and 3 steps earlier (sum over atoms of e[k] . e[k-j], divided by the
            sizes: 0 = unrelated, 1 = identical); and the share of the true step present in the
            model's step, sum(F . G) / sum(G . G) for momenta, and the same for the displacement
            from m[k] (1 if the mistake is unrelated to the motion; below 1 if the model returns
            less of it).
            Measured steps: every step for the first --every_first steps, afterwards the first
            --block steps of every --block_every steps.
  breaking  a start stops being followed, with the step and the reason recorded, when the model
            returns a value that is not a number, when the force field gives no energy for the
            model's state, or when exact dynamics fails from it. Until then nothing is corrected.

Starts: the starts of the R02 file at --start_fs (one per test run). For the first 512 fs the same
state quantities are computed for the saved exact trajectory from the same starts, as a reference.

Checks, printed with PASS or FAIL:
  1. the model's first step here equals the saved first step of the R02 rollout (when the model is
     the R02 model): the model and the starts are the same;
  2. one exact step from the start equals the saved truth at step 1 (largest distance below 1e-6 A);
  3. the saved truth keeps its total energy over 512 fs (largest change below 0.5 K per atom in
     units of energy per atom / 1.5 kB).

Everything is saved every --save_every steps (rollout.npz, summary.json).

  python eval/long_rollout_water.py results/runs/flashmd_water16_scratch/model.pt configs/flashmd_water16_scratch.yaml \
      --traj results/eval/r02/trajectories.npz --out_dir results/eval/r07/main
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_water import KB, internal, state_quantities  # noqa: E402

STRIDE_FS = 16.0
LAGS = (1, 2, 3)


def is_measured(k, every_first, block, block_every):
    return k < every_first or (k % block_every) < block


def describe(Q, P, masses, cell):
    """Q, P (S, N, 3) -> dict of (S,) arrays: the state quantities of each box. A box that cannot be described gives NaN."""
    S, N = Q.shape[:2]
    n = N // 3
    m = masses[:3]

    def one(q, p):
        x, y = q.reshape(1, -1, n, 3, 3), p.reshape(1, -1, n, 3, 3)
        d = state_quantities(x, y, m, masses, cell)
        bonds, _ = internal(x)
        d["bond_longest_A"], d["bond_shortest_A"] = bonds.max((-1, -2)), bonds.min((-1, -2))
        return {k: v[0] for k, v in d.items()}
    try:
        with np.errstate(all="ignore"):
            return one(Q, P)
    except Exception:  # noqa: BLE001   one box broke the computation for all: do them one at a time
        out = None
        rows = []
        for s in range(S):
            try:
                with np.errstate(all="ignore"):
                    rows.append(one(Q[s:s + 1], P[s:s + 1]))
            except Exception:  # noqa: BLE001
                rows.append(None)
        keys = next(r for r in rows if r is not None).keys() if any(r is not None for r in rows) else []
        out = {k: np.array([r[k][0] if r is not None else np.nan for r in rows]) for k in keys}
        return out


def finite_or_none(x):
    return float(x) if np.isfinite(x) else None


def kinetic(P, masses):
    return ((P ** 2).sum(-1) / (2 * masses)).sum(-1)


def run(z, F, exact, out_dir, start_fs=0.0, n_steps=1250, every_first=64, block=4, block_every=16, save_every=25,
        snap_every=10, model_name="", log=print):
    """z: arrays of the R02 file. F(Q, P) -> (Q1, P1): one model step for a batch. exact: step(Q, P) and energy(Q)."""
    numbers, cell, masses = z["numbers"], z["cell"].astype(float), z["masses"].astype(float)
    sel = np.flatnonzero(np.isclose(z["start_fs"], start_fs))
    xq, xp = z["truth_q"][:, sel], z["truth_p"][:, sel]                         # (T0, S, N, 3) the saved truth of these starts
    T0, S, N = xq.shape[:3]
    is_h = numbers == 1
    el = (is_h, ~is_h)
    unit = N * 1.5 * KB
    checks = {}

    # reference: the saved exact trajectory of the same starts (first 512 fs)
    ref = {"potential_eV": exact.energy(xq.reshape(T0 * S, N, 3)).reshape(T0, S), "kinetic_eV": kinetic(xp, masses)}
    d = describe(xq.reshape(T0 * S, N, 3), xp.reshape(T0 * S, N, 3), masses, cell)
    ref.update({k: v.reshape(T0, S) for k, v in d.items()})
    e_ref = ref["potential_eV"] + ref["kinetic_eV"]
    drift = float(np.abs(e_ref - e_ref[0]).max() / unit)
    checks["truth_total_energy_largest_change_K"] = finite_or_none(drift)
    checks["truth_keeps_its_total_energy"] = bool(np.isfinite(drift) and drift < 0.5)
    log(f"check 3: the saved truth keeps its total energy, largest change {drift:.3f} K per atom  "
        f"{'PASS' if checks['truth_keeps_its_total_energy'] else 'FAIL'}", flush=True)
    gq, gp, ok = exact.step(xq[0], xp[0])
    gap = float(np.linalg.norm(gq - xq[1], axis=-1).max()) if ok.all() else float("inf")
    checks["exact_step_against_saved_truth_largest_distance_A"] = finite_or_none(gap)
    checks["exact_step_reproduces_saved_truth"] = bool(gap < 1e-6)
    log(f"check 2: one exact step against the saved truth, largest distance {gap:.1e} A  {'PASS' if gap < 1e-6 else 'FAIL'}", flush=True)

    keys = list(ref.keys())
    D = {k: np.full((n_steps + 1, S), np.nan) for k in keys}
    M = {k: np.full((n_steps, S, 2), np.nan) for k in ("mistake_position_A", "mistake_momentum", "share_of_true_momentum",
                                                         "share_of_true_displacement")}
    O = {k: np.full((n_steps, S, len(LAGS), 2), np.nan) for k in ("alike_position", "alike_momentum")}
    alive = np.ones(S, bool)
    alive_at = np.zeros((n_steps + 1, S), bool)
    broke_step = np.full(S, -1)
    broke_why = [""] * S
    snaps_q, snaps_p, snap_steps = [], [], []
    hist = {}                                                                    # step -> (e_q, e_p), (S, N, 3) with NaN rows
    Q, P = xq[0].copy(), xp[0].copy()
    t0 = time.time()

    def with_retry(fn, *a):
        """exact.energy or exact.step. If the pool reached its time limit, every state of the call came back as failed
        whatever its own condition: repeat the call once with the fresh pool. Returns (result, limit reached twice)."""
        before = getattr(exact, "timeouts", 0)
        out = fn(*a)
        if getattr(exact, "timeouts", 0) > before:
            log("the exact-dynamics processes gave no answer within the time limit; the call is repeated once", flush=True)
            out = fn(*a)
        return out, getattr(exact, "timeouts", 0) > before + 1

    def kill(rows, k, why):
        for s in rows:
            alive[s], broke_step[s], broke_why[s] = False, k, why
            log(f"step {k} ({k * STRIDE_FS:.0f} fs): start {s} stops: {why}", flush=True)

    def save(k_done):
        np.savez_compressed(os.path.join(out_dir, "rollout.npz"), steps_done=k_done, stride_fs=STRIDE_FS, start_rows=sel,
                            alive_at=alive_at, broke_step=broke_step, broke_why=np.array(broke_why),
                            snap_steps=np.array(snap_steps), snap_q=np.array(snaps_q, np.float32), snap_p=np.array(snaps_p, np.float32),
                            **{f"state_{k}": v for k, v in D.items()}, **{f"ref_{k}": v for k, v in ref.items()},
                            **M, **O)
        n_alive = alive_at.sum(1)

        def mean(a):                                                             # mean over the starts that have a value
            fin = np.isfinite(a)
            tot, cnt = np.where(fin, a, 0.0).sum(1), fin.sum(1)
            return [float(t / c) if c > 0 else None for t, c in zip(tot, cnt)]
        e = (D["potential_eV"] + D["kinetic_eV"])
        summary = {"model": model_name, "starts": int(S), "steps_planned": int(n_steps), "steps_done": int(k_done),
                   "stride_fs": STRIDE_FS, "starts_still_followed": n_alive.tolist(),
                   "broke": [{"start": int(s), "step": int(broke_step[s]), "time_fs": float(broke_step[s] * STRIDE_FS), "why": broke_why[s]}
                             for s in range(S) if broke_step[s] >= 0],
                   "mean_over_starts": {"total_energy_change_K": mean((e - e[0]) / unit),
                                        **{k: mean(v) for k, v in D.items() if k not in ("potential_eV", "kinetic_eV")}},
                   "mean_over_starts_at_measured_steps": {
                       **{f"{k}_{name}": mean(v[:, :, j]) for k, v in M.items() for j, name in enumerate(("H", "O"))},
                       **{f"{k}_{name}_lag{lag}": mean(v[:, :, i, j]) for k, v in O.items() for i, lag in enumerate(LAGS)
                          for j, name in enumerate(("H", "O"))}},
                   "reference_truth_first_steps": {"total_energy_change_K": mean((e_ref - e_ref[0]) / unit),
                                                   **{k: mean(v) for k, v in ref.items() if k not in ("potential_eV", "kinetic_eV")}},
                   "checks": checks, "seconds": time.time() - t0}
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, allow_nan=False)

    for k in range(n_steps + 1):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            log(f"step {k}: no start is followed any more", flush=True)
            break
        # the state
        pot, limit = with_retry(exact.energy, Q[idx])
        kill(idx[~np.isfinite(pot)], k, "no answer from the exact-dynamics processes within the time limit (not a property of the state)"
             if limit else "the force field gives no energy for the model's state")
        idx, pot = idx[np.isfinite(pot)], pot[np.isfinite(pot)]
        if len(idx) == 0:
            break
        alive_at[k, idx] = True
        D["potential_eV"][k, idx], D["kinetic_eV"][k, idx] = pot, kinetic(P[idx], masses)
        for name, v in describe(Q[idx], P[idx], masses, cell).items():
            D[name][k, idx] = v
        if k % snap_every == 0:
            sq, sp = np.full((S, N, 3), np.nan, np.float32), np.full((S, N, 3), np.nan, np.float32)
            sq[idx], sp[idx] = Q[idx], P[idx]
            snaps_q.append(sq); snaps_p.append(sp); snap_steps.append(k)
        if k == n_steps:
            break
        # the model's step
        try:
            Q1, P1 = F(Q[idx], P[idx])
        except Exception as err:  # noqa: BLE001   one state broke the batch: take them one at a time
            log(f"step {k}: the model failed on the batch ({err!r}); taking the starts one at a time", flush=True)
            Q1, P1 = np.full(Q[idx].shape, np.nan), np.full(P[idx].shape, np.nan)
            for j in range(len(idx)):
                try:
                    Q1[j:j + 1], P1[j:j + 1] = F(Q[idx[j]:idx[j] + 1], P[idx[j]:idx[j] + 1])
                except Exception:  # noqa: BLE001
                    pass
        fin = np.isfinite(Q1).all((1, 2)) & np.isfinite(P1).all((1, 2))
        if k == 0 and "model_dq" in z:
            first = float(np.abs((Q1 - xq[1][idx]) - z["model_dq"][1][sel][idx]).max()) if fin.all() else float("inf")
            checks["first_model_step_against_saved_rollout_largest_gap_A"] = finite_or_none(first)
            checks["first_model_step_equals_saved_rollout"] = bool(first < 1e-4)
            log(f"check 1: the model's first step against the saved rollout, largest gap {first:.1e} A  "
                f"{'PASS' if first < 1e-4 else 'FAIL (expected if this is not the model of the saved rollout)'}", flush=True)
        # the exact step from the same state, and the model's mistake there
        if is_measured(k, every_first, block, block_every):
            (Gq, Gp, ok), limit = with_retry(exact.step, Q[idx], P[idx])
            use = ok & fin
            eq, ep = np.full((S, N, 3), np.nan), np.full((S, N, 3), np.nan)
            eq[idx[use]], ep[idx[use]] = (Q1 - Gq)[use], (P1 - Gp)[use]
            rows = idx[use]
            for j, mask in enumerate(el):
                a, b = eq[rows][:, mask], ep[rows][:, mask]
                M["mistake_position_A"][k, rows, j] = np.sqrt((a ** 2).sum(-1).mean(-1))
                M["mistake_momentum"][k, rows, j] = np.sqrt((b ** 2).sum(-1).mean(-1))
                gpm, fpm = Gp[use][:, mask], P1[use][:, mask]
                M["share_of_true_momentum"][k, rows, j] = (fpm * gpm).sum((1, 2)) / (gpm ** 2).sum((1, 2))
                gd, fd = (Gq - Q[idx])[use][:, mask], (Q1 - Q[idx])[use][:, mask]
                M["share_of_true_displacement"][k, rows, j] = (fd * gd).sum((1, 2)) / (gd ** 2).sum((1, 2))
                for i, lag in enumerate(LAGS):
                    if k - lag in hist:
                        pq, pp = hist[k - lag][0][rows][:, mask], hist[k - lag][1][rows][:, mask]
                        with np.errstate(all="ignore"):
                            O["alike_position"][k, rows, i, j] = (a * pq).sum((1, 2)) / np.sqrt((a ** 2).sum((1, 2)) * (pq ** 2).sum((1, 2)))
                            O["alike_momentum"][k, rows, i, j] = (b * pp).sum((1, 2)) / np.sqrt((b ** 2).sum((1, 2)) * (pp ** 2).sum((1, 2)))
            hist[k] = (eq, ep)
            for old in [j for j in hist if j < k - max(LAGS)]:
                del hist[old]
            kill(idx[~ok & fin], k, "no answer from the exact-dynamics processes within the time limit (not a property of the state)"
                 if limit else "exact dynamics fails from the model's state")
        kill(idx[~fin], k, "the model returned a value that is not a number")
        live = alive[idx]
        Q[idx[live]], P[idx[live]] = Q1[live], P1[live]
        if (k + 1) % save_every == 0:
            save(k + 1)
            e_now = (D["potential_eV"][k] + D["kinetic_eV"][k] - D["potential_eV"][0] - D["kinetic_eV"][0]) / unit
            fin_e = np.isfinite(e_now)
            if fin_e.any():
                log(f"step {k + 1} ({(k + 1) * STRIDE_FS / 1000:.2f} ps): {int(alive.sum())} of {S} starts followed; temperature "
                    f"{D['temperature_all_atoms_K'][k][fin_e].mean():.1f} K; total energy change {e_now[fin_e].mean():+.2f} K per atom; "
                    f"{time.time() - t0:.0f} s", flush=True)
    save(min(k, n_steps))
    log(f"finished: {int(alive.sum())} of {S} starts followed to the end; {time.time() - t0:.0f} s", flush=True)
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("config")
    ap.add_argument("--traj", required=True, help="trajectories.npz of R02: the starts and the saved truth")
    ap.add_argument("--start_fs", type=float, default=0.0)
    ap.add_argument("--n_steps", type=int, default=1250)
    ap.add_argument("--every_first", type=int, default=64)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--block_every", type=int, default=16)
    ap.add_argument("--save_every", type=int, default=25)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    import shutil
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    from eval.exact_pool_water import ExactWater
    os.makedirs(args.out_dir, exist_ok=True)
    with np.load(args.traj, allow_pickle=False) as f:
        z = {k: f[k] for k in ("truth_q", "truth_p", "model_dq", "numbers", "cell", "masses", "run_of", "start_fs", "stride_fs")}
        saved_model = str(f["model"])
    exact = ExactWater(args.workers, z["numbers"], z["cell"], z["masses"])      # before torch is imported
    import torch
    from eval.eval_onestep import load_flashmd
    from eval.qtip4pf_ase import config_masses
    from eval.rollout_error_water import make_F
    from eval.rollout_water import check_order
    check_order(z["numbers"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_flashmd(args.model, STRIDE_FS, device)
    masses_z = config_masses(args.config)
    assert np.allclose(z["masses"], [masses_z[int(v)] for v in z["numbers"]]), "the masses of the config differ from those of the saved file"
    same = lambda a, b: os.path.basename(a) == os.path.basename(b) and \
        os.path.basename(os.path.dirname(os.path.abspath(a))) == os.path.basename(os.path.dirname(os.path.abspath(b)))   # noqa: E731
    if not same(args.model, saved_model):
        z.pop("model_dq")                                                        # check 1 only applies to the model of the saved rollout
        print(f"check 1 skipped: the saved rollout is of {saved_model}", flush=True)
    F = make_F(model, z["numbers"], z["cell"], z["masses"], device)
    try:
        checks = run(z, F, exact, args.out_dir, args.start_fs, args.n_steps, args.every_first, args.block, args.block_every,
                     args.save_every, model_name=args.model)
    finally:
        exact.close()
    sys.exit(0 if all(v for v in checks.values() if isinstance(v, bool)) else 1)


if __name__ == "__main__":
    main()
