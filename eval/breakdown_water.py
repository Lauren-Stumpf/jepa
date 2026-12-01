"""
R05: what is the error of a water rollout made of? See experiments/R05/card.md.

Reads a trajectories.npz written by eval/rollout_error_water.py (R01, R02, R03) and nothing else.
Needs numpy only, so it runs anywhere the file can be copied to. Nothing is simulated here.

For every step k the model's rollout (and the control rollouts named in --chains) is compared with
the exact trajectory ("truth") at the same step. Atoms are ordered O, H, H per molecule.

  1. spread     per element: root mean square, median and 90th percentile over atoms and starts of
                the distance from the true position (A), and of every 100 atoms how many lie in
                each of six bins of that distance.
  2. positions  per molecule the difference d = chain - truth of its three atoms is written as
                d = moved + turned + shape (exact for every atom), where
                  moved  = difference of the two centres of mass (the same vector for all 3 atoms),
                  turned = (R - 1) r_truth, with r_truth the true positions relative to the true
                           centre of mass and R the rotation that brings them closest to the
                           chain's molecule (mass-weighted least squares, Kabsch),
                  shape  = what is left: chain positions relative to their centre of mass, minus
                           R r_truth.
                Reported per element as root mean square sizes (A), with the ratio
                (moved^2 + turned^2 + shape^2) / total^2 to show how well the squares add up.
                Also: the angle of R (degrees), and the errors of the two bond lengths and of the
                H-O-H angle.
  3. momenta    the momenta of a molecule are split into whole-molecule movement (centre of mass),
                rigid turning about the centre of mass, and the rest (vibration). The kinetic
                energies of the three add up exactly. Applied to (a) each state, giving a
                temperature for each kind of motion, and (b) the difference chain - truth of the
                momenta (with the true geometry), giving a "temperature of the difference":
                0 = identical; on average twice the true temperature if the chain's motion is
                unrelated to the true one and equally hot.
  4. state      quantities that need no reference path, for the truth and for each chain: bond
                length and angle (mean and spread), the three temperatures, the temperature of H,
                of O and of all atoms, total momentum (also as the speed of the whole box),
                distance from each O to the nearest other O and from each H to the nearest O of
                another molecule (mean and smallest).
  5. first step for each kind of motion, the share of the true motion present in the model's
                output after one step: sum(m v_model . v_truth) / sum(m v_truth . v_truth), both
                split with the true geometry. On average 1 if the model's mistake is unrelated to
                the true motion. Below 1: the model returns that motion smaller than it is, or
                with the wrong direction or timing. The kinetic energy of each kind of motion in
                the model's state over the true one tells the two apart.

Uncertainty: 95% interval from resampling the runs (the starts of one run are not independent).
Chains that were saved with several copies per start (flip, random) are read at their first copy.

  python eval/breakdown_water.py --selftest
  python eval/breakdown_water.py --traj results/eval/r02/trajectories.npz \
      --summary results/eval/r02/summary.json --out results/eval/r05/breakdown.json
"""

import argparse
import json
import os
import sys

import numpy as np

KB = 8.617333262e-5          # Boltzmann constant, eV/K. Momenta are in ASE units: p^2 / (2 m) is in eV with m in amu.
FS = 0.09822694788464063     # one femtosecond in ASE time units: a velocity p / m in ASE units, times FS, is in A per fs
BIN_EDGES_A = [0.0, 0.025, 0.05, 0.1, 0.2, 0.4]     # bins of the distance from the truth; the last bin is "0.4 A or more"


def atoms_per_100(a):
    """a [T, n] distances (A) -> [T, 6]: of every 100 atoms, how many fall in each bin of BIN_EDGES_A."""
    edges = np.array(BIN_EDGES_A + [np.inf])
    return np.stack([((a >= lo) & (a < hi)).mean(-1) * 100.0 for lo, hi in zip(edges[:-1], edges[1:])], -1)


# ---------------------------------------------------------------- splits of one molecule

def centre(x, m):
    """Centre of mass. x [..., 3 atoms, 3], m [3] -> [..., 1, 3]."""
    return (x * m[:, None]).sum(-2, keepdims=True) / m.sum()


def split_positions(xt, xc, m):
    """xt: true molecule, xc: the chain's molecule, both [..., 3 atoms, 3]; m [3].
    Returns moved [..., 1, 3], turned [..., 3, 3], shape [..., 3, 3], angle of the turn in degrees [...].
    xc - xt = moved + turned + shape for every atom."""
    ct, cc = centre(xt, m), centre(xc, m)
    rt, rc = xt - ct, xc - cc
    # rotation R that minimises sum_a m_a |R rt_a - rc_a|^2 (Kabsch): H = sum m rt rc^T = U S V^T, R = V D U^T
    H = np.einsum("a,...ai,...aj->...ij", m, rt, rc)
    U, _, Vt = np.linalg.svd(H)
    V, Ut = np.swapaxes(Vt, -1, -2), np.swapaxes(U, -1, -2)
    D = np.zeros(H.shape)
    D[..., 0, 0] = D[..., 1, 1] = 1.0
    D[..., 2, 2] = np.sign(np.linalg.det(V @ Ut))
    R = V @ D @ Ut
    rt_turned = np.einsum("...ij,...aj->...ai", R, rt)
    angle = np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)))
    return cc - ct, rt_turned - rt, rc - rt_turned, angle


def internal(x):
    """x [..., 3, 3] ordered O, H, H -> the two bond lengths [..., 2] (A) and the H-O-H angle [...] (degrees)."""
    b1, b2 = x[..., 1, :] - x[..., 0, :], x[..., 2, :] - x[..., 0, :]
    l1, l2 = np.linalg.norm(b1, axis=-1), np.linalg.norm(b2, axis=-1)
    cos = (b1 * b2).sum(-1) / (l1 * l2)
    return np.stack([l1, l2], -1), np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def split_momenta(x, p, m):
    """x, p [..., 3 atoms, 3]; m [3]. Velocities of the three kinds of motion, each [..., 3, 3]:
    whole-molecule movement (the same for the 3 atoms), rigid turning about the centre of mass, the rest.
    Their mass-weighted squares add up to the mass-weighted square of p / m."""
    r = x - centre(x, m)
    vcom = p.sum(-2, keepdims=True) / m.sum()
    v = p / m[:, None] - vcom
    L = (m[:, None] * np.cross(r, v)).sum(-2)                                   # angular momentum about the centre of mass
    r2 = (r ** 2).sum(-1)
    inertia = np.einsum("a,...a,ij->...ij", m, r2, np.eye(3)) - np.einsum("a,...ai,...aj->...ij", m, r, r)
    w = np.linalg.solve(inertia, L[..., None])[..., 0]
    vrot = np.cross(w[..., None, :], r)
    return np.broadcast_to(vcom, v.shape), vrot, v - vrot


def kinetic(v, m):
    """Kinetic energy (eV) of velocities v [..., 3 atoms, 3], summed over the atoms of each molecule -> [...]."""
    return 0.5 * (m[:, None] * v ** 2).sum((-1, -2))


def three_temperatures(x, p, m):
    """x, p [..., n_mol, 3, 3] -> temperatures (K) of whole-molecule movement, turning and vibration, each [...].
    Movement is measured relative to the box as a whole: the velocity of the whole box (total momentum / total mass)
    is removed first, which leaves 3 n_mol - 3 degrees of freedom. The true liquid has zero total momentum, so for it
    nothing is removed; a rolled-out model lets the box drift (R07), and that drift is not heat.
    Turning and vibration have 3 n_mol degrees of freedom each."""
    n = x.shape[-3]
    vc, vr, vv = split_momenta(x, p, m)
    vc = vc - vc.mean(-3, keepdims=True)          # every molecule has the same mass: the mean is the box's velocity
    return (2 * kinetic(vc, m).sum(-1) / (KB * (3 * n - 3)), 2 * kinetic(vr, m).sum(-1) / (KB * 3 * n),
            2 * kinetic(vv, m).sum(-1) / (KB * 3 * n))


def neighbours(x, box):
    """x [S, n_mol, 3, 3], box [3] (side lengths of the periodic box). For every start: mean and smallest distance
    from an O to the nearest other O, and from an H to the nearest O of another molecule. Each [S]."""
    S, n = x.shape[:2]
    O, Hy = x[:, :, 0], x[:, :, 1:].reshape(S, 2 * n, 3)
    d = O[:, :, None] - O[:, None]
    d -= box * np.round(d / box)
    oo = np.linalg.norm(d, axis=-1) + np.where(np.eye(n, dtype=bool), np.inf, 0.0)
    d = Hy[:, :, None] - O[:, None]
    d -= box * np.round(d / box)
    own = (np.arange(2 * n)[:, None] // 2) == np.arange(n)[None]
    oh = np.linalg.norm(d, axis=-1) + np.where(own, np.inf, 0.0)
    noo, noh = oo.min(-1), oh.min(-1)
    return noo.mean(-1), noo.min(-1), noh.mean(-1), noh.min(-1)


# ---------------------------------------------------------------- resampling of runs

class Runs:
    """Mean over starts with a 95% interval from resampling the runs. Every start has the same weight."""

    def __init__(self, run_of, n_boot, seed):
        runs = np.unique(run_of)
        self.member = (run_of[None, :] == runs[:, None]).astype(float)          # [R, S]
        rng = np.random.default_rng(seed)
        self.draws = rng.integers(0, len(runs), size=(n_boot, len(runs)))       # [B, R]

    def _sums(self, a):
        return a @ self.member.T                                                 # [..., S] -> [..., R]

    def mean(self, a, root=False):
        """a [T, S] -> dict of lists over T: value, low, high. root=True: square root of the mean (a holds squares)."""
        return self.ratio(a, np.ones_like(a), root)

    def ratio(self, num, den, root=False):
        """sum over starts of num / sum over starts of den, each [T, S] (or [S])."""
        num, den = np.atleast_2d(num), np.atleast_2d(den)
        N, Dn = self._sums(num), self._sums(den)                                 # [T, R]
        f = (lambda z: np.sqrt(np.maximum(z, 0.0))) if root else (lambda z: z)
        value = f(N.sum(-1) / Dn.sum(-1))
        b = f(N[:, self.draws].sum(-1) / Dn[:, self.draws].sum(-1))             # [T, B]
        lo, hi = np.percentile(b, [2.5, 97.5], axis=-1)
        return {"value": value.tolist(), "low": lo.tolist(), "high": hi.tolist()}


# ---------------------------------------------------------------- the analysis

def state_quantities(x, p, m, m_atoms, box):
    """x, p [T, S, n_mol, 3, 3]. Per-start values [T, S] of the quantities that describe a state."""
    T, S, n = x.shape[:3]
    bonds, angle = internal(x)                                                   # [T, S, n, 2], [T, S, n]
    tm, tr, tv = three_temperatures(x, p, m)
    pa = p.reshape(T, S, 3 * n, 3)
    is_h = (np.arange(3 * n) % 3) != 0
    ke_atom = (pa ** 2).sum(-1) / m_atoms                                        # p^2 / m = 2 x kinetic energy
    out = {
        "bond_length_mean_A": bonds.mean((-1, -2)), "bond_length_spread_A": bonds.reshape(T, S, -1).std(-1),
        "angle_mean_deg": angle.mean(-1), "angle_spread_deg": angle.std(-1),
        "temperature_movement_K": tm, "temperature_turning_K": tr, "temperature_vibration_K": tv,
        "temperature_H_K": ke_atom[..., is_h].sum(-1) / (3 * is_h.sum() * KB),
        "temperature_O_K": ke_atom[..., ~is_h].sum(-1) / (3 * (~is_h).sum() * KB),
        "temperature_all_atoms_K": ke_atom.sum(-1) / (3 * 3 * n * KB),
        "total_momentum_per_atom": np.linalg.norm(pa.sum(-2), axis=-1) / (3 * n),
        # the speed at which the whole box travels: total momentum / total mass, in A per picosecond
        "speed_of_the_whole_box_A_per_ps": np.linalg.norm(pa.sum(-2), axis=-1) / m_atoms.sum() * FS * 1000.0,
    }
    nb = [neighbours(x[t], box) for t in range(T)]
    for j, name in enumerate(["nearest_O_O_mean_A", "nearest_O_O_smallest_A", "nearest_H_O_mean_A", "nearest_H_O_smallest_A"]):
        out[name] = np.stack([nb[t][j] for t in range(T)])
    return out


def analyse(z, chains, n_boot, seed, log=print):
    numbers, m_atoms, box = z["numbers"], z["masses"].astype(float), z["cell"].astype(float)
    assert box.shape == (3,), "expected the three side lengths of an orthorhombic box"
    xq, xp = z["truth_q"], z["truth_p"]
    T, S, N = xq.shape[:3]
    n = N // 3
    assert (numbers.reshape(n, 3) == np.array([8, 1, 1])).all(), "atoms are not ordered O, H, H"
    m = m_atoms[:3]
    assert np.allclose(m_atoms.reshape(n, 3), m), "molecules do not all have the same masses"
    run_of = z["run_of"]
    runs = Runs(run_of, n_boot, seed)
    mol = lambda a: a.reshape(T, S, n, 3, 3)                                     # noqa: E731
    xt, pt = mol(xq), mol(xp)
    is_h = (np.arange(N) % 3) != 0
    el = {"H": is_h, "O": ~is_h}
    checks = {}

    bonds_t, _ = internal(xt)
    checks["atoms_ordered_O_H_H_and_true_bonds_below_1.3_A"] = bool(bonds_t.max() < 1.3)
    log(f"check 2: longest true bond {bonds_t.max():.3f} A  {'PASS' if bonds_t.max() < 1.3 else 'FAIL'}")

    out = {"starts": int(S), "runs": int(len(np.unique(run_of))), "steps": int(T - 1),
           "time_fs": (np.arange(T) * float(z["stride_fs"])).tolist(), "model": str(z["model"]), "chains": chains,
           "resamples": n_boot, "interval": "95% from resampling the runs", "bin_edges_A": BIN_EDGES_A,
           "spread": {}, "position_split": {}, "momentum_split": {}, "state": {}, "state_minus_truth": {},
           "first_step": {}}

    st_truth = state_quantities(xt, pt, m, m_atoms, box)
    out["state"]["truth"] = {k: runs.mean(v) for k, v in st_truth.items()}
    tm_t, tr_t, tv_t = (st_truth[k] for k in ("temperature_movement_K", "temperature_turning_K", "temperature_vibration_K"))
    worst_add, worst_ke = 0.0, 0.0

    for c in chains:
        dq = z[f"{c}_dq"][:, :S].astype(float)                                   # first copy of each start
        dp = z[f"{c}_dp"][:, :S].astype(float)
        # "one" and "half" are saved as NaN at step 0 (they are defined from step 1); every chain starts on the truth
        assert np.isfinite(dq[1:]).all() and np.isfinite(dp[1:]).all(), f"{c}: non-finite values after step 0"
        if np.isnan(dq[0]).all() and np.isnan(dp[0]).all():
            log(f"{c}: undefined at step 0 in the file, read as starting on the truth")
            dq[0], dp[0] = 0.0, 0.0
        assert (dq[0] == 0).all() and (dp[0] == 0).all(), f"{c}: does not start on the truth"
        dist = np.linalg.norm(dq, axis=-1)                                       # [T, S, N]

        # 1. spread over atoms
        sp = {}
        for e, mask in el.items():
            a = dist[..., mask].reshape(T, -1)
            sq = np.sort(a ** 2, axis=-1)
            top = max(1, int(round(0.05 * a.shape[1])))
            with np.errstate(invalid="ignore", divide="ignore"):
                share = sq[:, -top:].sum(-1) / sq.sum(-1)
            sp[e] = {"root_mean_square_A": np.sqrt((a ** 2).mean(-1)).tolist(), "median_A": np.median(a, -1).tolist(),
                     "nine_in_ten_below_A": np.percentile(a, 90, axis=-1).tolist(),
                     "share_of_atoms_beyond_0.5_A": (a > 0.5).mean(-1).tolist(),
                     "atoms_per_100_in_bins": atoms_per_100(a).tolist(),
                     "share_of_squared_error_in_the_worst_1_in_20": np.nan_to_num(share).tolist()}
        out["spread"][c] = sp

        # 2. positions: moved, turned, shape
        xc, pc = xt + mol(dq), pt + mol(dp)
        moved, turned, shape, angle = split_positions(xt, xc, m)
        worst_add = max(worst_add, float(np.abs(moved + turned + shape - mol(dq)).max()))
        ps = {}
        for e, sl in (("H", slice(1, 3)), ("O", slice(0, 1))):
            parts = {"total": mol(dq)[..., sl, :], "moved": np.broadcast_to(moved, turned.shape)[..., sl, :],
                     "turned": turned[..., sl, :], "shape": shape[..., sl, :]}
            msq = {k: (v ** 2).sum(-1).mean((-1, -2)) for k, v in parts.items()}     # [T, S] mean square per start
            ps[e] = {k + "_A": runs.mean(v, root=True) for k, v in msq.items()}
            tot = msq["total"].mean(-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                ps[e]["three_squares_over_total_square"] = np.nan_to_num(
                    (msq["moved"] + msq["turned"] + msq["shape"]).mean(-1) / tot).tolist()
        bonds_c, angle_c = internal(xc)
        ps["turn_angle_deg_root_mean_square"] = runs.mean((angle ** 2).mean(-1), root=True)
        ps["turn_angle_deg_median"] = np.median(angle.reshape(T, -1), -1).tolist()
        ps["bond_length_error_A_root_mean_square"] = runs.mean(((bonds_c - bonds_t) ** 2).mean((-1, -2)), root=True)
        ps["bond_angle_error_deg_root_mean_square"] = runs.mean(((angle_c - internal(xt)[1]) ** 2).mean(-1), root=True)
        out["position_split"][c] = ps

        # 3. momenta: the difference chain - truth, split with the true geometry, as temperatures
        vc, vr, vv = split_momenta(xt, mol(dp), m)
        kc, kr, kv = kinetic(vc, m).sum(-1), kinetic(vr, m).sum(-1), kinetic(vv, m).sum(-1)      # [T, S]
        ktot = (mol(dp) ** 2 / (2 * m[:, None])).sum((-1, -2, -3))
        worst_ke = max(worst_ke, float(np.abs(kc + kr + kv - ktot).max() / max(ktot.max(), 1e-30)))
        out["momentum_split"][c] = {
            "difference_movement_K": runs.mean(2 * kc / (KB * (3 * n - 3))),
            "difference_turning_K": runs.mean(2 * kr / (KB * 3 * n)),
            "difference_vibration_K": runs.mean(2 * kv / (KB * 3 * n)),
            "unrelated_would_be_K": {"movement": (2 * tm_t.mean(-1)).tolist(), "turning": (2 * tr_t.mean(-1)).tolist(),
                                     "vibration": (2 * tv_t.mean(-1)).tolist()}}

        # 4. the state of the chain, and its difference from the truth at the same step
        st = state_quantities(xc, pc, m, m_atoms, box)
        out["state"][c] = {k: runs.mean(v) for k, v in st.items()}
        out["state_minus_truth"][c] = {k: runs.mean(v - st_truth[k]) for k, v in st.items()}

        # 5. after the first step: share of the true motion present in the chain's output. Both sets of momenta are
        #    split with the TRUE geometry, so that a wrong position alone cannot move the number. Next to it, the
        #    kinetic energy of each kind of motion in the chain's state (its own geometry) over the true one: a share
        #    below 1 with an energy ratio near 1 is a wrong direction or timing; both below 1 is a motion made smaller.
        if T > 1:
            fs = {}
            kinds_c, kinds_t = split_momenta(xt[1], pc[1], m), split_momenta(xt[1], pt[1], m)
            own_c = split_momenta(xc[1], pc[1], m)
            for name, a, b, o in zip(("movement", "turning", "vibration"), kinds_c, kinds_t, own_c):
                num = (m[:, None] * a * b).sum((-1, -2, -3))                     # [S]
                den = (m[:, None] * b * b).sum((-1, -2, -3))
                fs[f"share_of_true_{name}_present"] = {k: v[0] for k, v in runs.ratio(num, den).items()}
                fs[f"kinetic_energy_of_{name}_chain_over_truth"] = {k: v[0] for k, v in runs.ratio(
                    kinetic(o, m).sum(-1), kinetic(b, m).sum(-1)).items()}
            step_t, step_c = (xq[1] - xq[0]), (xq[1] + dq[1] - xq[0])
            p_t, p_c = xp[1], xp[1] + dp[1]
            for e, mask in el.items():
                fs[f"share_of_true_displacement_present_{e}"] = {k: v[0] for k, v in runs.ratio(
                    (step_c * step_t)[:, mask].sum((-1, -2)), (step_t ** 2)[:, mask].sum((-1, -2))).items()}
                fs[f"share_of_true_momentum_present_{e}"] = {k: v[0] for k, v in runs.ratio(
                    (p_c * p_t)[:, mask].sum((-1, -2)), (p_t ** 2)[:, mask].sum((-1, -2))).items()}
            out["first_step"][c] = fs

    checks["three_position_parts_add_up_largest_gap_A"] = worst_add
    checks["three_kinetic_energies_add_up_largest_relative_gap"] = worst_ke
    ok3 = worst_add < 1e-9 and worst_ke < 1e-9
    checks["parts_add_up"] = bool(ok3)
    log(f"check 3: position parts add up to within {worst_add:.1e} A, kinetic energies to within {worst_ke:.1e}  "
        f"{'PASS' if ok3 else 'FAIL'}")
    out["checks"] = checks
    return out


def compare_with_summary(out, summary_path, log=print):
    """Check 4: the root mean square error of the model computed here equals the one in the rollout's summary."""
    with open(summary_path) as f:
        s = json.load(f)
    ref = np.array(s["position_error_share_of_distance_moved"]["model"]["absolute"], dtype=float)    # [T, (H, O)]
    assert s["elements"] == ["H", "O"]
    here = np.stack([out["spread"]["model"]["H"]["root_mean_square_A"], out["spread"]["model"]["O"]["root_mean_square_A"]], -1)
    gap = float(np.abs(here - ref).max())
    ok = gap < 1e-6
    out["checks"]["model_error_matches_rollout_summary_largest_gap_A"] = gap
    out["checks"]["model_error_matches_rollout_summary"] = bool(ok)
    log(f"check 4: model error against the rollout's summary, largest gap {gap:.1e} A  {'PASS' if ok else 'FAIL'}")


# ---------------------------------------------------------------- built-in test on made-up molecules

def rotation(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def selftest():
    rng = np.random.default_rng(0)
    m = np.array([15.9994, 1.00794, 1.00794])
    th = np.radians(104.5) / 2
    mol0 = np.array([[0, 0, 0], [0.96 * np.sin(th), 0.96 * np.cos(th), 0], [-0.96 * np.sin(th), 0.96 * np.cos(th), 0]])
    ok = True

    def report(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {name}: {'PASS' if cond else 'FAIL'}")

    # a molecule in a random orientation, then only moved, only turned, only stretched
    xt = mol0 @ rotation(rng.normal(size=3), 73.0).T + rng.normal(size=3)
    shift = np.array([0.3, -0.2, 0.1])
    mv, tu, sh, ang = split_positions(xt, xt + shift, m)
    report("only moved", np.allclose(mv, shift) and np.abs(tu).max() < 1e-12 and np.abs(sh).max() < 1e-12 and ang < 1e-5)
    R = rotation(rng.normal(size=3), 30.0)
    c = centre(xt, m)
    xr = (xt - c) @ R.T + c
    mv, tu, sh, ang = split_positions(xt, xr, m)
    report("only turned", np.abs(mv).max() < 1e-12 and np.abs(sh).max() < 1e-12 and abs(ang - 30.0) < 1e-8
           and np.allclose(tu, xr - xt))
    xs = xt.copy()
    xs[1] += 0.05 * (xt[1] - xt[0]) / np.linalg.norm(xt[1] - xt[0])               # stretch one bond by 0.05 A
    mv, tu, sh, ang = split_positions(xt, xs, m)
    b_t, a_t = internal(xt)
    b_s, a_s = internal(xs)
    report("only stretched: parts add up, bond error is 0.05 A, the other bond and the angle are unchanged",
           np.allclose(mv + tu + sh, xs - xt) and abs(b_s[0] - b_t[0] - 0.05) < 1e-12 and abs(b_s[1] - b_t[1]) < 1e-12
           and abs(a_s - a_t) < 1e-9 and np.linalg.norm(sh, axis=-1).max() > 5 * np.linalg.norm(tu, axis=-1).max())
    # moved + turned + stretched together: the turn found is close to the turn applied, parts add up
    xall = ((xs - centre(xs, m)) @ R.T) + centre(xs, m) + shift
    mv, tu, sh, ang = split_positions(xt, xall, m)
    report("moved, turned and stretched together", np.allclose(mv + tu + sh, xall - xt) and abs(ang - 30.0) < 2.0
           and np.allclose(mv, centre(xall, m) - centre(xt, m)))

    # momenta: rigid motion has no vibration; a symmetric stretch has no movement and no turning
    w, vcm = np.array([0.02, -0.01, 0.03]), np.array([0.01, 0.02, -0.005])
    r = xt - centre(xt, m)
    p = m[:, None] * (np.cross(w, r) + vcm)
    vc, vr, vv = split_momenta(xt, p, m)
    report("rigid motion: vibration is zero, turning and movement recovered",
           np.abs(vv).max() < 1e-12 and np.allclose(vr, np.cross(w, r)) and np.allclose(vc, vcm))
    u1, u2 = (xt[1] - xt[0]) / b_t[0], (xt[2] - xt[0]) / b_t[1]
    vH = 0.01 * np.stack([u1, u2])
    p = np.concatenate([[-(m[1] * vH[0] + m[2] * vH[1])], m[1:, None] * vH])     # oxygen recoils: total momentum zero
    vc, vr, vv = split_momenta(xt, p, m)
    report("symmetric stretch: movement and turning are zero",
           np.abs(vc).max() < 1e-12 and np.abs(vr).max() < 1e-10 and np.allclose(m[:, None] * vv, p))
    p = rng.normal(size=(50, 3, 3))
    x = xt + 0.05 * rng.normal(size=(50, 3, 3))
    vc, vr, vv = split_momenta(x, p, m)
    report("kinetic energies of the three kinds add up",
           np.allclose(kinetic(vc, m) + kinetic(vr, m) + kinetic(vv, m), (p ** 2 / (2 * m[:, None])).sum((-1, -2))))

    # many molecules with random momenta at 300 K and zero total momentum: every kind of motion is at 300 K
    n = 20000
    x = np.einsum("nij,aj->nai", np.stack([rotation(rng.normal(size=3), rng.uniform(0, 360)) for _ in range(200)])[
        rng.integers(0, 200, n)], mol0) + rng.uniform(0, 50, size=(n, 1, 3))
    p = rng.normal(size=(n, 3, 3)) * np.sqrt(m[:, None] * KB * 300.0)
    p -= (m[:, None] / (n * m.sum())) * p.sum((0, 1))                              # remove the total momentum
    tm, tr, tv = three_temperatures(x, p, m)
    report(f"random momenta at 300 K: movement {tm:.1f} K, turning {tr:.1f} K, vibration {tv:.1f} K",
           max(abs(tm - 300), abs(tr - 300), abs(tv - 300)) < 5.0)

    # the turn is the mass-weighted best fit: at the best fit the mass-weighted torque of what is left is zero
    xd = xt + 0.08 * rng.normal(size=(3, 3))
    mv, tu, sh, ang = split_positions(xt, xd, m)
    r_turned = (xt - centre(xt, m)) + tu
    report("the turn is the mass-weighted best fit",
           np.abs((m[:, None] * np.cross(r_turned, sh)).sum(0)).max() < 1e-12
           and np.abs(np.cross(r_turned, sh).sum(0)).max() > 1e-4)

    # 64 molecules, many draws: with 3n - 3 degrees of freedom for whole-molecule movement all three kinds give 300 K
    nd, n64 = 5000, 64
    x = mol0 + rng.uniform(0, 12, size=(nd, n64, 1, 3))
    p = rng.normal(size=(nd, n64, 3, 3)) * np.sqrt(m[:, None] * KB * 300.0)
    p -= (m[:, None] / (n64 * m.sum())) * p.sum((1, 2), keepdims=True)
    tm, tr, tv = (t.mean() for t in three_temperatures(x, p, m))
    report(f"64 molecules at 300 K with zero total momentum: movement {tm:.1f} K, turning {tr:.1f} K, vibration {tv:.1f} K",
           max(abs(tm - 300), abs(tr - 300), abs(tv - 300)) < 2.0)

    # neighbours: two molecules 5 A apart: the nearest O of ANOTHER molecule is 4 to 6 A from each H, not its own O
    far = neighbours(np.stack([mol0 + np.array([2.0, 2.0, 2.0]), mol0 + np.array([7.0, 2.0, 2.0])])[None], np.array([20.0] * 3))
    report("an atom's own molecule is skipped", abs(far[0][0] - 5.0) < 1e-12 and 4.0 < far[3][0] < 6.0 and 4.0 < far[2][0] < 6.0)

    # neighbours: two molecules across the periodic boundary
    box = np.array([10.0, 10.0, 10.0])
    a = mol0 + np.array([0.2, 5.0, 5.0])
    b = mol0 + np.array([9.9, 5.0, 5.0])
    noo, soo, noh, soh = neighbours(np.stack([a, b])[None], box)
    hb = min(np.linalg.norm(a[1:] - (b[0] - np.array([10.0, 0, 0])), axis=-1).min(),
             np.linalg.norm(b[1:] - np.array([10.0, 0, 0]) - a[0], axis=-1).min())
    report("neighbour distances use the nearest periodic copy and skip the atom's own molecule",
           abs(noo[0] - 0.3) < 1e-12 and abs(soo[0] - 0.3) < 1e-12 and abs(soh[0] - hb) < 1e-12)

    # the whole analysis on a made-up file: a chain that equals the truth has zero error and identical state
    T, S, nm = 4, 6, 8
    grid = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)], float) * 4.0
    xq = (mol0[None] + grid[:, None])[None, None] + 0.02 * rng.normal(size=(T, S, nm, 3, 3))
    xp = rng.normal(size=(T, S, nm, 3, 3)) * np.sqrt(m[:, None] * KB * 300.0)
    z = {"numbers": np.tile([8, 1, 1], nm), "masses": np.tile(m, nm), "cell": np.array([8.0, 8.0, 8.0]),
         "truth_q": xq.reshape(T, S, nm * 3, 3), "truth_p": xp.reshape(T, S, nm * 3, 3),
         "run_of": np.repeat(np.arange(3), 2), "stride_fs": np.array(16.0), "model": np.array("made up"),
         "same_dq": np.zeros((T, 2 * S, nm * 3, 3), np.float32), "same_dp": np.zeros((T, 2 * S, nm * 3, 3), np.float32)}
    shift_all = np.zeros((T, S, nm * 3, 3), np.float32)
    shift_all[1:, :, :, 0] = 0.25                                                 # every atom moved by 0.25 A along x from step 1
    z["shifted_dq"], z["shifted_dp"] = shift_all, np.zeros_like(shift_all)
    out = analyse(z, ["same", "shifted"], 50, 0, log=lambda *a: None)
    s0 = out["position_split"]["same"]["H"]
    report("made-up file, chain equal to the truth: zero error, state identical",
           max(s0["total_A"]["value"]) == 0.0
           and all(max(abs(v) for v in q["value"]) < 1e-12 for q in out["state_minus_truth"]["same"].values())
           and abs(out["first_step"]["same"]["share_of_true_vibration_present"]["value"] - 1.0) < 1e-12)
    s1 = out["position_split"]["shifted"]["H"]
    report("made-up file, every atom shifted by 0.25 A: all of it is 'moved', spread statistics equal 0.25 A",
           np.allclose(s1["moved_A"]["value"][1:], 0.25) and max(s1["turned_A"]["value"]) < 1e-7
           and max(s1["shape_A"]["value"]) < 1e-7 and np.allclose(out["spread"]["shifted"]["O"]["median_A"][1:], 0.25)
           and np.allclose(s1["three_squares_over_total_square"][1:], 1.0) and out["checks"]["parts_add_up"])
    json.dumps(out, allow_nan=False)
    h = np.array(out["spread"]["shifted"]["H"]["atoms_per_100_in_bins"])
    report("bins: an error of 0.25 A puts all 100 atoms in the bin from 0.2 to 0.4 A; zero error puts them in the first",
           np.allclose(h[1:], [0, 0, 0, 0, 100, 0]) and np.allclose(h[0], [100, 0, 0, 0, 0, 0])
           and np.allclose(atoms_per_100(np.array([[0.01, 0.03, 0.07, 0.15, 0.3, 0.4, 5.0, 0.024]])),
                           np.array([[2, 1, 1, 1, 1, 2]]) * 12.5))
    tt = out["state"]["truth"]
    report("temperature of all atoms is the atom-weighted mean of the H and O temperatures",
           np.allclose(tt["temperature_all_atoms_K"]["value"],
                       (2 * np.array(tt["temperature_H_K"]["value"]) + np.array(tt["temperature_O_K"]["value"])) / 3))
    vbox = np.zeros((1, 1, 2, 3, 3))
    vbox[..., 0] = 1.0                                                            # every atom moves at 1 A per fs along x
    sq = state_quantities(np.stack([mol0, mol0 + 4.0])[None, None], vbox / FS * m[:, None], m, np.tile(m, 2),
                          np.array([20.0] * 3))
    report("a box moving at 1 A per fs is reported as 1000 A per ps",
           abs(sq["speed_of_the_whole_box_A_per_ps"][0, 0] - 1000.0) < 1e-9)
    # the drift of the whole box is not heat: the same velocity on every atom gives a travelling temperature of zero,
    # and adding it to a state with zero total momentum leaves the three temperatures unchanged
    rng_t = np.random.default_rng(5)
    xt = np.stack([mol0 + 4.0 * i for i in range(4)])
    pt = rng_t.normal(size=(4, 3, 3)) * np.sqrt(m)[:, None]
    pt -= m[:, None] * (pt.sum((0, 1)) / (4 * m.sum()))                           # zero total momentum
    still = three_temperatures(xt, pt, m)
    moving = three_temperatures(xt, pt + m[:, None] * np.array([0.3, -0.2, 0.1]), m)
    report("a drift of the whole box does not change the three temperatures; a box that only drifts has travelling temperature 0",
           np.allclose(still, moving, rtol=1e-10, atol=1e-10) and still[0] > 1.0
           and abs(sq["temperature_movement_K"][0, 0]) < 1e-9
           and abs(2 * kinetic(pt / m[:, None], m).sum() / KB - (9 * still[0] + 12 * still[1] + 12 * still[2])) < 1e-6)

    # elements are not mixed up: only the hydrogens are displaced, only the oxygens have momentum; and a chain that
    # is undefined (NaN) at step 0, as "one" is in the real files, is read as starting on the truth
    only_h = np.zeros((T, S, nm * 3, 3), np.float32)
    only_h[1:, :, np.arange(nm * 3) % 3 != 0, 1] = 0.1
    z["onlyh_dq"], z["onlyh_dp"] = only_h, np.zeros_like(only_h)
    nan0 = shift_all.copy()
    nan0[0] = np.nan
    z["nan0_dq"], z["nan0_dp"] = nan0, nan0 * 0
    pO = xp.copy()
    pO[:, :, :, 1:] *= 1e-6                                                       # hydrogens almost at rest
    z["truth_p"] = pO.reshape(T, S, nm * 3, 3)
    out = analyse(z, ["onlyh", "nan0"], 50, 0, log=lambda *a: None)
    sp, st, ps = out["spread"]["onlyh"], out["state"]["truth"], out["position_split"]
    report("hydrogens and oxygens are not mixed up",
           np.allclose(sp["H"]["root_mean_square_A"][1:], 0.1) and max(sp["O"]["root_mean_square_A"]) == 0.0
           and np.allclose(ps["onlyh"]["H"]["total_A"]["value"][1:], 0.1) and max(ps["onlyh"]["O"]["total_A"]["value"]) < 1e-12
           and max(st["temperature_H_K"]["value"]) < 1e-6 and min(st["temperature_O_K"]["value"]) > 100.0)
    report("a chain that is undefined at step 0 is read as starting on the truth",
           ps["nan0"]["H"]["total_A"]["value"][0] == 0.0 and np.allclose(ps["nan0"]["H"]["moved_A"]["value"][1:], 0.25))
    json.dumps(out, allow_nan=False)
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj")
    ap.add_argument("--summary", help="summary.json of the same rollout, for check 4")
    ap.add_argument("--out")
    ap.add_argument("--chains", default="model,random,flip,one")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    print("check 1: built-in test on made-up molecules")
    passed = selftest()
    with np.load(args.traj, allow_pickle=False) as z:
        chains = [c for c in args.chains.split(",") if f"{c}_dq" in z.files]
        missing = [c for c in args.chains.split(",") if c not in chains]
        if missing:
            print("not in this file, skipped:", missing)
        out = analyse(z, chains, args.n_boot, args.seed)
    out["checks"]["built_in_test"] = bool(passed)
    out["source"] = args.traj
    if args.summary:
        compare_with_summary(out, args.summary)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, allow_nan=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
