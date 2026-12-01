"""
R08: three simple signals in the organic rollouts saved by R04. See experiments/R08/card.md.

Reads a trajectories.npz written by eval/rollout_error_organic.py and nothing else. Needs numpy and
eval/breakdown_water.py (for the resampling class and constants). Nothing is simulated here.

The file holds, for 126 starts (one molecule each, 3 to 80 atoms, rows padded with NaN), the exact
trajectory ("truth") and the rollouts of the model and of the controls as differences from the
truth, at 25 times 8 fs apart. Groups: starts on molecules the model was trained on (new states of
them), and starts on molecules it never saw.

For every group, chain and step:
  1. averages with a direction
       temperature     average kinetic energy per atom, as a temperature (K), of the chain's state
                       and of the true state, and their difference.
       bond length     the bonds of a molecule are the pairs of atoms whose true distance, averaged
                       over the saved trajectory, is below 1.3 times the sum of their covalent
                       radii. Reported: the average over bonds of (chain's length - true length),
                       for all bonds, for bonds to a hydrogen, and for bonds between heavier atoms.
  2. a quantity exact dynamics keeps constant
       total momentum  a molecule alone in space keeps its total momentum. Reported as a speed: the
                       size of (chain's total momentum - true total momentum) / molecule's mass, in
                       A per picosecond: how fast the model has set the whole molecule travelling.
                       Check: the truth's own total momentum does not change.
       spin            a molecule alone in space, under forces that are the same whichever way the
                       molecule is turned, keeps its angular momentum about its centre of mass.
                       Reported as a spin rate in degrees per picosecond: the change of the angular
                       momentum since the start, turned into a rate of turning of the whole molecule
                       with the moment of inertia of its current shape. A long thin molecule has
                       little inertia about its own long axis, so a tiny angular momentum there
                       would read as a huge spin; an axis whose moment of inertia is below
                       AXIS_LIMIT (5%) of the molecule's largest is therefore left out. This applies
                       not only to nearly straight molecules: a stretched chain of 8 carbons or 4
                       rings in a row is already below the limit. For such a molecule the number is
                       its end-over-end turning only, and it can jump when the shape crosses the
                       limit. The number of starts affected is saved per group. Given as the mean
                       and the median over starts, for every chain and for the exact trajectory
                       itself. The exact trajectory need not stay exactly at zero: PET-MAD is not
                       built to be exactly unchanged under rotation, and the molecule sits in a
                       periodic box.
  3. which atoms carry the error
       per element class (hydrogens; heavier atoms; carbons, which are part of the heavier atoms): root mean square, median and 90th percentile
       of the distance from the true position over atoms and starts; of every 100 atoms how many
       lie in each of six bins of that distance; and the root mean square per molecule.

Masses: ASE's standard masses, with which the data were made and the exact trajectories run.
Uncertainty: 95% interval from resampling the molecules (the 3 starts of a molecule are not
independent). Chains saved with several copies per start (flip, random) are read at their first
copy.

  python eval/breakdown_organic.py --selftest
  python eval/breakdown_organic.py --traj results/eval/r04/trajectories.npz --out results/eval/r08/organic.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_water import BIN_EDGES_A, FS, KB, Runs, atoms_per_100  # noqa: E402

MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}          # ASE standard masses (amu)
RADIUS = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}               # covalent radii (A), Cordero et al. 2008
BOND_FACTOR = 1.3
AXIS_LIMIT = 0.05            # spin: an axis with a moment of inertia below this share of the largest is left out
GROUPS = {"seen molecules (new states)": "train", "unseen molecules": "test"}


def find_bonds(q, numbers):
    """q [T, n, 3] true positions of one molecule, numbers [n]. Bonds: pairs whose distance averaged over the T
    frames is below BOND_FACTOR x (sum of covalent radii). Returns i [B], j [B], to_hydrogen [B] (bool)."""
    d = np.linalg.norm(q[:, :, None] - q[:, None], axis=-1).mean(0)
    r = np.array([RADIUS[int(z)] for z in numbers])
    i, j = np.triu_indices(len(numbers), 1)
    keep = d[i, j] < BOND_FACTOR * (r[i] + r[j])
    i, j = i[keep], j[keep]
    return i, j, (numbers[i] == 1) | (numbers[j] == 1)


def bond_lengths(q, i, j):
    """q [T, n, 3] -> [T, B]."""
    return np.linalg.norm(q[:, i] - q[:, j], axis=-1)


def spin_change(q, p, m, q0, p0):
    """q, p [T, n, 3]: positions (A) and momenta (ASE units) of one molecule at T times; m [n] masses; q0, p0 [n, 3]
    the state the change is counted from. Returns [T], degrees per picosecond: the size of
    (angular momentum about the centre of mass now - the same at the start), turned into a spin rate of the whole
    molecule by the moment of inertia of the shape it has now. A molecule moving as a whole in a straight line has no
    angular momentum about its own centre of mass, so a push on every atom alike does not count.
    The inertia is split into its three principal axes; an axis whose moment is below AXIS_LIMIT of the largest
    (the long axis of a straight or nearly straight molecule) is left out, so that it cannot dominate."""
    M = m.sum()

    def about_centre(x, mom):
        r = x - (x * m[:, None]).sum(-2, keepdims=True) / M
        rel = mom - m[:, None] * (mom.sum(-2, keepdims=True) / M)
        return r, np.cross(r, rel).sum(-2)

    r, L = about_centre(q, p)                                                    # [T, n, 3], [T, 3]
    _, L0 = about_centre(q0, p0)
    inertia = np.einsum("a,ta,ij->tij", m, (r ** 2).sum(-1), np.eye(3)) - np.einsum("a,tai,taj->tij", m, r, r)
    moments, axes = np.linalg.eigh(inertia)                                      # [T, 3] ascending, [T, 3, 3] columns
    keep = moments > AXIS_LIMIT * moments[:, -1:]
    inverse = np.where(keep, 1.0 / np.where(keep, moments, 1.0), 0.0)
    along = np.einsum("tji,tj->ti", axes, L - L0)                                # the change, along each principal axis
    w = np.einsum("tij,tj->ti", axes, inverse * along)                           # radians per ASE time unit
    return np.degrees(np.linalg.norm(w, axis=-1)) * FS * 1000.0


def axis_left_out(q, m):
    """q [T, n, 3], m [n] -> [T] bool: is an axis left out of the spin for this shape (see spin_change)?"""
    r = q - (q * m[:, None]).sum(-2, keepdims=True) / m.sum()
    inertia = np.einsum("a,ta,ij->tij", m, (r ** 2).sum(-1), np.eye(3)) - np.einsum("a,tai,taj->tij", m, r, r)
    moments = np.linalg.eigvalsh(inertia)
    return ~(moments > AXIS_LIMIT * moments[:, -1:]).all(-1)


def analyse(z, chains, n_boot, seed, log=print):
    numbers = z["numbers"]
    S, nmax = numbers.shape
    present = numbers > 0
    n_atoms = present.sum(1)
    assert all(int(v) in MASS for v in np.unique(numbers[present])), "an element without a mass"
    assert all(present[s, :n_atoms[s]].all() for s in range(S)), "a molecule's atoms are not the first entries of its row"
    mass = np.zeros((S, nmax))
    for zn, mm in MASS.items():
        mass[numbers == zn] = mm
    xq, xp = z["truth_q"], z["truth_p"]
    T = xq.shape[0]
    assert xq.shape == (T, S, nmax, 3)
    assert np.isfinite(xq[:, present]).all() and np.isfinite(xp[:, present]).all(), "non-finite true values"
    assert np.isnan(xq[:, ~present]).all(), "padding is not NaN"
    pad0 = lambda a: np.where(present[None, :, :, None], a, 0.0)                 # noqa: E731
    xq0, xp0 = pad0(xq), pad0(xp)
    safe_mass = np.where(present, mass, 1.0)
    split, molecule = z["split"], z["molecule"]
    is_h, heavy = numbers == 1, present & (numbers != 1)
    classes = {"hydrogens": is_h, "heavier atoms": heavy, "carbons": numbers == 6}
    M = mass.sum(1)
    checks = {}

    # bonds of every start, from the true trajectory
    bonds = [find_bonds(xq[:, s, :n_atoms[s]], numbers[s, :n_atoms[s]]) for s in range(S)]
    unbonded = sum(int(n_atoms[s] - len(np.unique(np.concatenate([b[0], b[1]])))) for s, b in enumerate(bonds))
    hh = sum(int(((numbers[s][b[0]] == 1) & (numbers[s][b[1]] == 1)).sum()) for s, b in enumerate(bonds))
    longest = max(float(bond_lengths(xq[:, s, :n_atoms[s]], b[0], b[1]).max()) for s, b in enumerate(bonds) if len(b[0]))
    checks["atoms_without_a_bond"] = unbonded
    checks["bonds_between_two_hydrogens"] = hh
    checks["longest_true_bond_at_any_time_A"] = longest
    log(f"check 2: atoms without a bond {unbonded}, bonds between two hydrogens {hh}, longest true bond at any time "
        f"{longest:.2f} A  {'PASS' if unbonded == 0 and hh == 0 and longest < 2.6 else 'FAIL'}")
    checks["bonds_sensible"] = bool(unbonded == 0 and hh == 0 and longest < 2.6)

    # the truth keeps its total momentum
    Pt = xp0.sum(2)                                                              # [T, S, 3]
    truth_speed_change = np.linalg.norm(Pt - Pt[0], axis=-1) / M * FS * 1000.0   # [T, S] A per ps
    checks["largest_change_of_the_true_molecule_speed_A_per_ps"] = float(truth_speed_change.max())
    ok = truth_speed_change.max() < 1e-2
    checks["truth_keeps_its_total_momentum"] = bool(ok)
    log(f"check 3: largest change of the true whole-molecule speed {truth_speed_change.max():.1e} A per ps  {'PASS' if ok else 'FAIL'}")

    out = {"starts": int(S), "steps": int(T - 1), "time_fs": (np.arange(T) * float(z["stride_fs"])).tolist(),
           "chains": chains, "resamples": n_boot, "interval": "95% from resampling the molecules",
           "bin_edges_A": BIN_EDGES_A, "bond_rule": f"mean true distance below {BOND_FACTOR} x the sum of covalent radii",
           "groups": {}}

    ke_t = (xp0 ** 2).sum(-1) / (2 * safe_mass)                                  # [T, S, nmax], zero on padding
    chain_arrays = {}
    for c in chains:                                                             # read every chain once: its first copy
        a, b = z[f"{c}_dq"], z[f"{c}_dp"]
        assert a.shape[1] % S == 0 and a.shape == b.shape
        chain_arrays[c] = pad0(a[:, :S].astype(float)), pad0(b[:, :S].astype(float))
    for gname, gsplit in GROUPS.items():
        g = np.flatnonzero(split == gsplit)
        if len(g) == 0:
            continue
        names, cluster = np.unique(molecule[g], return_inverse=True)
        runs = Runs(cluster, n_boot, seed)
        dof = 1.5 * KB * n_atoms[g][None, :] * np.ones((T, 1))                   # [T, Sg]: kinetic energy per kelvin
        nb = {k: np.array([float(sel(bonds[s]).sum()) for s in g])[None, :] * np.ones((T, 1)) for k, sel in (
            ("all bonds", lambda b: np.ones(len(b[0]), bool)), ("bonds to a hydrogen", lambda b: b[2]),
            ("bonds between heavier atoms", lambda b: ~b[2]))}
        G = {"starts": int(len(g)), "molecules": int(len(names)),
             "atoms": {k: int(v[g].sum()) for k, v in classes.items()},
             "bonds": {k: int(v[0].sum()) for k, v in nb.items()},
             "true_temperature_K": runs.ratio(ke_t[:, g].sum(-1), dof), "chains": {}}
        # the exact trajectory's own spin: its size at the start, and how much it changes (it should not)
        zero_p = [np.zeros((n_atoms[s], 3)) for s in g]
        start_spin = np.array([
            spin_change(xq0[:1, s, :n_atoms[s]], xp0[:1, s, :n_atoms[s]], mass[s, :n_atoms[s]], xq0[0, s, :n_atoms[s]], zero_p[c])[0]
            for c, s in enumerate(g)])
        G["true_spin_at_the_start_deg_per_ps"] = {"mean": float(start_spin.mean()), "median": float(np.median(start_spin))}
        truth_spin = np.stack([
            spin_change(xq0[:, s, :n_atoms[s]], xp0[:, s, :n_atoms[s]], mass[s, :n_atoms[s]], xq0[0, s, :n_atoms[s]], xp0[0, s, :n_atoms[s]])
            for s in g], axis=1)                                                 # [T, Sg]
        G["truth_spin_change_deg_per_ps"] = runs.mean(truth_spin)
        G["truth_spin_change_median_deg_per_ps"] = np.median(truth_spin, axis=1).tolist()
        G["starts_with_an_axis_left_out_of_the_spin"] = int(sum(
            axis_left_out(xq0[:, s, :n_atoms[s]], mass[s, :n_atoms[s]]).any() for s in g))
        for c in chains:
            dq, dp = chain_arrays[c]
            assert np.isfinite(dq).all() and np.isfinite(dp).all(), f"{c}: non-finite values"
            assert (dq[0] == 0).all() and (dp[0] == 0).all(), f"{c}: does not start on the truth"
            C = {}
            # 1a. temperature
            ke_c = ((xp0 + dp) ** 2).sum(-1) / (2 * safe_mass)
            C["temperature_K"] = runs.ratio(ke_c[:, g].sum(-1), dof)
            C["temperature_minus_truth_K"] = runs.ratio((ke_c - ke_t)[:, g].sum(-1), dof)
            # 1b. bond lengths, chain minus truth, summed over the bonds of each start
            num = {k: np.zeros((T, len(g))) for k in nb}
            for col, s in enumerate(g):
                i, j, to_h = bonds[s]
                n = n_atoms[s]
                diff = bond_lengths((xq0 + dq)[:, s, :n], i, j) - bond_lengths(xq0[:, s, :n], i, j)     # [T, B]
                num["all bonds"][:, col] = diff.sum(-1)
                num["bonds to a hydrogen"][:, col] = diff[:, to_h].sum(-1)
                num["bonds between heavier atoms"][:, col] = diff[:, ~to_h].sum(-1)
            C["bond_length_minus_truth_A"] = {k: runs.ratio(num[k], nb[k]) for k in nb if nb[k][0].sum() > 0}
            # 2. total momentum the chain has gained, as the speed of the whole molecule
            speed = np.linalg.norm(dp.sum(2), axis=-1) / M * FS * 1000.0                                 # [T, S]
            C["speed_of_the_whole_molecule_A_per_ps"] = runs.mean(speed[:, g])
            # 2b. angular momentum the chain has gained since the start, as a spin rate of the whole molecule
            chain_spin = np.stack([
                spin_change((xq0 + dq)[:, s, :n_atoms[s]], (xp0 + dp)[:, s, :n_atoms[s]], mass[s, :n_atoms[s]],
                            xq0[0, s, :n_atoms[s]], xp0[0, s, :n_atoms[s]]) for s in g], axis=1)
            C["spin_change_of_the_whole_molecule_deg_per_ps"] = runs.mean(chain_spin)
            C["spin_change_of_the_whole_molecule_median_deg_per_ps"] = np.median(chain_spin, axis=1).tolist()
            # 3. which atoms carry the error
            dist = np.linalg.norm(dq, axis=-1)                                                           # [T, S, nmax]
            C["spread"], C["per_molecule_root_mean_square_A"], C["per_molecule_atoms"] = {}, {}, {}
            for k, cls in classes.items():
                sel = cls[g]                                                                             # [Sg, nmax]
                e = dist[:, g][:, sel]                                                                   # [T, atoms]
                C["spread"][k] = {"root_mean_square_A": np.sqrt((e ** 2).mean(-1)).tolist(),
                                  "median_A": np.median(e, -1).tolist(),
                                  "nine_in_ten_below_A": np.percentile(e, 90, axis=-1).tolist(),
                                  "atoms_per_100_in_bins": atoms_per_100(e).tolist()}
                per, count = {}, {}
                for mi, name in enumerate(names):
                    rows = g[cluster == mi]
                    em = dist[:, rows][:, cls[rows]]
                    if em.shape[1]:
                        per[str(name)] = np.sqrt((em ** 2).mean(-1)).tolist()
                        count[str(name)] = int(em.shape[1])                      # atoms of this class over the molecule's starts
                C["per_molecule_root_mean_square_A"][k], C["per_molecule_atoms"][k] = per, count
            G["chains"][c] = C
        out["groups"][gname] = G
    out["checks"] = checks
    return out


# ---------------------------------------------------------------- built-in test on made-up molecules

def selftest():
    rng = np.random.default_rng(0)
    ok = True

    def report(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {name}: {'PASS' if cond else 'FAIL'}")

    # methane (5 atoms) and a C-O-H fragment (3 atoms), T = 4 frames, 4 starts: 2 "train" (one molecule), 2 "test"
    t = 1.09 / np.sqrt(3)
    methane = np.array([[0, 0, 0], [t, t, t], [t, -t, -t], [-t, t, -t], [-t, -t, t]], float)
    coh = np.array([[0, 0, 0], [1.43, 0, 0], [1.75, 0.9, 0]], float)             # C, O, H
    mols = [(np.array([6, 1, 1, 1, 1]), methane), (np.array([6, 8, 1]), coh)]
    T, nmax = 4, 5
    order = [0, 0, 1, 1]
    S = len(order)
    numbers = np.zeros((S, nmax), np.int32)
    xq = np.full((T, S, nmax, 3), np.nan)
    xp = np.full((T, S, nmax, 3), np.nan)
    for s, mi in enumerate(order):
        zn, x = mols[mi]
        n = len(zn)
        numbers[s, :n] = zn
        m = np.array([MASS[int(v)] for v in zn])
        xq[:, s, :n] = x + 0.01 * rng.normal(size=(T, n, 3)) + rng.normal(size=3)
        u = rng.normal(size=(n, 3))
        p = u / np.linalg.norm(u, axis=-1, keepdims=True) * np.sqrt(2 * m[:, None] * 1.5 * KB * 600.0)
        xp[:, s, :n] = p                                # every atom has kinetic energy 1.5 kB x 600 K; momenta constant in time
    z = {"numbers": numbers, "truth_q": xq, "truth_p": xp, "split": np.array(["train", "train", "test", "test"]),
         "molecule": np.array(["m1", "m1", "m2", "m2"]), "stride_fs": np.array(8.0)}
    nanpad = lambda a: np.where(np.tile(numbers > 0, (2, 1))[None, :, :, None], a, np.nan).astype(np.float32)   # noqa: E731

    i, j, to_h = find_bonds(xq[:, 0, :5], numbers[0, :5])
    report("methane has 4 bonds, all to a hydrogen, none between hydrogens", len(i) == 4 and to_h.all() and (i == 0).all())
    i, j, to_h = find_bonds(xq[:, 2, :3], numbers[2, :3])
    report("C-O-H has a C-O and an O-H bond and no C-H bond",
           sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (1, 2)] and to_h.tolist() == [False, True])

    # chains: "same" equals the truth; "hot" has every momentum times 1.1 from step 1; "stretch" moves one hydrogen
    # of every molecule 0.06 A outwards (0.06, not 0.05, so that it is not on the edge of a bin) along its bond from step 1; "push" adds the same velocity to every atom
    zero = np.zeros((T, S, nmax, 3))
    hot = zero.copy()
    hot[1:] = 0.1 * np.nan_to_num(xp[1:])
    stretch = zero.copy()
    for s, mi in enumerate(order):
        h, partner = (1, 0) if mi == 0 else (2, 1)
        u = xq[1:, s, h] - xq[1:, s, partner]
        stretch[1:, s, h] = 0.06 * u / np.linalg.norm(u, axis=-1, keepdims=True)
    push = zero.copy()
    mass = np.zeros((S, nmax))
    for zn, mm in MASS.items():
        mass[numbers == zn] = mm
    push[1:, :, :, 0] = (2.0 / (FS * 1000.0)) * mass[None]                        # 2 A per ps along x for every atom
    # "turn": every molecule is given an extra rigid turning of 50 degrees per ps about the z axis from step 1
    w_extra = np.array([0.0, 0.0, np.radians(50.0) / (FS * 1000.0)])               # radians per ASE time unit
    turn = zero.copy()
    for s, mi in enumerate(order):
        n = len(mols[mi][0])
        ms = mass[s, :n]
        r = xq[1:, s, :n] - (xq[1:, s, :n] * ms[:, None]).sum(-2, keepdims=True) / ms.sum()
        turn[1:, s, :n] = ms[:, None] * np.cross(w_extra, r)
    for name, dq, dp in (("same", zero, zero), ("hot", zero, hot), ("stretch", stretch, zero), ("push", zero, push), ("turn", zero, turn)):
        z[f"{name}_dq"], z[f"{name}_dp"] = nanpad(np.tile(dq, (1, 2, 1, 1))), nanpad(np.tile(dp, (1, 2, 1, 1)))
        z[f"{name}_dq"][:, S:] += 9.0                                             # the second copy must not be read
    out = analyse(z, ["same", "hot", "stretch", "push", "turn"], 50, 0, log=lambda *a: None)
    json.dumps(out, allow_nan=False)
    for gname, mi in (("seen molecules (new states)", 0), ("unseen molecules", 1)):
        G = out["groups"][gname]
        Cs = G["chains"]
        tt = np.array(G["true_temperature_K"]["value"])
        report(f"{gname}: chain equal to the truth has zero differences",
               max(abs(v) for v in Cs["same"]["temperature_minus_truth_K"]["value"]) < 1e-9
               and max(Cs["same"]["speed_of_the_whole_molecule_A_per_ps"]["value"]) == 0.0
               and max(Cs["same"]["spread"]["hydrogens"]["root_mean_square_A"]) == 0.0
               and max(abs(v) for v in Cs["same"]["bond_length_minus_truth_A"]["all bonds"]["value"]) == 0.0)
        report(f"{gname}: the true temperature of the made-up molecules is 600 K", np.allclose(tt, 600.0, atol=1e-9))
        pm_n = Cs["stretch"]["per_molecule_atoms"]
        report(f"{gname}: number of atoms behind each per-molecule value",
               pm_n["hydrogens"] == ({"m1": 8} if mi == 0 else {"m2": 2})
               and pm_n["heavier atoms"] == ({"m1": 2} if mi == 0 else {"m2": 4})
               and pm_n["carbons"] == ({"m1": 2} if mi == 0 else {"m2": 2})                 # C-O-H: one carbon, two heavier atoms
               and G["atoms"] == ({"hydrogens": 8, "heavier atoms": 2, "carbons": 2} if mi == 0
                                  else {"hydrogens": 2, "heavier atoms": 4, "carbons": 2}))
        report(f"{gname}: momenta times 1.1 give a temperature 1.21 times the true one",
               np.allclose(np.array(Cs["hot"]["temperature_K"]["value"])[1:], 1.21 * tt[1:], rtol=1e-5)
               and np.allclose(np.array(Cs["hot"]["temperature_minus_truth_K"]["value"])[1:], 0.21 * tt[1:], rtol=1e-4))
        n_h_bonds, n_all = G["bonds"]["bonds to a hydrogen"], G["bonds"]["all bonds"]
        per_mol_h = 4 if mi == 0 else 1
        b = Cs["stretch"]["bond_length_minus_truth_A"]
        report(f"{gname}: one hydrogen bond stretched by 0.06 A per molecule",
               n_h_bonds == 2 * per_mol_h and np.allclose(np.array(b["bonds to a hydrogen"]["value"])[1:], 0.06 / per_mol_h, atol=1e-6)
               and np.allclose(np.array(b["all bonds"]["value"])[1:], 0.06 * 2 / n_all, atol=1e-6)
               and (mi == 0 or max(abs(v) for v in b["bonds between heavier atoms"]["value"]) < 1e-9)
               and max(Cs["stretch"]["spread"]["heavier atoms"]["root_mean_square_A"]) == 0.0
               and np.allclose(np.array(Cs["stretch"]["spread"]["hydrogens"]["root_mean_square_A"])[1:],
                               0.06 / np.sqrt(4 if mi == 0 else 1), atol=1e-6))
        report(f"{gname}: every atom given 2 A per ps is reported as 2 A per ps",
               np.allclose(np.array(Cs["push"]["speed_of_the_whole_molecule_A_per_ps"]["value"])[1:], 2.0, rtol=1e-5))
        spin = lambda c: np.array(Cs[c]["spin_change_of_the_whole_molecule_deg_per_ps"]["value"])    # noqa: E731
        truth_spin = np.array(G["truth_spin_change_deg_per_ps"]["value"])
        report(f"{gname}: an extra rigid turning of 50 degrees per ps is reported as 50 on top of the truth's own change; "
               "a push on every atom alike and a chain equal to the truth add nothing",
               np.allclose(spin("same"), truth_spin, atol=1e-9) and np.allclose(spin("push"), truth_spin, atol=1e-6)
               and truth_spin[0] == 0.0 and G["true_spin_at_the_start_deg_per_ps"]["median"] > 0.0
               and len(Cs["turn"]["spin_change_of_the_whole_molecule_median_deg_per_ps"]) == T
               and Cs["same"]["spin_change_of_the_whole_molecule_median_deg_per_ps"] == G["truth_spin_change_median_deg_per_ps"]
               and np.all(np.abs(spin("turn")[1:] - 50.0) <= truth_spin[1:] + 1e-6)
               and "carbons" in Cs["stretch"]["spread"] and max(Cs["stretch"]["spread"]["carbons"]["root_mean_square_A"]) == 0.0)
        h = np.array(Cs["stretch"]["spread"]["hydrogens"]["atoms_per_100_in_bins"])[1]
        expect = [75, 0, 25, 0, 0, 0] if mi == 0 else [0, 0, 100, 0, 0, 0]
        report(f"{gname}: bins of the stretched hydrogens", np.allclose(h, expect, atol=1e-6))
        g_rows = [s_ for s_, mi_ in enumerate(order) if mi_ == mi]
        direct = np.stack([spin_change(xq[:, s_, :len(mols[mi][0])] + stretch[:, s_, :len(mols[mi][0])], xp[:, s_, :len(mols[mi][0])],
                                       mass[s_, :len(mols[mi][0])], xq[0, s_, :len(mols[mi][0])], xp[0, s_, :len(mols[mi][0])])
                           for s_ in g_rows], axis=1)
        report(f"{gname}: the spin of a chain whose atoms are moved (momenta unchanged) uses the moved positions, "
               "and differs from the truth's own",
               np.allclose(spin("stretch"), direct.mean(1), atol=1e-9) and not np.allclose(spin("stretch")[1:], truth_spin[1:], atol=1e-6)
               # methane: no axis left out. The made-up C-O-H is long and thin in terms of mass (its one hydrogen is
               # light): its smallest moment of inertia is 4.7% of its largest, so both its starts are counted
               and G["starts_with_an_axis_left_out_of_the_spin"] == (0 if mi == 0 else 2))
        pm = Cs["stretch"]["per_molecule_root_mean_square_A"]["hydrogens"]
        report(f"{gname}: per-molecule values are keyed by the molecule", list(pm) == (["m1"] if mi == 0 else ["m2"]))
    report("checks on the made-up file", out["checks"]["bonds_sensible"] and out["checks"]["truth_keeps_its_total_momentum"])
    # spin_change on its own. A rigid body turning at 30 degrees per ps, starting from rest
    xr = rng.normal(size=(6, 3))
    mr = rng.uniform(1.0, 16.0, size=6)
    w30 = np.radians(30.0) / (FS * 1000.0) * np.array([1.0, 2.0, -2.0]) / 3.0
    rr = xr - (xr * mr[:, None]).sum(0) / mr.sum()
    pr = mr[:, None] * (np.cross(w30, rr) + np.array([0.3, -0.1, 0.2]))             # turning plus travel of the whole body
    got = spin_change(xr[None], pr[None], mr, xr, np.zeros_like(pr))[0]
    line = np.array([[0.0, 0, 0], [1.2, 0, 0], [2.3, 0, 0]])                       # a straight molecule turning about z
    ml = np.array([15.999, 12.011, 15.999])
    rl = line - (line * ml[:, None]).sum(0) / ml.sum()
    wl = np.array([0.0, 0.0, np.radians(30.0) / (FS * 1000.0)])
    got_line = spin_change(line[None], (ml[:, None] * np.cross(wl, rl))[None], ml, line, np.zeros_like(line))[0]
    report("a rigid body turning at 30 degrees per ps is reported as 30, with or without travel, also when the molecule is straight",
           abs(got - 30.0) < 1e-9 and abs(got_line - 30.0) < 1e-9)

    # the same answer from a plain atom-by-atom calculation, for a chain whose positions AND momenta differ from the start
    def plain(x, mom, mass_, x0, mom0):
        def ang(xx, pp):
            c = sum(mass_[i] * xx[i] for i in range(len(mass_))) / mass_.sum()
            v = sum(pp[i] for i in range(len(mass_))) / mass_.sum()
            return sum(np.cross(xx[i] - c, pp[i] - mass_[i] * v) for i in range(len(mass_))), c
        (L1, c1), (L0_, _) = ang(x, mom), ang(x0, mom0)
        inertia_ = np.zeros((3, 3))
        for i in range(len(mass_)):
            d = x[i] - c1
            inertia_ += mass_[i] * ((d @ d) * np.eye(3) - np.outer(d, d))
        return np.degrees(np.linalg.norm(np.linalg.solve(inertia_, L1 - L0_))) * FS * 1000.0
    x_now = xr + 0.3 * rng.normal(size=xr.shape)
    p_then = rng.normal(size=xr.shape) * np.sqrt(mr[:, None] * KB * 700.0)
    p_now = p_then + 0.2 * rng.normal(size=xr.shape) * np.sqrt(mr[:, None] * KB * 700.0)
    a_ = spin_change(x_now[None], p_now[None], mr, xr, p_then)[0]
    b_ = plain(x_now, p_now, mr, xr, p_then)
    only_positions = spin_change(x_now[None], p_then[None], mr, xr, p_then)[0]
    report("agrees with an atom-by-atom calculation when positions and momenta both differ from the start; "
           "moved atoms with unchanged momenta also change the spin",
           abs(a_ - b_) < 1e-9 * b_ and b_ > 1.0 and only_positions > 1.0
           and abs(only_positions - plain(x_now, p_then, mr, xr, p_then)) < 1e-9 * only_positions)

    # a nearly straight molecule (H-C-N bent by 0.5 degrees) with a small error on every momentum: the long axis is
    # left out, so the answer stays near that of the exactly straight molecule; without the limit it would be far larger
    def hcn(bend_deg):
        b = np.radians(bend_deg)
        return np.array([[-1.06, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16 * np.cos(b), 1.16 * np.sin(b), 0.0]])
    mh = np.array([1.008, 12.011, 14.007])
    p_hcn = rng.normal(size=(3, 3)) * np.sqrt(mh[:, None] * KB * 770.0)
    err = 0.02 * rng.normal(size=(3, 3)) * np.sqrt(mh[:, None] * KB * 770.0)
    straight = spin_change(hcn(0.0)[None], (p_hcn + err)[None], mh, hcn(0.0), p_hcn)[0]
    bent = spin_change(hcn(0.5)[None], (p_hcn + err)[None], mh, hcn(0.5), p_hcn)[0]
    unlimited = plain(hcn(0.5), p_hcn + err, mh, hcn(0.5), p_hcn)
    report(f"a nearly straight molecule does not blow up: straight {straight:.1f}, bent by half a degree {bent:.1f}, "
           f"without the limit {unlimited:.0f} degrees per ps",
           0.0 < bent < 1.2 * straight + 1.0 and abs(bent - straight) < 0.2 * straight + 1.0 and unlimited > 5.0 * bent)
    report("an axis is reported as left out for the nearly straight molecule and not for the 6-atom body",
           axis_left_out(hcn(0.5)[None], mh)[0] and not axis_left_out(xr[None], mr)[0])
    # temperature: many atoms with random momenta at 600 K
    n = 200000
    m = np.full(n, MASS[6])
    p = rng.normal(size=(n, 3)) * np.sqrt(m[:, None] * KB * 600.0)
    report("kinetic energy per atom of random momenta at 600 K is 600 K",
           abs(((p ** 2).sum(-1) / (2 * m)).sum() / (1.5 * KB * n) - 600.0) < 3.0)
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj")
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
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, allow_nan=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
