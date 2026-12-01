"""
Direct measures on the water rollouts: one quantity at a time, each in its own plain unit.
These are the numbers and graphs of the report "How our FlashMD models degenerate in rollout"
(1 Dec 2026). Nothing is simulated here; the script only reads saved files. Needs numpy.

Part "short" reads a trajectories.npz written by eval/rollout_error_water.py (R02): the exact
trajectory ("truth") and rollouts as differences from it, 64 molecules, atoms in the order O, H, H.
For every chain and step, each molecule of the rollout is compared with the same molecule of the
exact trajectory:
    turn_deg        the angle (degrees) by which the rollout's molecule would have to be turned
                    about its centre of mass to lie as closely as possible on the true one
                    (mass-weighted best fit)
    centre_A        the distance (A) between the two centres of mass
    bond_A          how much each O-H bond length differs from the true one (A, size of the difference)
    bondangle_deg   how much the H-O-H angle differs from the true one (degrees, size)
    H_A, O_A        the distance (A) of each hydrogen / oxygen from its true position
For each: the median, the mean, the root mean square and the value 9 in 10 are below, over all
molecules (or atoms) of all starts. Also, for scale, how far a true molecule has turned and
travelled from where it started.

Part "long" reads a rollout.npz written by eval/long_rollout_water.py (R07). A rolled-out model
does not keep total momentum, so the box as a whole starts to travel; that travel is not heat. This
part removes it and reports, averaged over the starts:
    box_speed_A_per_ps                    speed of the box as a whole
    energy_change_K                       total energy per atom / 1.5 kB with the energy of the box's travel removed
    temperature_K                         of all atoms, with the box's travel removed
    temperature_H_K, temperature_O_K      of the hydrogens and of the oxygens, with the box's travel removed, at the
                                          saved states (every 10 steps)
    hydrogen speeds                       of every 100 hydrogens, how many have a speed in each band of 4 A per ps,
                                          at the start and over the last 2 ps, beside the share expected at the
                                          measured temperature (the Maxwell-Boltzmann spread)
    structure                             how often two oxygens, and an oxygen and a hydrogen of another molecule,
                                          sit at each distance, compared with atoms placed at random (1 = as at
                                          random): position and height of the first peak, start and last 2 ps.
                                          The height is read from 28 states at the start, so a change below about
                                          0.2 between start and end is within its scatter
    travel directions                     the average over the starts of the unit vector of the box's travel at the
                                          end; its length is near 1/sqrt(number of starts) when the directions are
                                          unrelated and 1 when all starts travel the same way

  python eval/direct_measures_water.py --selftest
  python eval/direct_measures_water.py short --traj results/eval/r02/trajectories.npz --out results/eval/direct/water_short.json
  python eval/direct_measures_water.py long --rollout results/eval/r07/main/rollout.npz --out results/eval/direct/water_long_main.json
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_water import FS, KB  # noqa: E402

N_MOL = 64
SPEED_EDGES = np.arange(0.0, 72.5, 4.0)                  # A per ps


# ---------------------------------------------------------------- one molecule against another

def molecule_measures(q, t, m):
    """q, t [..., 3 atoms, 3]: a molecule of the rollout and the same molecule of the exact trajectory (O, H, H);
    m [3] masses. Returns a dict of arrays [...] (per molecule) or [..., 2] (per bond / hydrogen)."""
    cq = (q * m[:, None]).sum(-2, keepdims=True) / m.sum()
    ct = (t * m[:, None]).sum(-2, keepdims=True) / m.sum()
    a, b = q - cq, t - ct
    # the turn R (a proper rotation) that makes sum_i m_i |R a_i - b_i|^2 smallest
    H = np.einsum("i,...ij,...ik->...jk", m, a, b)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("...ij,...jk->...ik", U, Vt)))
    D = np.zeros(U.shape)
    D[..., 0, 0] = D[..., 1, 1] = 1.0
    D[..., 2, 2] = d
    R = np.einsum("...ji,...jk,...lk->...il", Vt, D, U)
    turn = np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)))

    def bonds(x):
        return np.stack([np.linalg.norm(x[..., 1, :] - x[..., 0, :], axis=-1), np.linalg.norm(x[..., 2, :] - x[..., 0, :], axis=-1)], -1)

    def angle(x):
        u, v = x[..., 1, :] - x[..., 0, :], x[..., 2, :] - x[..., 0, :]
        c = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
        return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))

    return {"turn_deg": turn, "centre_A": np.linalg.norm((cq - ct)[..., 0, :], axis=-1),
            "bond_A": np.abs(bonds(q) - bonds(t)), "bondangle_deg": np.abs(angle(q) - angle(t)),
            "H_A": np.linalg.norm((q - t)[..., 1:, :], axis=-1), "O_A": np.linalg.norm((q - t)[..., 0, :], axis=-1)}


def spread(v, T):
    v = v.reshape(T, -1)
    return {"median": np.median(v, 1).tolist(), "mean": v.mean(1).tolist(), "root_mean_square": np.sqrt((v ** 2).mean(1)).tolist(),
            "nine_in_ten_below": np.percentile(v, 90, axis=1).tolist()}


def short(z, chains):
    xq = z["truth_q"]
    T, S = xq.shape[:2]
    numbers = z["numbers"]
    assert numbers.shape == (3 * N_MOL,) and (numbers.reshape(N_MOL, 3) == [8, 1, 1]).all(), "atoms are not in the order O, H, H"
    m = z["masses"][:3].astype(float)
    mols = lambda a: a.reshape(a.shape[0], a.shape[1], N_MOL, 3, 3)             # noqa: E731
    t = mols(xq)
    out = {"time_fs": (np.arange(T) * float(z["stride_fs"])).tolist(), "starts": int(S), "chains": {}}
    for c in chains:
        dq = z[f"{c}_dq"][:, :S].astype(float)                                   # the first copy
        if c in ("one", "half"):
            dq[0] = np.nan_to_num(dq[0])                                         # undefined at step 0 in the saved file: they start on the truth
        assert np.isfinite(dq).all(), f"{c}: non-finite values"
        M = molecule_measures(mols(xq + dq), t, m)
        out["chains"][c] = {k: spread(v, T) for k, v in M.items()}
    own = molecule_measures(t, np.broadcast_to(t[:1], t.shape), m)               # the truth against its own start
    out["true_molecule_from_its_start"] = {k: spread(own[k], T) for k in ("turn_deg", "centre_A")}
    return out


# ---------------------------------------------------------------- long rollouts

def expected_share(T, mass, edges):
    """Of every 100 atoms of this mass at temperature T (K), how many have a speed (A per ps) in each band between
    the edges: the Maxwell-Boltzmann spread."""
    a = math.sqrt(KB * T / mass) * FS * 1000.0                                   # spread of one velocity component, A per ps
    cdf = lambda v: math.erf(v / (a * math.sqrt(2.0))) - math.sqrt(2.0 / math.pi) * v / a * math.exp(-v * v / (2.0 * a * a))  # noqa: E731
    return np.array([100.0 * (cdf(edges[i + 1]) - cdf(edges[i])) for i in range(len(edges) - 1)])


def speeds_without_box_travel(p, m):
    """p [..., n, 3] momenta, m [n] masses -> speeds [..., n] in A per ps after removing the velocity of the whole box."""
    v = p / m[:, None] - p.sum(-2, keepdims=True) / m.sum()
    return np.linalg.norm(v, axis=-1) * FS * 1000.0


def how_often(q, a_sel, b_sel, box, same, edges):
    """q [F, n, 3] frames. How often an atom of a_sel and an atom of b_sel sit at each distance, compared with atoms
    placed at random in the box (1 = as at random). same=True: a_sel and b_sel are the same set (each pair once).
    same=False: an oxygen (index i in a_sel) is not paired with its own two hydrogens (indices 2i, 2i+1 in b_sel)."""
    counts = np.zeros(len(edges) - 1)
    na, nb = int(a_sel.sum()), int(b_sel.sum())
    own = (np.arange(na)[:, None] == (np.arange(nb)[None] // 2)) if not same else None
    for fr in q:
        d = fr[a_sel][:, None] - fr[b_sel][None]
        d -= box * np.round(d / box)
        r = np.linalg.norm(d, axis=-1)
        r = r[np.triu_indices(na, 1)] if same else r[~own]
        counts += np.histogram(r, edges)[0]
    pairs = na * (na - 1) / 2 if same else na * nb - 2 * na
    mid = 0.5 * (edges[1:] + edges[:-1])
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    return mid, counts / len(q) / pairs / shell * box ** 3


def long(z, last_ps=2.0, box=12.43):
    V = z["state_speed_of_the_whole_box_A_per_ps"]                               # [T, S]
    T, S = V.shape
    n_at = 3 * N_MOL
    stride = float(z["stride_fs"])
    mO, mH = 15.999, 1.008
    m = np.tile([mO, mH, mH], N_MOL)
    # check: the saved speed of the box is |total momentum| / total mass for these masses
    ppa = z["state_total_momentum_per_atom"]
    ok = V[-1] > 0
    mass_seen = float(np.median(ppa[-1, ok] * n_at * FS * 1000.0 / V[-1, ok])) if ok.any() else m.sum()
    assert abs(mass_seen - m.sum()) < 0.5, f"total mass in the file {mass_seen:.2f} against {m.sum():.2f}"
    assert V[0].max() < 1e-6, "the starts already have a travelling box; the energy change would include it"
    v_box = V / (FS * 1000.0)                                                    # A per ASE time unit
    travel = 0.5 * m.sum() * v_box ** 2                                          # eV per box
    E = z["state_potential_eV"] + z["state_kinetic_eV"]
    t_ps = np.arange(T) * stride / 1000.0
    # the same velocity V on every atom adds (total mass) V^2 / 2 to the kinetic energy of the box: the cross terms
    # cancel in the sum over all atoms, because the momenta measured from the travelling box add up to zero
    out = {"time_ps": t_ps.tolist(), "starts": int(S),
           "box_speed_A_per_ps": V.mean(1).tolist(),
           "energy_change_K": ((E - travel - E[0]) / n_at / (1.5 * KB)).mean(1).tolist(),
           "energy_change_with_box_travel_K": ((E - E[0]) / n_at / (1.5 * KB)).mean(1).tolist(),
           "temperature_K": (z["state_temperature_all_atoms_K"] - 2.0 * travel / (3 * n_at * KB)).mean(1).tolist()}
    # speeds and structure from the saved states
    sp, sq, ss = z["snap_p"].astype(float), z["snap_q"].astype(float), z["snap_steps"]
    is_o = np.arange(n_at) % 3 == 0
    late = ss * stride / 1000.0 >= t_ps[-1] - last_ps
    # hydrogens and oxygens separately: from the saved states, every atom's velocity measured from the travelling box
    s_every = speeds_without_box_travel(sp, m) / (FS * 1000.0)                   # [K, S, n], A per ASE time unit
    out["saved_state_time_ps"] = (ss * stride / 1000.0).tolist()
    out["temperature_H_K"] = (mH * s_every[..., ~is_o] ** 2).mean((1, 2)) / (3 * KB)
    out["temperature_O_K"] = (mO * s_every[..., is_o] ** 2).mean((1, 2)) / (3 * KB)
    out["temperature_H_K"], out["temperature_O_K"] = out["temperature_H_K"].tolist(), out["temperature_O_K"].tolist()
    edges = np.arange(0.0, 6.0001, 0.05)
    out["hydrogen_speeds"], out["structure"] = {"band_edges_A_per_ps": SPEED_EDGES.tolist()}, {"box_A": float(box)}
    for label, sel in (("start", ss == 0), (f"last {last_ps:g} ps", late)):
        s_all = speeds_without_box_travel(sp[sel], m)                            # [frames, S, n]
        h = s_all[..., ~is_o].ravel()
        t_h = float((mH * (h / (FS * 1000.0)) ** 2).mean() / (3 * KB))
        out["hydrogen_speeds"][label] = {"hydrogens": int(len(h)), "temperature_K": t_h,
                                         "measured_per_100": (np.histogram(h, SPEED_EDGES)[0] / len(h) * 100.0).tolist(),
                                         "expected_per_100": expected_share(t_h, mH, SPEED_EDGES).tolist()}
        frames = sq[sel].reshape(-1, n_at, 3)
        r, goo = how_often(frames, is_o, is_o, box, True, edges)
        _, goh = how_often(frames, is_o, ~is_o, box, False, edges)
        i1 = int(np.argmax(np.where((r > 2.3) & (r < 3.2), goo, -1.0)))
        j1 = int(np.argmax(np.where((r > 1.5) & (r < 2.3), goh, -1.0)))
        out["structure"][label] = {"oxygen_oxygen_first_peak_A": float(r[i1]), "oxygen_oxygen_first_peak_height": float(goo[i1]),
                                   "oxygen_hydrogen_first_peak_A": float(r[j1]), "oxygen_hydrogen_first_peak_height": float(goh[j1]),
                                   "distance_A": r.tolist(), "oxygen_oxygen": goo.tolist(), "oxygen_hydrogen": goh.tolist()}
    P = sp[-1].sum(-2)                                                           # [S, 3] total momentum at the last saved state
    u = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-300)
    out["travel_directions_at_the_end"] = {"mean_unit_vector": u.mean(0).tolist(), "its_length": float(np.linalg.norm(u.mean(0))),
                                           "length_expected_for_unrelated_directions": float(1.0 / math.sqrt(S))}
    return out


# ---------------------------------------------------------------- built-in test

def selftest():
    rng = np.random.default_rng(3)
    ok = True

    def report(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {name}: {'PASS' if cond else 'FAIL'}")

    m = np.array([15.999, 1.008, 1.008])
    w = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.9266, 0.0]])
    # a known turn about a random axis through the centre of mass, plus a shift
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    ang = np.radians(17.0)
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Rm = np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx
    c = (w * m[:, None]).sum(0) / m.sum()
    turned = (w - c) @ Rm.T + c + np.array([0.3, -0.4, 0.0])
    M = molecule_measures(turned, w, m)
    report("a molecule turned by 17 degrees and shifted by 0.5 A: turn 17 degrees, centre 0.5 A, bonds and angle unchanged",
           abs(M["turn_deg"] - 17.0) < 1e-8 and abs(M["centre_A"] - 0.5) < 1e-10 and M["bond_A"].max() < 1e-10 and M["bondangle_deg"] < 1e-8)
    stretched = w.copy()
    stretched[1, 0] += 0.05
    M = molecule_measures(stretched, w, m)
    report("one bond stretched by 0.05 A: that bond differs by 0.05 A, the other by 0, and its hydrogen is 0.05 A away",
           np.allclose(M["bond_A"], [0.05, 0.0], atol=1e-12) and np.allclose(M["H_A"], [0.05, 0.0], atol=1e-12) and M["O_A"] == 0.0)
    mirror = w * np.array([1.0, 1.0, -1.0]) + np.array([0, 0, 0.0])
    report("identical molecules: every measure is zero", all(np.max(v) < 1e-6 for v in molecule_measures(mirror, w, m).values()))

    # expected shares: add up to 100, and match speeds drawn at 300 K
    e = expected_share(300.0, 1.008, np.append(SPEED_EDGES, 1e4))
    v = rng.normal(size=(400000, 3)) * math.sqrt(KB * 300.0 / 1.008) * FS * 1000.0
    got = np.histogram(np.linalg.norm(v, axis=-1), SPEED_EDGES)[0] / len(v) * 100.0
    report("expected shares add up to 100 and match speeds drawn at 300 K (largest gap below 0.2 in 100)",
           abs(e.sum() - 100.0) < 1e-9 and np.abs(got - e[:-1]).max() < 0.2)

    # the travel of the whole box is removed from speeds; and adds exactly m V^2 / (3 kB) to each atom's temperature on average
    mm = np.tile(m, 8)
    p = rng.normal(size=(5, 24, 3)) * np.sqrt(mm[:, None] * KB * 300.0)
    p -= mm[:, None] * (p.sum(-2, keepdims=True) / mm.sum())
    Vb = np.array([0.02, -0.01, 0.03])
    report("the same velocity added to every atom does not change the speeds measured without the box's travel",
           np.allclose(speeds_without_box_travel(p, mm), speeds_without_box_travel(p + mm[:, None] * Vb, mm), atol=1e-9))
    # temperatures of hydrogens and oxygens from those speeds are the temperatures in the box's own frame
    sv = speeds_without_box_travel(p + mm[:, None] * Vb, mm) / (FS * 1000.0)
    is_h = np.arange(24) % 3 != 0
    t_h = (1.008 * sv[:, is_h] ** 2).mean() / (3 * KB)
    t_direct = ((p[:, is_h] ** 2).sum(-1) / 1.008).mean() / (3 * KB)
    report("the hydrogens' temperature from those speeds equals their temperature before the box was set travelling",
           abs(t_h - t_direct) < 1e-9 * t_direct)

    # structure: atoms placed at random give 1 at every distance
    box = 12.43
    q = rng.uniform(0, box, size=(60, 192, 3))
    is_o = np.arange(192) % 3 == 0
    edges = np.arange(1.0, 6.0001, 0.5)
    _, goo = how_often(q, is_o, is_o, box, True, edges)
    _, goh = how_often(q, is_o, ~is_o, box, False, edges)
    report("atoms placed at random: how often two sit at each distance is 1 (within 0.05) for both kinds of pair",
           np.abs(goo - 1.0).max() < 0.05 and np.abs(goh - 1.0).max() < 0.05)
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", nargs="?", choices=["short", "long"])
    ap.add_argument("--traj")
    ap.add_argument("--rollout")
    ap.add_argument("--chains", default="model,one,flip,random")
    ap.add_argument("--box_A", type=float, default=12.43,
                    help="side of the periodic box (A); the rollout file does not hold it. 12.43 is the box of the water data (notes/decisions.md)")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest or args.part is None:
        sys.exit(0 if selftest() else 1)
    passed = selftest()
    if args.part == "short":
        with np.load(args.traj, allow_pickle=False) as f:
            chains = [c for c in args.chains.split(",") if f"{c}_dq" in f.files]
            z = {k: f[k] for k in ["truth_q", "numbers", "masses", "stride_fs"] + [f"{c}_dq" for c in chains]}
        out = short(z, chains)
        out["source"] = args.traj
    else:
        with np.load(args.rollout, allow_pickle=False) as f:
            z = {k: f[k] for k in f.files if k.startswith(("state_", "snap_")) or k == "stride_fs"}
        out = long(z, box=args.box_A)
        out["source"] = args.rollout
    out["built_in_test"] = bool(passed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, allow_nan=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
