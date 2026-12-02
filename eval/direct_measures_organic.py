"""
Direct measures on the saved organic results (R04: exact trajectories for 192 fs; R09: our model rolled out for
5 ps with no corrections). Each measure stands on its own. Nothing is run on a model here: the script only reads
results/eval/r04/trajectories.npz and results/eval/r09/rollout.npz.

Written on 2 Dec 2026 to put into the repository the calculations behind sections 1, 4, 6 and 7 of the report
"Failure modes of our FlashMD rollouts", which were first done in scratch scripts.

Three sets of rollouts are used. Every rollout is in exactly one of them:
  "runaway"                        total energy more than 500 K per atom above the start at its last followed step.
                                   A runaway that was stopped later stays in this set (it is counted up to its stop).
  "stopped without running away"   stopped (a bond at twice its starting length, or no energy) and not a runaway.
                                   These rollouts are in neither of the two sets that are followed in time
                                   (A and B below), from the first saved state on.
  "neither"                        the others.
Section D compares the runaways with all the others ("not runaway" = the other two sets together).

What is measured

A. Hydrogens against heavier atoms, in temperature (K).
   In equilibrium every atom has the same average energy of motion, whatever its mass. One exception matters here:
   when the molecule as a whole is at rest (total momentum zero), the motion that is left is shared so that an atom
   of mass m in a molecule of mass M has, on average,  p^2 / m = 3 kB T (1 - m / M).  A heavy atom in a small
   molecule therefore reads colder than a hydrogen. "Expected" below is this factor, averaged over the atoms of a
   class, times the temperature T of the motion that is left (T = the temperature of all atoms / (1 - 1/N)).
   In this section the travel of the whole molecule is removed before any temperature is taken.
     truth (R04): is every molecule at rest; measured gap, expected gap, and their difference, per group.
     rollouts (R09): pooled temperatures of hydrogens and heavier atoms and their expected values at every saved
     state, for the runaways and for the set "neither".
B. Very fast hydrogens: of 100 hydrogens, how many move faster than twice the typical (root mean square) hydrogen
   speed of their own molecule (travel of the molecule removed). The value for the right spread of speeds
   (Maxwell-Boltzmann) depends on how many hydrogens the molecule has (it is 0 for 4 or fewer and 0.74 only for very
   many), so it is found by drawing random speeds for every number of hydrogens, and each window of each set gets
   its own expected value, weighted as the speeds that were counted in it. Windows hold 5 saved states; saved states
   left over at the end (fewer than 5) join the last window.
C. Bonds: for every start, the longest any bond gets in the exact 192 fs trajectory, against its length at the start;
   the rollouts that were stopped, with the energy change at their last followed step. (For a rollout stopped by a
   bond that is the step at which the bond was found beyond twice its length.)
D. Runaways: how many, how they are spread over molecules (each molecule has 3 starts), their start temperatures,
   the size of the first mistake.
E. Start temperature against temperature at 5 ps for the set "neither" (temperatures averaged over the first 192 fs
   and over the last 0.5 ps, to reduce the noise of a single instant). Given twice: with the travel of the whole
   molecule in the temperature (as in R09's own numbers), and with the travel removed (the motion inside the
   molecule only). "Travel removed" here is (energy of motion inside the molecule) / (1.5 kB N) for N atoms: the
   "temperature of all atoms" of A, not its T, which is larger by 1 / (1 - 1/N). Start and end are treated alike.
   The travel is taken from the saved speed of the whole molecule, which is the change of that speed since the
   start; the starts are at rest, so the two are the same (the program stops if a start of R04 is not at rest).

Units: energies per atom are divided by 1.5 kB and given in kelvin, as everywhere in this series.

A second use (R11): --bonds_of reads any file in R04's layout (the exact trajectory and chains stored as differences
from it) and gives, for the exact trajectory and for each chain named in --chains, the longest any bond gets in each
rollout against its length at the start, and which rollouts reach 1.5 and 2 times. Bonds are found at the first
time of the exact trajectory and looked at only at the times the file holds (for a 64 fs model: 3 times after the
start).

A value that does not exist (a molecule without a bond, an empty set) is written as null.

  python eval/direct_measures_organic.py --selftest
  python eval/direct_measures_organic.py --r04 results/eval/r04/trajectories.npz --r09 results/eval/r09/rollout.npz \
      --out results/eval/r09/direct_organic.json
  python eval/direct_measures_organic.py --bonds_of results/eval/r11/64fs/trajectories.npz --chains published,model \
      --out results/eval/r11/64fs/bonds.json
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_organic import MASS, find_bonds  # noqa: E402
from breakdown_water import FS, KB  # noqa: E402

RUNAWAY_K = 500.0            # a rollout "runs away" if its total energy ends more than this far above its start (K per atom)
FAST = 2.0                   # "very fast": faster than this many times the typical hydrogen speed of the molecule
AT_REST = 1e-3               # A per ps: a start of the exact trajectories counts as at rest below this speed of the whole molecule
SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O"}


def masses_of(numbers):
    """[S, n] atomic numbers (0 = no atom) -> [S, n] masses (amu), 0 where there is no atom."""
    m = np.zeros(numbers.shape)
    for z, mm in MASS.items():
        m[numbers == z] = mm
    assert (m[numbers > 0] > 0).all(), "an element without a mass"
    return m


def class_temperatures(p, numbers, remove_travel=True):
    """p [S, n, 3] momenta (padding may hold anything), numbers [S, n]. Returns per start: the temperature (K) of the
    hydrogens, of the heavier atoms and of all atoms, each as (sum of m v^2 over the class) / (3 kB x atoms in the
    class), with the velocity of the whole molecule subtracted first if remove_travel. NaN where a class is empty."""
    present = numbers > 0
    m = masses_of(numbers)
    p = np.where(present[:, :, None], p, 0.0)
    v = p / np.where(present, m, 1.0)[:, :, None]
    if remove_travel:
        v = v - (p.sum(1) / m.sum(1)[:, None])[:, None, :]
    mv2 = np.where(present, m * (v ** 2).sum(-1), 0.0)

    def temp(mask):
        n = mask.sum(1)
        return np.where(n > 0, (mv2 * mask).sum(1) / np.maximum(n, 1) / (3 * KB), np.nan)
    return temp(numbers == 1), temp(numbers > 1), temp(present)


def expected_factors(numbers):
    """Per start: the factor (1 - m/M) averaged over the hydrogens, over the heavier atoms, and over all atoms
    (= 1 - 1/N). See the note at the top."""
    present = numbers > 0
    m = masses_of(numbers)
    f = np.where(present, 1.0 - m / m.sum(1, keepdims=True), 0.0)

    def mean(mask):
        n = mask.sum(1)
        return np.where(n > 0, (f * mask).sum(1) / np.maximum(n, 1), np.nan)
    return mean(numbers == 1), mean(numbers > 1), mean(present)


def by_molecule(x, molecule):
    """Mean over molecules of each molecule's mean, and its standard error over molecules."""
    names = sorted(set(molecule.tolist()))
    a = np.array([np.mean(x[molecule == q]) for q in names])
    return float(a.mean()), (float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")), len(a)


def pooled(t, n):
    """Atom-weighted mean of per-start temperatures t with n atoms each."""
    return float((t * n).sum() / n.sum()) if n.sum() > 0 else float("nan")


def speed_ratios(p, numbers):
    """For one state of every start: each hydrogen's speed (travel of the molecule removed) divided by the root mean
    square hydrogen speed of its own molecule. Returns a list of arrays, one per start (empty if fewer than 2
    hydrogens or a value is not a number)."""
    present = numbers > 0
    m = masses_of(numbers)
    out = []
    for s in range(numbers.shape[0]):
        n = int(present[s].sum())
        h = numbers[s, :n] == 1
        ps = p[s, :n]
        if h.sum() < 2 or not np.isfinite(ps).all():
            out.append(np.array([]))
            continue
        v = np.linalg.norm(ps / m[s, :n, None] - ps.sum(0) / m[s, :n].sum(), axis=-1)[h]
        out.append(v / np.sqrt((v ** 2).mean()))
    return out


def expected_fast_share(n_hydrogens, rng, draws=4000):
    """Of 100 hydrogens, how many exceed FAST x the root mean square speed of their molecule when every velocity
    component is drawn from one normal distribution (the Maxwell-Boltzmann spread). Molecules weighted by their
    number of hydrogens. The constraint of a molecule at rest is ignored."""
    tot, w = 0.0, 0
    for n in n_hydrogens:
        if n < 2:
            continue
        v = np.linalg.norm(rng.normal(size=(draws, int(n), 3)), axis=-1)
        tot += float((v / np.sqrt((v ** 2).mean(1, keepdims=True)) > FAST).mean()) * int(n)
        w += int(n)
    return 100.0 * tot / w if w else float("nan")


def fast_reference(n_values, rng, speeds=2_000_000):
    """{number of hydrogens: expected share (in 100) of very fast hydrogens for the right spread of speeds}, each from
    about `speeds` random speeds. 0 for fewer than 2 hydrogens (such molecules give no speed ratios)."""
    return {int(n): (expected_fast_share([int(n)], rng, draws=max(1, speeds // int(n))) if n >= 2 else 0.0)
            for n in sorted(set(int(v) for v in n_values))}


def clean(o):
    """The same structure with every number that does not exist (NaN, infinite) replaced by None, for strict JSON."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [clean(v) for v in (o.tolist() if isinstance(o, np.ndarray) else o)]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.str_):
        return str(o)
    return o


def write_json(out, path):
    """Strict JSON under a temporary name, then renamed: a file that exists under its final name is complete."""
    with open(path + ".tmp", "w") as f:
        json.dump(clean(out), f, indent=1, allow_nan=False)
    os.replace(path + ".tmp", path)


def read_bond_file(path, chains):
    """A file in R04's layout -> (the arrays bonds_in_chains needs, the chains of `chains` that the file holds).
    A chain saved with several copies per start is cut to its first copy."""
    with np.load(path, allow_pickle=False) as f:
        chains = [c for c in chains if f"{c}_dq" in f.files]
        zb = {k: f[k] for k in ["numbers", "split", "truth_q", "stride_fs"] + [f"{c}_dq" for c in chains]}
    S = zb["numbers"].shape[0]
    for c in chains:
        assert zb[f"{c}_dq"].shape[1] % S == 0, f"{c}: not a whole number of copies per start"
        zb[f"{c}_dq"] = zb[f"{c}_dq"][:, :S]
    return zb, chains


def longest_bond(q, numbers):
    """q [T, n, 3] one molecule. Bonds are found in the first frame. Returns (largest length / starting length over
    all bonds and times, index of the time, i, j, starting length, largest length); None if the molecule has no bond."""
    i, j, _ = find_bonds(q[:1], numbers)
    if len(i) == 0:
        return None
    d = np.linalg.norm(q[:, i] - q[:, j], axis=-1)
    r = d / d[0]
    t, b = np.unravel_index(int(np.argmax(r)), r.shape)
    return float(r[t, b]), int(t), int(i[b]), int(j[b]), float(d[0, b]), float(d[t, b])


def bonds_in_chains(z, chains):
    """z: a file in R04's layout. For "truth" and every chain: per start, the longest any bond gets over the times of
    the file, against its length at the start (bonds are found in the first time of the exact trajectory, where every
    chain starts). A rollout with a value that is not a number gets NaN and is counted separately."""
    numbers, split = z["numbers"], z["split"]
    present = numbers > 0
    S = numbers.shape[0]
    xq = z["truth_q"]
    out = {"times_looked_at_after_the_start": int(xq.shape[0] - 1), "time_between_them_fs": float(z["stride_fs"]), "chains": {}}
    for c in ["truth"] + list(chains):
        ratio = np.full(S, np.nan)
        no_bond = []
        for s in range(S):
            n = int(present[s].sum())
            q = xq[:, s, :n].astype(float)
            if c != "truth":
                d = z[f"{c}_dq"][:, s, :n].astype(float)
                assert (d[0] == 0).all(), f"{c}: start {s} does not start on the exact trajectory"
                q = q + d
            if not np.isfinite(q).all():
                continue
            r = longest_bond(q, numbers[s, :n])
            if r is None:
                no_bond.append(s)
            else:
                ratio[s] = r[0]
        groups = {}
        for g in ("train", "test"):
            i = np.flatnonzero(split == g)
            got = i[np.isfinite(ratio[i])]
            groups[g] = {"starts": int(len(i)), "starts_with_a_ratio": int(len(got)),
                         "largest": float(ratio[got].max()) if len(got) else None, "median": float(np.median(ratio[got])) if len(got) else None,
                         "starts_at_1.5_or_more": [int(v) for v in got[ratio[got] >= 1.5]], "starts_at_2_or_more": [int(v) for v in got[ratio[got] >= 2.0]]}
        out["chains"][c] = {"groups": groups, "per_start": [float(v) for v in ratio], "starts_without_a_bond": no_bond}
    return out


def formula(numbers_row):
    return "".join(f"{SYMBOL[z]}{int((numbers_row == z).sum())}" for z in (6, 1, 7, 8) if (numbers_row == z).any())


def truth_part(z4):
    """A (truth) and C (truth) from R04's file."""
    numbers, split, molecule = z4["numbers"], z4["split"], z4["molecule"]
    present = numbers > 0
    S = numbers.shape[0]
    m = masses_of(numbers)
    xp = np.where(present[None, :, :, None], z4["truth_p"].astype(float), 0.0)
    speed = np.linalg.norm(xp.sum(2), axis=-1) / m.sum(1)[None] * FS * 1000.0            # [T, S], A per ps (a velocity in the file's units x FS x 1000)
    T_ = xp.shape[0]
    th, tx, ta = (np.mean([class_temperatures(xp[t], numbers)[k] for t in range(T_)], axis=0) for k in range(3))
    fh, fx, fa = expected_factors(numbers)
    tb = ta / fa                                                                         # temperature of the motion that is left
    nh, nx = (numbers == 1).sum(1), (numbers > 1).sum(1)
    out = {"whole_molecule_speed_A_per_ps": {"median": float(np.median(speed)), "largest": float(speed.max()),
                                             "largest_at_the_start": float(speed[0].max())}, "groups": {}}
    for g in ("train", "test"):
        i = np.flatnonzero((split == g) & (nh > 0) & (nx > 0))
        if len(i) == 0:                                                                  # no start of this group has both kinds of atom
            continue
        gap, exp = th[i] - tx[i], tb[i] * (fh[i] - fx[i])
        out["groups"][g] = {
            "starts": int(len(i)), "molecules": by_molecule(gap, molecule[i])[2],
            "atoms_per_molecule": {"smallest": int(present[i].sum(1).min()), "median": float(np.median(present[i].sum(1))), "largest": int(present[i].sum(1).max())},
            "hydrogens_minus_heavier_K": {"measured": by_molecule(gap, molecule[i])[:2], "expected": by_molecule(exp, molecule[i])[0],
                                          "measured_minus_expected": by_molecule(gap - exp, molecule[i])[:2],
                                          "median_measured": float(np.median(gap)), "median_expected": float(np.median(exp))},
            "hydrogens_over_expected": by_molecule(th[i] / (tb[i] * fh[i]), molecule[i])[:2],
            "heavier_over_expected": by_molecule(tx[i] / (tb[i] * fx[i]), molecule[i])[:2],
            "pooled_K": {"hydrogens": pooled(th[i], nh[i]), "hydrogens_expected": pooled(tb[i] * fh[i], nh[i]),
                         "heavier": pooled(tx[i], nx[i]), "heavier_expected": pooled(tb[i] * fx[i], nx[i])},
            "mean_over_starts_K": {"hydrogens": float(th[i].mean()), "heavier": float(tx[i].mean())},
        }
    ratios, long_ones = [], []
    xq = z4["truth_q"]
    for s in range(S):
        n = int(present[s].sum())
        r = longest_bond(xq[:, s, :n], numbers[s, :n])
        ratios.append(r[0] if r else float("nan"))
        if r and r[0] > 1.45:
            long_ones.append({"start": s, "split": str(split[s]), "molecule": str(molecule[s]), "formula": formula(numbers[s]),
                              "bond": SYMBOL[int(numbers[s, r[2]])] + "-" + SYMBOL[int(numbers[s, r[3]])], "start_length_A": r[4],
                              "longest_A": r[5], "ratio": r[0], "at_fs": r[1] * float(z4["stride_fs"])})
    have = [v for v in ratios if np.isfinite(v)]                                          # a molecule without a bond has no ratio
    out["longest_bond_ratio_in_192_fs"] = {"per_start": ratios, "median": float(np.median(have)) if have else None,
                                          "largest": float(max(have)) if have else None, "above_1.45": long_ones}
    return out


def rollout_part(z9, truth_ratio, rng):
    """A (rollouts), B, C (stopped rollouts), D and E from R09's file. The three sets are described at the top."""
    done = int(z9["steps_done"])
    numbers, split, molecule = z9["numbers"], z9["split"], z9["molecule"]
    present = numbers > 0
    S = numbers.shape[0]
    N = present.sum(1)
    stride = float(z9["stride_fs"])
    alive = z9["alive_at"][:done + 1]
    K = z9["state_kinetic_eV"][:done + 1]
    E = K + z9["state_potential_eV"][:done + 1]
    unit = 1.5 * KB * N
    # the part of the energy of motion that is the travel of the whole molecule: 0.5 M v^2, v from A per ps to the file's units
    K_travel = 0.5 * masses_of(numbers).sum(1)[None] * (z9["state_speed_A_per_ps"][:done + 1] / (FS * 1000.0)) ** 2
    dE, T, T_inner = (E - E[0]) / unit, K / unit, (K - K_travel) / unit
    n0 = int(round(192.0 / stride))                                                      # steps in the first 192 fs
    n1 = int(round(500.0 / stride))                                                      # steps in the last 0.5 ps
    assert alive[0].all(), "a rollout is not followed even at its start"
    assert done >= max(n0, n1), "the rollouts are shorter than the 0.5 ps over which the end temperature is averaged"
    assert len(z9["snap_steps"]) and int(z9["snap_steps"][0]) <= done, "the file holds no saved state"
    last = np.array([np.flatnonzero(alive[:, s])[-1] for s in range(S)])                 # the last followed step of every rollout
    fin = dE[last, np.arange(S)]
    assert np.isfinite(fin).all(), "a rollout has no energy at its last followed step"
    run = fin > RUNAWAY_K
    stopped = z9["broke_step"] >= 0
    neither = ~run & ~stopped
    nh, nx = (numbers == 1).sum(1), (numbers > 1).sum(1)
    both = (nh > 0) & (nx > 0)
    fh, fx, fa = expected_factors(numbers)
    out = {"steps_done": done, "runaway_limit_K": RUNAWAY_K, "rollouts": int(S), "runaway": int(run.sum()),
           "of_the_runaway_stopped_later": int((run & stopped).sum()), "stopped_without_running_away": int((~run & stopped).sum()),
           "neither": int(neither.sum())}
    assert out["runaway"] + out["stopped_without_running_away"] + out["neither"] == S

    # A: hydrogens and heavier atoms at every saved state (a rollout is counted while it is followed and its saved state holds numbers)
    snap_steps, sp = z9["snap_steps"], z9["snap_p"]
    rows = []
    for kk, st in enumerate(snap_steps):
        st = int(st)
        if st > done:
            break
        finite = np.isfinite(np.where(present[:, :, None], sp[kk], 0.0)).reshape(S, -1).all(1)
        th, tx, ta = class_temperatures(sp[kk], numbers)
        tb = ta / fa
        row = {"t_ps": st * stride / 1000.0}
        for name, sel in (("neither", neither), ("runaway", run)):
            i = np.flatnonzero(sel & both & finite & alive[st])
            row[name] = {"rollouts": int(len(i)), "hydrogens_K": pooled(th[i], nh[i]), "heavier_K": pooled(tx[i], nx[i]),
                         "hydrogens_expected_K": pooled(tb[i] * fh[i], nh[i]), "heavier_expected_K": pooled(tb[i] * fx[i], nx[i])}
        rows.append(row)
    out["hydrogens_and_heavier"] = rows

    # B: very fast hydrogens, in windows of 5 saved states (saved states left over at the end join the last window)
    usable = [kk for kk, st in enumerate(snap_steps) if int(st) <= done]
    ratios = [speed_ratios(sp[kk], numbers) for kk in usable]
    ref = fast_reference(nh, rng)
    chunks = [list(range(a, min(a + 5, len(usable)))) for a in range(0, len(usable), 5)]
    if len(chunks) > 1 and len(chunks[-1]) < 5:
        left_over = chunks.pop()
        chunks[-1] = chunks[-1] + left_over
    windows = []
    for ks in chunks:
        w = {"from_ps": int(snap_steps[usable[ks[0]]]) * stride / 1000.0, "to_ps": int(snap_steps[usable[ks[-1]]]) * stride / 1000.0,
             "saved_states": len(ks)}
        for name, sel in (("all", np.ones(S, bool)), ("neither", neither), ("runaway", run)):
            counted = [(k, s) for k in ks for s in np.flatnonzero(sel) if alive[int(snap_steps[usable[k]]), s] and len(ratios[k][s])]
            r = np.concatenate([ratios[k][s] for k, s in counted]) if counted else np.array([])
            assert len(r) == sum(int(nh[s]) for _, s in counted)
            w[name] = {"speeds": int(len(r)), "fast_in_100": float(100.0 * (r > FAST).mean()) if len(r) else None,
                       # the right spread of speeds for the same molecules, weighted as the speeds counted here
                       "expected_in_100": float(sum(int(nh[s]) * ref[int(nh[s])] for _, s in counted) / len(r)) if len(r) else None}
        windows.append(w)
    out["fast_hydrogens"] = {"expected_in_100_by_number_of_hydrogens": {str(k): v for k, v in ref.items()}, "windows": windows}

    # C: the stopped rollouts
    ratio_long = z9["state_bond_ratio_longest"][:done + 1]
    out["stopped_rollouts"] = [
        {"start": int(s), "split": str(split[s]), "molecule": str(molecule[s]), "formula": formula(numbers[s]), "atoms": int(N[s]),
         "also_a_runaway": bool(run[s]), "stopped_at_fs": float(int(z9["broke_step"][s]) * stride),
         "last_followed_step_fs": float(int(last[s]) * stride), "energy_change_at_last_followed_step_K": float(fin[s]),
         "start_temperature_K": float(T[0, s]), "motion_energy_start_eV": float(K[0, s]), "motion_energy_at_last_followed_step_eV": float(K[last[s], s]),
         "longest_bond_ratio_last_5_followed_steps": [float(v) for v in ratio_long[max(last[s] - 4, 0):last[s] + 1, s]],
         "truth_longest_bond_ratio_in_192_fs": float(truth_ratio[s]) if truth_ratio is not None else None}
        for s in np.flatnonzero(stopped)]

    # D: runaways against all the others ("not runaway" includes the rollouts stopped without running away)
    mp0 = z9["mistake_position_A"][0, :, 0]                                              # the first step's mistake, hydrogens

    def med(x, sel):
        x = x[sel]
        x = x[np.isfinite(x)]
        return float(np.median(x)) if len(x) else None
    groups = {}
    for g in ("train", "test"):
        i = split == g
        names = sorted(set(molecule[i].tolist()))
        per = [int(run[i & (molecule == q)].sum()) for q in names]
        size = [int((i & (molecule == q)).sum()) for q in names]
        groups[g] = {"rollouts": int(i.sum()), "runaway": int(run[i].sum()),
                     "molecules_by_number_of_runaway_starts": {str(c): int(sum(1 for v in per if v == c)) for c in range(max(size) + 1)},
                     "start_temperature_median_K": {"runaway": med(T[0], i & run), "not_runaway": med(T[0], i & ~run)},
                     "first_mistake_hydrogens_median_A": {"runaway": med(mp0, i & run), "not_runaway": med(mp0, i & ~run)}}
    molecules = [{"molecule": str(q), "split": str(split[molecule == q][0]), "formula": formula(numbers[np.flatnonzero(molecule == q)[0]]),
                  "atoms": int(N[np.flatnonzero(molecule == q)[0]]), "runaway_starts": int(run[molecule == q].sum()), "starts": int((molecule == q).sum()),
                  "start_temperatures_K": [float(v) for v in T[0, molecule == q]], "energy_change_at_last_followed_step_K": [float(v) for v in fin[molecule == q]]}
                 for q in sorted(set(molecule[run].tolist()))]
    first = [float(np.argmax(dE[:, s] > 100.0) * stride / 1000.0) for s in np.flatnonzero(run)]
    out["runaways"] = {"groups": groups, "molecules": molecules, "start_temperature_range_K": [float(T[0, run].min()), float(T[0, run].max())] if run.any() else None,
                       "first_100_K_above_start_ps": {"median": float(np.median(first)), "earliest": float(min(first)), "latest": float(max(first))} if first else None,
                       "first_mistake_hydrogens_median_A": {"runaway": med(mp0, run), "not_runaway": med(mp0, ~run)}}

    # E: start temperature against temperature at the end, for the set "neither" (followed to the end, so every value exists)
    def start_against_end(Tm):
        t0, te = Tm[:n0 + 1].mean(0), Tm[done - n1:done + 1].mean(0)
        bands = []
        for lo, hi in ((0, 300), (300, 600), (600, 900), (900, 1200), (1200, 3000)):
            i = neither & (t0 >= lo) & (t0 < hi)
            if i.any():
                bands.append({"start_from_K": lo, "start_to_K": hi, "rollouts": int(i.sum()), "start_median_K": float(np.median(t0[i])),
                              "end_median_K": float(np.median(te[i])), "end_quarter_K": [float(v) for v in np.percentile(te[i], [25, 75])],
                              "energy_change_median_K": float(np.median(fin[i]))})
        return {"bands": bands, "line_slope": float(np.polyfit(t0[neither], te[neither], 1)[0]) if neither.sum() > 2 else None,
                "correlation": float(np.corrcoef(t0[neither], te[neither])[0, 1]) if neither.sum() > 2 else None}
    out["start_against_end_temperature"] = {
        "rollouts": int(neither.sum()), "averaged_over_steps": {"start": [0, n0], "end": [done - n1, done]},
        "with_the_travel_of_the_molecule": start_against_end(T), "travel_removed": start_against_end(T_inner),
        "travel_at_the_end_as_K_per_atom_median": float(np.median((K_travel / unit)[done - n1:done + 1].mean(0)[neither])) if neither.any() else None}
    return out


def selftest():
    rng = np.random.default_rng(0)
    ok = True

    def report(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {name}: {'PASS' if cond else 'FAIL'}")

    # molecules: C H4 (5 atoms), C2 H6 O (9 atoms), padded to 10 columns
    rows = [[6, 1, 1, 1, 1], [6, 6, 8, 1, 1, 1, 1, 1, 1]]
    numbers = np.zeros((2, 10), int)
    for s, r in enumerate(rows):
        numbers[s, :len(r)] = r
    m = masses_of(numbers)
    report("masses: 0 where there is no atom, the table's value elsewhere", m[0, 5] == 0 and m[0, 0] == MASS[6] and m[1, 2] == MASS[8])

    # random momenta at 600 K, many copies of each molecule
    C = 20000
    big = np.repeat(numbers, C, axis=0)
    mm = masses_of(big)
    p = rng.normal(size=big.shape + (3,)) * np.sqrt(np.where(big > 0, mm, 1.0) * KB * 600.0)[:, :, None]
    p[big == 0] = np.nan                                                          # padding must not matter
    th, tx, ta = class_temperatures(p, big, remove_travel=False)
    report("free random momenta at 600 K: hydrogens, heavier atoms and all atoms read 600 K (within 1%)",
           all(abs(np.nanmean(t[k * C:(k + 1) * C]) - 600.0) < 6.0 for t in (th, tx, ta) for k in range(2)))
    # the same with the travel of each molecule removed: the note's factors
    th, tx, ta = class_temperatures(p, big, remove_travel=True)
    fh, fx, fa = expected_factors(numbers)
    good = True
    for k in range(2):
        for t, f in ((th, fh), (tx, fx), (ta, fa)):
            good &= abs(np.mean(t[k * C:(k + 1) * C]) / 600.0 - f[k]) < 0.01
    report("with the molecule at rest, each class reads 600 K x the average of (1 - m/M) over the class (within 1%)", good)
    report("the factors: methane's carbon 1 - 12.011/16.043, its hydrogens 1 - 1.008/16.043, all atoms 1 - 1/5",
           abs(fx[0] - (1 - 12.011 / 16.043)) < 1e-9 and abs(fh[0] - (1 - 1.008 / 16.043)) < 1e-9 and abs(fa[0] - 0.8) < 1e-9)
    report("removing the travel by hand gives the same temperatures",
           np.allclose(class_temperatures(np.where((big > 0)[:, :, None], p, 0.0) - (mm / mm.sum(1, keepdims=True))[:, :, None]
                                          * np.where((big > 0)[:, :, None], p, 0.0).sum(1)[:, None, :], big, remove_travel=False)[0], th))
    only_h = np.array([[1, 1, 0]])
    a, b, c = class_temperatures(rng.normal(size=(1, 3, 3)), only_h)
    report("a molecule with no heavier atom gives NaN for that class and a number for the others", np.isnan(b[0]) and np.isfinite(a[0]) and np.isfinite(c[0]))

    # very fast hydrogens: for many hydrogens per molecule the share above twice the root mean square speed is 0.74 in 100
    e = expected_fast_share([400] * 5, rng, draws=400)
    report(f"right spread, 400 hydrogens per molecule: {e:.2f} in 100 exceed twice the typical speed (0.74 expected)", abs(e - 0.74) < 0.05)
    hydro = np.ones((1, 50), int)
    v = np.zeros((1, 50, 3))
    v[0, :, 0] = 1.0
    v[0, 0, 0] = 10.0                                                             # one hydrogen ten times faster than the others
    r = speed_ratios(v * MASS[1] + 7.0 * MASS[1], hydro)[0]                       # plus a common velocity, which must not matter
    report("speed ratios: one hydrogen at ten times the speed of 49 others is the only one above 2, whatever the common velocity",
           (r > FAST).sum() == 1 and r[0] > FAST and abs(np.sqrt((r ** 2).mean()) - 1.0) < 1e-9)
    report("a molecule with one hydrogen, or with a value that is not a number, gives no speed ratios",
           len(speed_ratios(np.ones((1, 3, 3)), np.array([[6, 1, 0]]))[0]) == 0 and len(speed_ratios(np.full((1, 2, 3), np.nan), np.array([[1, 1]]))[0]) == 0)

    # bonds: a C-H bond that goes from 1.09 A to 2.18 A at the third of four times
    q = np.zeros((4, 3, 3))
    q[:, 1, 0] = [1.09, 1.20, 2.18, 1.50]
    q[:, 2, 1] = 1.43                                                             # an oxygen 1.43 A away, fixed
    r = longest_bond(q, np.array([6, 1, 8]))
    report("longest bond: 2.0 times its starting length, at the third time, between the carbon and the hydrogen",
           abs(r[0] - 2.0) < 1e-9 and r[1] == 2 and {r[2], r[3]} == {0, 1} and abs(r[4] - 1.09) < 1e-9 and abs(r[5] - 2.18) < 1e-9)
    report("a molecule with no bond gives None", longest_bond(np.array([[[0, 0, 0], [9.0, 0, 0]]]), np.array([6, 6])) is None)
    report("formula", formula(np.array([6, 1, 1, 8, 0, 1])) == "C1H3O1")
    report("by molecule: the mean of the molecule means and its standard error",
           by_molecule(np.array([1.0, 3.0, 10.0]), np.array(["a", "a", "b"])) == (6.0, 4.0, 2))

    report("pooled: the atom-weighted mean of 100 K (1 atom) and 300 K (3 atoms) is 250 K", pooled(np.array([100.0, 300.0]), np.array([1, 3])) == 250.0)
    c = clean({"a": float("nan"), "b": [1.0, np.float64("inf"), np.int64(3)], "c": (2.5, None), "d": "x", "e": np.bool_(True),
               "f": np.array([1.5, np.nan]), "g": np.str_("y")})
    report("clean: a number that does not exist becomes null, numpy values become plain ones, the rest is kept",
           c == {"a": None, "b": [1.0, None, 3], "c": [2.5, None], "d": "x", "e": True, "f": [1.5, None], "g": "y"}
           and json.dumps(c, allow_nan=False) is not None)

    # the exact trajectories (R04's layout). The momentum of 1 amu moving at 1 A per ps, in the file's units, is worked
    # out here from the energy of motion in SI units, not from the constant FS the script uses.
    AMU, EV = 1.66053906660e-27, 1.602176634e-19
    p_unit = np.sqrt(AMU * 100.0 ** 2 / EV)                                       # sqrt(amu eV) per amu, for 1 A per ps = 100 m/s
    t = 1.09 / np.sqrt(3)
    methane = np.array([[0, 0, 0], [t, t, t], [t, -t, -t], [-t, t, -t], [-t, -t, t]], float)
    m5 = np.array([MASS[6]] + [MASS[1]] * 4)
    nq = np.zeros((2, 7), int)
    nq[:, :5] = rows[0]
    tq, tp = np.full((4, 2, 7, 3), np.nan), np.full((4, 2, 7, 3), np.nan)
    tq[:, :, :5] = methane
    tq[2, 1, 1] = 1.6 * methane[1]                                                # start 1: one C-H bond at 1.6 times its length at the third time
    tp[:, :, :5] = 0.0
    tp[1:, 0, :5, 0] = m5 * 2.0 * p_unit                                          # start 0: the whole molecule moves at 2 A per ps from the second time on
    z4 = {"numbers": nq, "split": np.array(["train", "test"]), "molecule": np.array(["a", "b"]), "stride_fs": np.array(8.0), "truth_q": tq, "truth_p": tp}
    with np.errstate(invalid="ignore"):                                           # start 1 has no motion at all: its temperatures are 0 / 0
        tr = truth_part(z4)
    sp4 = tr["whole_molecule_speed_A_per_ps"]
    report(f"exact trajectories: a molecule moving at 2 A per ps is reported at 2 A per ps (got {sp4['largest']:.4f}); every time is looked at "
           "(at the start it is at rest); the median over the 8 values (three of them 2) is 0",
           abs(sp4["largest"] - 2.0) < 1e-4 and sp4["largest_at_the_start"] == 0.0 and sp4["median"] == 0.0)
    lb = tr["longest_bond_ratio_in_192_fs"]
    report("exact trajectories: the stretched bond is found (1.6 times, a C-H bond of start 1, at 16 fs) and the other start reads 1.0",
           abs(lb["largest"] - 1.6) < 1e-9 and len(lb["above_1.45"]) == 1 and lb["above_1.45"][0]["start"] == 1 and lb["above_1.45"][0]["at_fs"] == 16.0
           and lb["above_1.45"][0]["bond"] in ("C-H", "H-C") and lb["per_start"][0] == 1.0)
    # 30 molecules of methane ("train") and 30 of C2H6O ("test"), 3 starts each, at rest at 770 K, a fresh draw at each of 6 times
    Sm = 30
    nt = np.zeros((6 * Sm, 10), int)
    nt[:3 * Sm, :5] = rows[0]
    nt[3 * Sm:, :9] = rows[1]
    mt = masses_of(nt)
    pt = rng.normal(size=(6,) + nt.shape + (3,)) * np.sqrt(np.where(nt > 0, mt, 1.0) * KB * 770.0)[None, :, :, None]
    pt = np.where((nt > 0)[None, :, :, None], pt, 0.0)
    pt = pt - (mt / mt.sum(1, keepdims=True))[None, :, :, None] * pt.sum(2, keepdims=True)      # every molecule at rest
    pt[:, nt == 0] = np.nan
    qt = np.where((nt > 0)[None, :, :, None], 4.0 * np.arange(10)[None, None, :, None] * np.ones((6, 1, 1, 3)), np.nan)   # atoms 4 A apart: no bonds
    z4 = {"numbers": nt, "split": np.array(["train"] * (3 * Sm) + ["test"] * (3 * Sm)), "molecule": np.array([f"m{k // 3}" for k in range(6 * Sm)]),
          "stride_fs": np.array(8.0), "truth_q": qt, "truth_p": pt}
    tr = truth_part(z4)
    good = tr["whole_molecule_speed_A_per_ps"]["largest"] < 1e-9
    for g, r_ in (("train", rows[0]), ("test", rows[1])):
        zn = np.array(r_)
        mm = np.array([MASS[int(v)] for v in zn])
        want = 770.0 * ((1 - mm / mm.sum())[zn == 1].mean() - (1 - mm / mm.sum())[zn > 1].mean())
        G = tr["groups"][g]
        h = G["hydrogens_minus_heavier_K"]
        good &= G["starts"] == 3 * Sm and G["molecules"] == Sm and abs(h["expected"] - want) < 0.02 * want
        good &= abs(h["measured"][0] - want) < 4 * h["measured"][1] and abs(h["measured_minus_expected"][0]) < 4 * h["measured_minus_expected"][1]
        good &= abs(G["hydrogens_over_expected"][0] - 1) < 4 * G["hydrogens_over_expected"][1] and abs(G["heavier_over_expected"][0] - 1) < 4 * G["heavier_over_expected"][1]
    report("exact trajectories: molecules at rest at 770 K give the expected gap between hydrogens and heavier atoms (methane 528 K, C2H6O 207 K), "
           "30 molecules and 90 starts per group, and no bond gives no ratio", good and all(v is None or np.isnan(v) for v in tr["longest_bond_ratio_in_192_fs"]["per_start"]))

    # a made-up R09 file with known answers: 100 steps of 8 fs, saved states every 10 steps (11 of them).
    #   molecule a (methane, "train"): start 0 stays at 200 K; start 1 cools from 800 K to 400 K; start 2 is stopped at step 30 without heating
    #   molecule b (C2H6O, "test"):    starts 3, 4, 5 gain 700 K per atom by the end (runaways)
    #   molecule c (methane, "train"): start 6 gains 900 K by step 40 and is stopped there (a runaway that is stopped later);
    #                                  start 7 at 650 K, its whole molecule travelling faster and faster (5 A per ps at the end); start 8 at 700 K
    S, steps = 9, 100
    num = np.zeros((S, 10), int)
    num[:, :5] = rows[0]
    num[3:6, :9] = rows[1]
    N = (num > 0).sum(1)
    unit = 1.5 * KB * N
    k_ = np.arange(steps + 1, dtype=float)
    T0 = np.array([200.0, 800.0, 1400.0, 300.0, 900.0, 1300.0, 500.0, 650.0, 700.0])
    kin = np.tile(T0 * unit, (steps + 1, 1))
    kin[:, 1] *= 1 - 0.5 * k_ / steps
    kin[:, 6] *= 1 + 0.4 * k_ / steps                                             # start 6: its motion grows from 500 K to 580 K by step 40
    pot = np.zeros((steps + 1, S))
    pot[:, 3:6] = (k_ / steps)[:, None] * (700.0 * unit[3:6])[None]
    pot[:, 6] = k_ / 40.0 * 900.0 * unit[6]
    alive = np.ones((steps + 1, S), bool)
    broke = np.full(S, -1)
    for s_, at in ((2, 30), (6, 40)):                                             # as R09's program leaves them: followed at the step of the stop,
        broke[s_] = at                                                            # no energy and no saved state after it, no saved state at it
        alive[at + 1:, s_] = False
        kin[at + 1:, s_] = np.nan
        pot[at + 1:, s_] = np.nan
    speed = np.zeros((steps + 1, S))
    speed[:, 7] = 5.0 * k_ / steps
    speed[:, 0] = 1.0 * k_ / steps                                                # starts 0 and 8 travel too, more slowly (1 and 3 A per ps at the end)
    speed[:, 8] = 3.0 * k_ / steps
    snap_steps = np.arange(0, steps + 1, 10)
    mm9 = masses_of(num)
    uh = lambda temp: np.sqrt(3 * KB * temp / MASS[1])                             # noqa: E731  speed of a hydrogen whose m v^2 / (3 kB) is temp
    one = np.zeros((S, 10, 3))
    for s_ in range(S):
        if N[s_] == 5:                                                            # methane: hydrogens at 300 K, the carbon still
            one[s_, 1:5] = MASS[1] * uh(300.0) * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
        else:                                                                     # C2H6O: hydrogens at 600 K, the three heavier atoms at 900 K on average
            one[s_, 3:9] = MASS[1] * uh(600.0) * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
            w = np.sqrt(900.0 * 9 * KB / (2 * MASS[6]))
            one[s_, 0], one[s_, 1] = [MASS[6] * w, 0, 0], [-MASS[6] * w, 0, 0]
    # the same hand-made momenta as exact trajectories of two starts in one group: a methane (4 hydrogens at 300 K, the carbon still)
    # and a C2H6O (6 hydrogens at 600 K, 3 heavier atoms at 900 K). Pooled over atoms: (4 x 300 + 6 x 600) / 10 = 480 K and
    # (1 x 0 + 3 x 900) / 4 = 675 K; the means over the two starts would be 450 K and 450 K.
    q2 = np.full((2, 2, 10, 3), np.nan)
    q2[:, 0, :5] = methane
    q2[:, 1, :9] = 1.2 * np.arange(9)[:, None] * np.array([1.0, 0.0, 0.0])
    p2 = np.tile(one[[0, 3]], (2, 1, 1, 1))
    p2[:, num[[0, 3]] == 0] = np.nan
    tr2 = truth_part({"numbers": num[[0, 3]], "split": np.array(["train", "train"]), "molecule": np.array(["a", "b"]), "stride_fs": np.array(8.0),
                      "truth_q": q2, "truth_p": p2})["groups"]["train"]
    report("exact trajectories: the pooled temperatures weight each start by its atoms (480 K for hydrogens, 675 K for heavier atoms; the plain means are 450 K)",
           abs(tr2["pooled_K"]["hydrogens"] - 480.0) < 1e-6 and abs(tr2["pooled_K"]["heavier"] - 675.0) < 1e-6
           and abs(tr2["mean_over_starts_K"]["hydrogens"] - 450.0) < 1e-6 and abs(tr2["mean_over_starts_K"]["heavier"] - 450.0) < 1e-6)
    snap_p = np.tile(one, (len(snap_steps), 1, 1, 1))
    snap_p[-1, 4, 3, 0] *= 10.0                                                   # start 4, last saved state: one hydrogen ten times faster,
    snap_p[-1, 4, 2, 0] = -9.0 * MASS[1] * uh(600.0)                              # the oxygen takes the opposite momentum (the molecule stays at rest)
    snap_p[7, [0, 1, 7, 8]] *= 2.0                                                # the saved state at 560 fs: the four "neither" rollouts move twice as fast
    snap_p[:, num == 0] = np.nan
    snap_p[3:, 2] = np.nan
    snap_p[4:, 6] = np.nan
    mis = np.full((steps, S, 2), 0.5)
    mis[:, :, 0] = 0.01
    mis[:, [3, 4, 5, 6], 0] = 0.02
    z9 = {"steps_done": np.array(steps), "numbers": num, "split": np.array(["train"] * 3 + ["test"] * 3 + ["train"] * 3),
          "molecule": np.array(["a"] * 3 + ["b"] * 3 + ["c"] * 3), "stride_fs": np.array(8.0), "alive_at": alive, "state_kinetic_eV": kin,
          "state_potential_eV": pot, "state_speed_A_per_ps": speed, "broke_step": broke, "snap_steps": snap_steps, "snap_p": snap_p,
          "state_bond_ratio_longest": np.ones((steps + 1, S)), "mistake_position_A": mis}
    out = rollout_part(z9, None, rng)
    g = out["runaways"]["groups"]
    report("made-up rollouts: 4 run away (one of them stopped later: judged at its last followed step), 1 is stopped without running away, 4 neither",
           out["runaway"] == 4 and out["of_the_runaway_stopped_later"] == 1 and out["stopped_without_running_away"] == 1 and out["neither"] == 4
           and g["train"]["runaway"] == 1 and g["test"]["runaway"] == 3)
    report("runaways by molecule: all three starts of b, one start of c, none of a",
           g["test"]["molecules_by_number_of_runaway_starts"] == {"0": 0, "1": 0, "2": 0, "3": 1}
           and g["train"]["molecules_by_number_of_runaway_starts"] == {"0": 1, "1": 1, "2": 0, "3": 0}
           and [(q["molecule"], q["runaway_starts"]) for q in out["runaways"]["molecules"]] == [("b", 3), ("c", 1)])
    report("runaways: the first mistake is read for the hydrogens (0.02 A against 0.01 A), start temperatures 300 to 1,300 K, 100 K above the start first at 0.04 ps and for the middle one at 0.12 ps",
           out["runaways"]["first_mistake_hydrogens_median_A"] == {"runaway": 0.02, "not_runaway": 0.01}
           and g["train"]["first_mistake_hydrogens_median_A"] == {"runaway": 0.02, "not_runaway": 0.01}
           and np.allclose(out["runaways"]["start_temperature_range_K"], [300.0, 1300.0])
           and abs(g["test"]["start_temperature_median_K"]["runaway"] - 900.0) < 1e-6 and abs(g["train"]["start_temperature_median_K"]["not_runaway"] - 700.0) < 1e-6
           and abs(out["runaways"]["first_100_K_above_start_ps"]["earliest"] - 0.04) < 1e-9 and abs(out["runaways"]["first_100_K_above_start_ps"]["median"] - 0.12) < 1e-9)
    st = {v["start"]: v for v in out["stopped_rollouts"]}
    report("the stopped rollouts: start 2 at 240 fs with no energy change, start 6 at 320 fs after gaining 980 K (900 K given to it and 80 K of motion), "
           "each with its start temperature and its energy of motion at the start and at the last followed step",
           sorted(st) == [2, 6] and st[2]["stopped_at_fs"] == 240.0 and abs(st[2]["energy_change_at_last_followed_step_K"]) < 1e-6 and not st[2]["also_a_runaway"]
           and st[6]["stopped_at_fs"] == 320.0 and abs(st[6]["energy_change_at_last_followed_step_K"] - 980.0) < 1e-6 and st[6]["also_a_runaway"]
           and abs(st[2]["start_temperature_K"] - 1400.0) < 1e-6 and len(st[6]["longest_bond_ratio_last_5_followed_steps"]) == 5
           and abs(st[6]["motion_energy_start_eV"] - 500.0 * unit[6]) < 1e-12 and abs(st[6]["motion_energy_at_last_followed_step_eV"] - 580.0 * unit[6]) < 1e-12)
    hh = out["hydrogens_and_heavier"]
    # runaways while start 6 is followed (saved states at 0 to 240 fs): 3 x C2H6O (6 hydrogens at 600 K, 3 heavier at 900 K) and 1 methane
    # (4 hydrogens at 300 K, 1 carbon at 0 K): pooled over atoms (18 x 600 + 4 x 300) / 22 = 545.45 K and (9 x 900 + 0) / 10 = 810 K
    report("hydrogens and heavier atoms: one row per saved state; pooled over atoms, not over rollouts; a stopped rollout leaves the count from its stop on",
           len(hh) == 11 and [r_["runaway"]["rollouts"] for r_ in hh] == [4] * 4 + [3] * 7 and all(r_["neither"]["rollouts"] == 4 for r_ in hh)
           and abs(hh[3]["runaway"]["hydrogens_K"] - 12000.0 / 22) < 1e-6 and abs(hh[3]["runaway"]["heavier_K"] - 810.0) < 1e-6
           and abs(hh[4]["runaway"]["hydrogens_K"] - 600.0) < 1e-6 and abs(hh[4]["runaway"]["heavier_K"] - 900.0) < 1e-6
           and abs(hh[9]["neither"]["hydrogens_K"] - 300.0) < 1e-6 and abs(hh[9]["neither"]["heavier_K"]) < 1e-9
           and hh[9]["runaway"]["hydrogens_expected_K"] > hh[9]["runaway"]["heavier_expected_K"] and hh[10]["t_ps"] == 0.8)
    # methane with its hydrogens at 300 K and its carbon still: all atoms read 4 x 300 / 5 = 240 K, the motion that is left is at
    # 240 / (1 - 1/5) = 300 K, so the expected values are 300 K x (1 - m/M) for a hydrogen and for the carbon
    M5 = MASS[6] + 4 * MASS[1]
    report("each row is taken from its own saved state (at 560 fs the four move twice as fast: 1,200 K), and the expected values are "
           "300 K x (1 - m/M): 281 K for the hydrogens and 75 K for the carbon",
           abs(hh[7]["neither"]["hydrogens_K"] - 1200.0) < 1e-6 and abs(hh[6]["neither"]["hydrogens_K"] - 300.0) < 1e-6 and abs(hh[8]["neither"]["hydrogens_K"] - 300.0) < 1e-6
           and abs(hh[9]["neither"]["hydrogens_expected_K"] - 300.0 * (1 - MASS[1] / M5)) < 1e-6
           and abs(hh[9]["neither"]["heavier_expected_K"] - 300.0 * (1 - MASS[6] / M5)) < 1e-6
           and abs(hh[7]["neither"]["hydrogens_expected_K"] - 1200.0 * (1 - MASS[1] / M5)) < 1e-6)
    fw = out["fast_hydrogens"]["windows"]
    ref6 = out["fast_hydrogens"]["expected_in_100_by_number_of_hydrogens"]["6"]
    # 11 saved states: windows of 5 and 6 (the last saved state joins the last window). The one fast hydrogen sits in the last saved state.
    report(f"very fast hydrogens: two windows (0 to 0.32 ps, 0.4 to 0.8 ps); the fast hydrogen at the last saved state is counted (1 of 108 runaway speeds, "
           f"1 of 204 of all); none in the first window; a methane can have none, so the set of methanes expects 0 and the C2H6O set {ref6:.3f} in 100",
           len(fw) == 2 and (fw[0]["from_ps"], fw[0]["to_ps"], fw[0]["saved_states"]) == (0.0, 0.32, 5) and (fw[1]["from_ps"], fw[1]["to_ps"], fw[1]["saved_states"]) == (0.4, 0.8, 6)
           and fw[1]["runaway"]["speeds"] == 108 and abs(fw[1]["runaway"]["fast_in_100"] - 100.0 / 108) < 1e-9
           and fw[1]["all"]["speeds"] == 204 and abs(fw[1]["all"]["fast_in_100"] - 100.0 / 204) < 1e-9
           and fw[0]["runaway"]["fast_in_100"] == 0.0 and fw[0]["runaway"]["speeds"] == 5 * 18 + 4 * 4 and fw[0]["all"]["speeds"] == 5 * 18 + 3 * 4 + 4 * 5 * 4 + 4 * 4
           and fw[1]["neither"]["fast_in_100"] == 0.0 and fw[1]["neither"]["expected_in_100"] == 0.0 and fw[1]["neither"]["speeds"] == 6 * 16
           and abs(fw[1]["runaway"]["expected_in_100"] - ref6) < 1e-9 and 0.05 < ref6 < 0.09
           and abs(fw[0]["runaway"]["expected_in_100"] - ref6 * 90 / 106) < 1e-9 and abs(fw[1]["all"]["expected_in_100"] - ref6 * 108 / 204) < 1e-9)
    se = out["start_against_end_temperature"]
    wt = {b_["start_from_K"]: b_ for b_ in se["with_the_travel_of_the_molecule"]["bands"]}
    nt_ = {b_["start_from_K"]: b_ for b_ in se["travel_removed"]["bands"]}
    # The four "neither" rollouts are starts 0, 1, 7 and 8. With the travel in the temperature they read, averaged over the first 192 fs
    # (steps 0 to 24) and over the last 0.5 ps (steps 38 to 100):
    #   start 0: 200 K and 200 K;  start 1 (cools in a straight line from 800 K to 400 K): 800 x (1 - 0.5 x 12/100) = 752 K and
    #   800 x (1 - 0.5 x 69/100) = 524 K;  start 7: 650 K and 650 K;  start 8: 700 K and 700 K.
    # The travel of a methane at 5 A per ps x step/100 is worth 0.5 M v^2 / (1.5 kB N), worked out here in SI units; starts 0, 7 and 8
    # travel at 1, 5 and 3 A per ps at the end, so their travel is 1/25, 1 and 9/25 of that.
    travel_K = (0.5 * m5.sum() * AMU * (5.0 * k_ / steps * 100.0) ** 2 / EV / (1.5 * KB * 5))
    x0, x1 = travel_K[:25].mean(), travel_K[38:].mean()
    t0_w, te_w = np.array([200.0, 752.0, 650.0, 700.0]), np.array([200.0, 524.0, 650.0, 700.0])
    share = np.array([1 / 25, 0.0, 1.0, 9 / 25])
    t0_n, te_n = t0_w - share * x0, te_w - share * x1
    report(f"start against end temperature, 4 rollouts, with the travel: 200 K stays 200 K; the band from 600 to 900 K starts at 700 K (middle of 752, 650, 700), "
           f"ends at 650 K with quarter point 587 K, and its middle energy change is 0 (-400, 0, 0); slope of the line through the four points {np.polyfit(t0_w, te_w, 1)[0]:.3f}",
           se["rollouts"] == 4 and se["averaged_over_steps"] == {"start": [0, 24], "end": [38, 100]}
           and abs(wt[0]["end_median_K"] - 200.0) < 1e-6 and wt[0]["rollouts"] == 1 and wt[600]["rollouts"] == 3 and abs(wt[600]["start_median_K"] - 700.0) < 1e-6
           and abs(wt[600]["end_median_K"] - 650.0) < 1e-6 and abs(wt[600]["end_quarter_K"][0] - (524.0 + 650.0) / 2) < 1e-6
           and abs(wt[600]["energy_change_median_K"]) < 1e-6
           and abs(se["with_the_travel_of_the_molecule"]["line_slope"] - np.polyfit(t0_w, te_w, 1)[0]) < 1e-6
           and abs(se["with_the_travel_of_the_molecule"]["correlation"] - np.corrcoef(t0_w, te_w)[0, 1]) < 1e-6)
    report(f"the same with the travel removed: the band ends at 650 - {x1:.1f} K, the start at 200 K ends at 200 - {x1 / 25:.2f} K, "
           f"the middle travel at the end is {x1 / 5:.2f} K per atom (between {x1 / 25:.2f} and {9 * x1 / 25:.2f}), slope {np.polyfit(t0_n, te_n, 1)[0]:.3f}",
           abs(nt_[600]["end_median_K"] - (650.0 - x1)) < 1e-4 and abs(nt_[0]["end_median_K"] - (200.0 - x1 / 25)) < 1e-4
           and abs(nt_[600]["start_median_K"] - (700.0 - 9 * x0 / 25)) < 1e-4 and 10.0 < x1 < 20.0
           and abs(se["travel_at_the_end_as_K_per_atom_median"] - x1 / 5) < 1e-4
           and abs(se["travel_removed"]["line_slope"] - np.polyfit(t0_n, te_n, 1)[0]) < 1e-5)
    json.dumps(clean(out), allow_nan=False)

    # bonds in the chains of a file in R04's layout: methane twice (starts 0, 1; "train") and C-O-H twice ("test"), 3 times
    t = 1.09 / np.sqrt(3)
    methane = np.array([[0, 0, 0], [t, t, t], [t, -t, -t], [-t, t, -t], [-t, -t, t]], float)
    coh = np.array([[0, 0, 0], [1.43, 0, 0], [1.75, 0.9, 0]], float)
    nb = np.zeros((4, 5), int)
    nb[:2] = [6, 1, 1, 1, 1]
    nb[2:, :3] = [6, 8, 1]
    tq = np.full((3, 4, 5, 3), np.nan)
    tq[:, :2] = methane
    tq[:, 2:, :3] = coh
    dq = np.where((nb > 0)[None, :, :, None], 0.0, np.nan) * np.ones((3, 1, 1, 3))
    dq[2, 0, 1] = 1.2 * methane[1]                                                # start 0: one C-H bond at 2.2 times its length at the last time
    dq[1, 3, 0, 0] = -0.8                                                         # start 3: the C-O bond at (1.43 + 0.8) / 1.43 = 1.56 times at the middle time
    dq[2, 2] = np.nan                                                             # start 2: not a number at the last time
    zb = {"numbers": nb, "split": np.array(["train", "train", "test", "test"]), "truth_q": tq, "stride_fs": np.array(64.0), "published_dq": dq}
    bo = bonds_in_chains(zb, ["published"])
    pg, tg = bo["chains"]["published"]["groups"], bo["chains"]["truth"]["groups"]
    report("bonds in a chain: start 0 at 2.2 times, start 3 at 1.56 times, the start with a value that is not a number left out, the truth at 1.0",
           pg["train"]["starts_at_2_or_more"] == [0] and abs(pg["train"]["largest"] - 2.2) < 1e-9 and pg["test"]["starts_at_1.5_or_more"] == [3]
           and pg["test"]["starts_at_2_or_more"] == [] and abs(pg["test"]["largest"] - 2.23 / 1.43) < 1e-9 and pg["test"]["starts_with_a_ratio"] == 1
           and tg["train"]["largest"] == 1.0 and tg["test"]["starts_with_a_ratio"] == 2 and bo["times_looked_at_after_the_start"] == 2)
    json.dumps(clean(bo), allow_nan=False)
    # the same from a file in which the chain holds two copies per start; the second copy has a bond at 3 times its length
    with tempfile.TemporaryDirectory() as tmp:
        two = np.concatenate([dq, dq], axis=1)
        two[1, 4 + 1, 1] = 2.0 * methane[1]
        np.savez(os.path.join(tmp, "t.npz"), numbers=nb, split=zb["split"], truth_q=tq, stride_fs=np.array(64.0), published_dq=two.astype(np.float32))
        zf, found = read_bond_file(os.path.join(tmp, "t.npz"), ["published", "model"])
        bf = bonds_in_chains(zf, found)
    report("bonds from a file: only the chains the file holds, and of a chain with two copies per start the first copy",
           found == ["published"] and zf["published_dq"].shape[1] == 4 and abs(bf["chains"]["published"]["groups"]["train"]["largest"] - 2.2) < 1e-6
           and bf["chains"]["published"]["groups"]["train"]["starts_at_2_or_more"] == [0])
    # the command line, on temporary files: the made-up rollout file above and exact trajectories for the same 9 starts
    with tempfile.TemporaryDirectory() as tmp:
        f4, f9, fo, fb = (os.path.join(tmp, n) for n in ("r04.npz", "r09.npz", "out.json", "bonds.json"))
        q9 = np.full((3, S, 10, 3), np.nan)
        q9[:, :, :5] = methane
        q9[:, 3:6, :9] = 1.2 * np.arange(9)[:, None] * np.array([1.0, 0.0, 0.0])      # the C2H6O starts: a row of atoms 1.2 A apart
        p9 = np.where((num > 0)[:, :, None], rng.normal(size=(3, S, 10, 3)) * np.sqrt(np.where(num > 0, mm9, 1.0) * KB * 700.0)[None, :, :, None], 0.0)
        p9 = p9 - (mm9 / mm9.sum(1, keepdims=True))[None, :, :, None] * p9.sum(2, keepdims=True)
        p9[:, num == 0] = np.nan
        np.savez(f4, numbers=num, split=z9["split"], molecule=z9["molecule"], stride_fs=np.array(8.0), truth_q=q9, truth_p=p9,
                 model_dq=np.where((num > 0)[None, :, :, None], 0.0, np.nan) * np.ones((3, 1, 1, 3)))
        np.savez(f9, **z9)
        call = lambda *a: subprocess.run([sys.executable, os.path.abspath(__file__)] + list(a), capture_output=True, text=True)   # noqa: E731
        r1 = call("--r04", f4, "--r09", f9, "--out", fo)
        strict = lambda path: json.load(open(path), parse_constant=lambda c_: 1 / 0)                                           # noqa: E731  refuses NaN
        o1 = strict(fo) if r1.returncode == 0 else {}
        r2 = call("--r04", f4, "--r09", f9, "--out", fo)
        r3 = call("--bonds_of", f4, "--chains", "published,model", "--out", fb)
        b3 = strict(fb) if r3.returncode == 0 else {}
        r4 = call("--r04", f4, "--out", os.path.join(tmp, "x.json"))
        np.savez(os.path.join(tmp, "other.npz"), **{**dict(np.load(f4)), "molecule": np.array(["z"] * S)})
        r5 = call("--r04", os.path.join(tmp, "other.npz"), "--r09", f9, "--out", os.path.join(tmp, "y.json"))
        moving = p9.copy()
        moving[0, 0, :5, 0] += m5 * 0.5 * p_unit                                      # start 0 of the exact trajectories travels at 0.5 A per ps
        np.savez(os.path.join(tmp, "moving.npz"), **{**dict(np.load(f4)), "truth_p": moving})
        r6 = call("--r04", os.path.join(tmp, "moving.npz"), "--r09", f9, "--out", os.path.join(tmp, "w.json"))
        left = sorted(os.listdir(tmp))
    report("the command line: both files give strict JSON with the same counts as above; a second call refuses to replace the file; "
           "--bonds_of gives the chains the file holds",
           r1.returncode == 0 and o1.get("rollouts_5_ps", {}).get("runaway") == 4 and o1["rollouts_5_ps"]["neither"] == 4
           and o1["truth_192_fs"]["whole_molecule_speed_A_per_ps"]["largest"] < 1e-9
           and r2.returncode != 0 and "nothing is overwritten" in r2.stderr
           and r3.returncode == 0 and sorted(b3.get("chains", {})) == ["model", "truth"] and b3["chains"]["model"]["groups"]["train"]["largest"] == 1.0)
    report("the command line refuses: a missing --r09; two files that do not hold the same starts; exact trajectories with a start that is not at rest. "
           "Nothing is written in these cases and no temporary file is left",
           r4.returncode != 0 and r5.returncode != 0 and "do not hold the same starts" in r5.stderr and r6.returncode != 0 and "not at rest" in r6.stderr
           and left == ["bonds.json", "moving.npz", "other.npz", "out.json", "r04.npz", "r09.npz"])
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r04")
    ap.add_argument("--r09")
    ap.add_argument("--out")
    ap.add_argument("--bonds_of", help="a file in R04's layout: only the longest bonds of its chains are computed")
    ap.add_argument("--chains", default="published,model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.out or not (args.bonds_of or (args.r04 and args.r09)):
        ap.error("give --out and either --bonds_of, or both --r04 and --r09")
    if os.path.exists(args.out):
        sys.exit(f"{args.out} exists; nothing is overwritten")
    if args.bonds_of:
        zb, chains = read_bond_file(args.bonds_of, args.chains.split(","))
        out = bonds_in_chains(zb, chains)
        out["source"] = os.path.abspath(args.bonds_of)
        write_json(out, args.out)
        for c, v in out["chains"].items():
            for g, w in v["groups"].items():
                print(f"{c}, {g}: longest bond against its starting length, largest over {w['starts_with_a_ratio']} of {w['starts']} starts "
                      f"{w['largest']}, starts at 1.5 times or more {w['starts_at_1.5_or_more']}, at 2 times or more {w['starts_at_2_or_more']}")
        print("wrote", args.out)
        return
    rng = np.random.default_rng(args.seed)
    with np.load(args.r04, allow_pickle=False) as f:
        z4 = {k: f[k] for k in ("numbers", "split", "molecule", "stride_fs", "truth_q", "truth_p")}
    with np.load(args.r09, allow_pickle=False) as f:
        z9 = {k: f[k] for k in ("steps_done", "stride_fs", "numbers", "split", "molecule", "alive_at", "broke_step", "snap_steps", "snap_p",
                                "state_potential_eV", "state_kinetic_eV", "state_speed_A_per_ps", "state_bond_ratio_longest", "mistake_position_A")}
    assert np.array_equal(z4["numbers"], z9["numbers"]) and np.array_equal(z4["molecule"], z9["molecule"]), "the two files do not hold the same starts"
    truth = truth_part(z4)
    at_start = truth["whole_molecule_speed_A_per_ps"]["largest_at_the_start"]
    assert at_start < AT_REST, (f"a start of the exact trajectories is not at rest ({at_start:.2e} A per ps): the travel of section E, "
                                "which is the change of speed since the start, would not be the speed")
    out = {"truth_192_fs": truth, "rollouts_5_ps": rollout_part(z9, truth["longest_bond_ratio_in_192_fs"]["per_start"], rng),
           "sources": {"r04": os.path.abspath(args.r04), "r09": os.path.abspath(args.r09)}}
    write_json(out, args.out)
    sp_ = truth["whole_molecule_speed_A_per_ps"]
    print(f"truth: speed of the whole molecule, median {sp_['median']:.1e} A per ps, largest {sp_['largest']:.1e} A per ps")
    t = truth["groups"]
    for g in t:
        h = t[g]["hydrogens_minus_heavier_K"]
        print(f"truth, {g}: hydrogens minus heavier atoms {h['measured'][0]:.0f} +- {h['measured'][1]:.0f} K, expected for a molecule at rest "
              f"{h['expected']:.0f} K, difference {h['measured_minus_expected'][0]:.0f} +- {h['measured_minus_expected'][1]:.0f} K")
    r = out["rollouts_5_ps"]
    w = r["fast_hydrogens"]["windows"][-1]
    print(f"rollouts: {r['runaway']} run away ({r['of_the_runaway_stopped_later']} of them stopped later), {r['stopped_without_running_away']} stopped "
          f"without running away, {r['neither']} neither")
    for name in ("all", "neither", "runaway"):
        a, b = w[name]["fast_in_100"], w[name]["expected_in_100"]
        print(f"very fast hydrogens, {w['from_ps']} to {w['to_ps']} ps, {name}: " + ("no speeds" if a is None else f"{a:.2f} in 100, right spread {b:.2f}"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
