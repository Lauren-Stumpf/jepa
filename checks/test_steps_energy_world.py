"""
Second test of eval/steps_energy_organic.py (R16): a made-up world that looks like the REAL files where the world of
checks/test_steps_energy.py does not, and every number compared with plain loops written here from the card's words.

The first review of R16 (26 Dec 2026) found that the first test's world (four atoms per molecule, no empty places,
the heavy atom at rest, only C-H and N-H bonds) lets 18 planted faults through, and built a world of this kind to
show it. This file makes that part of the tests:
  - molecules of 3 to 8 atoms, stored with empty places (atom number 0, positions and momenta not numbers);
  - heavy atoms that move; O-H, N-H and C-H bonds and bonds between heavier atoms; three starts per molecule that
    share one box, as in the real file;
  - true paths from velocity Verlet (0.05 fs) under a potential written here (a spring between every pair of atoms),
    masses from ase.data and not from the code's own table;
  - all eleven models of the set (1, 4, 8, 9, 11, 12, 15, 16, 32, 64 fs and the 1 fs model that predicts the change of
    momentum) as the true path with known changes, stored as eval/steps_run_organic.py stores a run (differences
    in single precision), with rollouts that stop being numbers, come apart, have one bad step, or fly off.
Then: the energy analysis and the bonds analysis against plain loops, and the program itself (--what energy) from
start to end with the real worker processes in their made-up-potential mode on a world whose true path obeys that
potential, so that the check on the true path passes and every line is printed.

  python checks/test_steps_energy_world.py          (about two minutes on one processor)
"""

import json
import os
import subprocess
import sys
import tempfile
import time

import ase
import ase.data
import ase.io
import ase.units
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
from eval import steps_analyse_organic as sa  # noqa: E402
from eval import steps_energy_organic as se  # noqa: E402
from eval import steps_run_organic as sr  # noqa: E402
import petmad_worker as pw  # noqa: E402

FS, KB = ase.units.fs, ase.units.kB
AMU = ase.data.atomic_masses
SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O"}
TIMES = np.arange(-60.0, 331.0, 1.0)
I0 = 60
START_TIMES = (0.0, 3.0, 6.0, 9.0)
ONE_TIMES = np.arange(0.0, 41.0, 5.0)
ALL, UNSEEN = "all molecules", "molecules never seen in training"
INTACT, EVERY = "rollouts intact at that step", "all rollouts that are numbers"
KINDS = ("C-H", "N-H", "O-H", "bond between heavier atoms")
EDGES = (-0.08, -0.05, -0.03, -0.015, -0.005, 0.005, 0.015, 0.03, 0.05, 0.08)       # the card's bins of the stretch (A)
quiet = lambda *a, **k: None      # noqa: E731

H3 = [(-0.363, -1.028, 0.0), (-0.363, 0.514, 0.890), (-0.363, 0.514, -0.890)]
MOLS = {    # name: (atom numbers, positions at rest (A), bonds)
    "methanol": ([6, 8, 1, 1, 1, 1], [(0, 0, 0), (1.43, 0, 0), H3[0], H3[1], H3[2], (1.735, 0.910, 0)], [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)]),
    "methylamine": ([1, 1, 7, 6, 1, 1, 1], [(1.803, 0.555, 0.778), (1.803, 0.555, -0.778), (1.47, 0, 0), (0, 0, 0), H3[0], H3[1], H3[2]], [(0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (3, 6)]),
    "formaldehyde": ([8, 6, 1, 1], [(1.21, 0, 0), (0, 0, 0), (-0.55, 0.94, 0), (-0.55, -0.94, 0)], [(0, 1), (1, 2), (1, 3)]),
    "ethane": ([6, 6, 1, 1, 1, 1, 1, 1], [(0, 0, 0), (1.53, 0, 0), (-0.363, 1.028, 0), (-0.363, -0.514, 0.890), (-0.363, -0.514, -0.890), (1.893, -1.028, 0), (1.893, 0.514, 0.890), (1.893, 0.514, -0.890)],
               [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)]),
    "water": ([1, 8, 1], [(0.96, 0, 0), (0, 0, 0), (-0.24, 0.93, 0)], [(0, 1), (1, 2)]),
    "ethene": ([6, 1, 1, 6, 1, 1], [(0, 0, 0), (-0.55, 0.94, 0), (-0.55, -0.94, 0), (1.33, 0, 0), (1.88, 0.94, 0), (1.88, -0.94, 0)], [(0, 1), (0, 2), (0, 3), (3, 4), (3, 5)]),
    "formamide": ([6, 8, 7, 1, 1, 1], [(0, 0, 0), (-0.6, 1.05, 0), (1.36, 0, 0), (-0.55, -0.94, 0), (1.86, 0.87, 0), (1.86, -0.87, 0)], [(0, 1), (0, 2), (0, 3), (2, 4), (2, 5)]),
    "methanimine": ([7, 6, 1, 1, 1], [(1.27, 0, 0), (0, 0, 0), (-0.55, 0.94, 0), (-0.55, -0.94, 0), (1.80, 0.86, 0)], [(0, 1), (1, 2), (1, 3), (0, 4)]),
}
NAMES = list(MOLS)
NMAX = max(len(v[0]) for v in MOLS.values())
STEPS = (1, 4, 8, 9, 11, 12, 15, 16, 32, 64)
N_DRAWS = 200
failed = []


def check(text, cond):
    print(("PASS  " if cond else "FAIL  ") + text, flush=True)
    if not cond:
        failed.append(text)
    return bool(cond)


def close(a, b, tol=1e-6):
    """Two numbers or lists agree (relative to 1 + size), with 'no number' (None or NaN) in the same places."""
    a = np.array([np.nan if v is None else v for v in np.ravel(a)], float); b = np.array([np.nan if v is None else v for v in np.ravel(b)], float)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol * (1 + np.abs(b)))))


# ------------------------------------------------------------------ the world
def spec(name):
    num, pos, bonds = MOLS[name]
    num, pos = np.array(num), np.array(pos, float)
    bonded = {tuple(sorted(b)) for b in bonds}
    pairs, k, r0 = [], [], []
    for i in range(len(num)):
        for j in range(i + 1, len(num)):
            pairs.append((i, j)); r0.append(float(np.linalg.norm(pos[i] - pos[j])))
            k.append((30.0 if 1 in (num[i], num[j]) else 45.0) if (i, j) in bonded else 3.0)
    return {"numbers": num, "rest": pos, "bonds": sorted(bonded), "pairs": pairs, "k": np.array(k), "r0": np.array(r0), "mass": AMU[num],
            "I": np.array([p[0] for p in pairs]), "J": np.array([p[1] for p in pairs])}


SPEC = {name: spec(name) for name in NAMES}


def V(name, q):
    """Potential energy of one state, pair by pair (eV)."""
    sp, total = SPEC[name], 0.0
    for (i, j), k, r0 in zip(sp["pairs"], sp["k"], sp["r0"]):
        total += 0.5 * k * (float(np.sqrt(((q[i] - q[j]) ** 2).sum())) - r0) ** 2
    return total


def KE(name, p):
    """Energy of motion, atom by atom (eV): momenta in ASE units, masses in amu from ase.data."""
    sp = SPEC[name]
    return float(sum((p[i] ** 2).sum() / (2.0 * sp["mass"][i]) for i in range(len(sp["numbers"]))))


def force(sp, q):
    d = q[sp["I"]] - q[sp["J"]]
    r = np.sqrt((d ** 2).sum(-1))
    g = (-sp["k"] * (r - sp["r0"]) / r)[:, None] * d
    f = np.zeros_like(q)
    np.add.at(f, sp["I"], g); np.add.at(f, sp["J"], -g)
    return f


def bond_type(name, i, j):
    """The card's name of a type of bond: the two elements, each with its number of bonded neighbours; the heavier element first, then the one with more neighbours."""
    sp = SPEC[name]
    deg = {a: sum(1 for b in sp["bonds"] if a in b) for a in range(len(sp["numbers"]))}
    a, b = sorted((i, j), key=lambda t: (-int(sp["numbers"][t]), -deg[t]))
    return f"{SYMBOL[int(sp['numbers'][a])]}{deg[a]}-{SYMBOL[int(sp['numbers'][b])]}{deg[b]}"


def bond_kind(name, i, j):
    zi, zj = sorted((int(SPEC[name]["numbers"][i]), int(SPEC[name]["numbers"][j])))
    return f"{SYMBOL[zj]}-H" if zi == 1 else "bond between heavier atoms"


def make_world(seed=11, temperature=700.0, dt_fs=0.05):
    rng = np.random.default_rng(seed)
    S, Tn = 3 * len(NAMES), len(TIMES)
    q = np.full((Tn, S, NMAX, 3), np.nan); p = np.full((Tn, S, NMAX, 3), np.nan)
    numbers = np.zeros((S, NMAX), int); cells = np.zeros((S, 3, 3)); molecule, split, names = [], [], []
    per, dt = int(round(1.0 / dt_fs)), dt_fs * FS
    for m, name in enumerate(NAMES):
        sp = SPEC[name]; n = len(sp["numbers"]); mass = sp["mass"][:, None]
        for state in range(3):
            s = 3 * m + state
            numbers[s, :n] = sp["numbers"]; cells[s] = np.eye(3) * (20.0 + m)             # the three starts of a molecule share their box
            molecule.append(f"{m:02d}_{name}"); split.append("test" if m % 2 else "train"); names.append(name)
            x = sp["rest"] + rng.normal(size=(n, 3)) * 0.03
            v = rng.normal(size=(n, 3)) * np.sqrt(mass * KB * temperature)
            f = force(sp, x)
            for t in range(Tn):
                q[t, s, :n], p[t, s, :n] = x, v
                if t == Tn - 1:
                    break
                for _ in range(per):
                    v = v + 0.5 * dt * f
                    x = x + dt * v / mass
                    f = force(sp, x)
                    v = v + 0.5 * dt * f
    return {"times_fs": TIMES.copy(), "q": q, "p": p, "numbers": numbers, "cells": cells, "molecule": np.array(molecule), "split": np.array(split)}, names


def make_run(z, names, step, rng, change=False, pos_noise=0.01, p_h=0.95, p_heavy=0.9, p_noise=0.02, nan_from=(), broken_from=(), blip=(), far_from=(), wild=(), rollout_fs=300.0):
    """A made-up model: the true path with known changes, stored as eval/steps_run_organic.py stores a run.
    nan_from [(a, s, k)]: not a number from step k on; broken_from [(a, s, k, bond, by A)]: a bond off from step k on;
    blip [(a, s, k, bond, by A)]: a bond off at step k only; far_from [(a, s, k, atom, shift (3,))]: an atom moved from step k on;
    wild [(a, s, k, factor)]: momenta x factor at step k only (the bonds stay sound)."""
    S = z["numbers"].shape[0]
    per, K, A = int(step), int(rollout_fs // step), len(START_TIMES)
    RQ = np.full((A, K + 1, S, NMAX, 3), np.nan); RP = np.full((A, K + 1, S, NMAX, 3), np.nan)
    for a, ts in enumerate(START_TIMES):
        for s in range(S):
            sp = SPEC[names[s]]; n = len(sp["numbers"])
            for k in range(K + 1):
                t = I0 + int(ts) + k * per
                x, v = z["q"][t, s, :n].copy(), z["p"][t, s, :n].copy()
                if k > 0:
                    x += rng.normal(size=(n, 3)) * pos_noise
                    v *= np.where(sp["numbers"] == 1, p_h, p_heavy)[:, None]
                    v += rng.normal(size=(n, 3)) * p_noise * np.sqrt(sp["mass"])[:, None]
                RQ[a, k, s, :n], RP[a, k, s, :n] = x, v

    def stretch(a, s, k, b, by):
        sp = SPEC[names[s]]; i, j = sp["bonds"][b]
        mover, other = (j, i) if sp["numbers"][j] == 1 else (i, j)
        d = RQ[a, k, s, mover] - RQ[a, k, s, other]
        RQ[a, k, s, mover] += by * d / np.linalg.norm(d)
    for a, s, k0, b, by in broken_from:
        for k in range(k0, K + 1):
            stretch(a, s, k, b, by)
    for a, s, k, b, by in blip:
        stretch(a, s, k, b, by)
    for a, s, k0, atom, shift in far_from:
        RQ[a, k0:, s, atom] += np.asarray(shift, float)
    for a, s, k, factor in wild:
        RP[a, k, s] *= factor
    for a, s, k0 in nan_from:
        RQ[a, k0:, s] = np.nan; RP[a, k0:, s] = np.nan
    one_q = np.full((len(ONE_TIMES), S, NMAX, 3), np.nan); one_p = np.full_like(one_q, np.nan)
    for i, t in enumerate(ONE_TIMES):
        for s in range(S):
            n = len(SPEC[names[s]]["numbers"])
            one_q[i, s, :n] = z["q"][I0 + int(t) + per, s, :n] + rng.normal(size=(n, 3)) * pos_noise
            one_p[i, s, :n] = z["p"][I0 + int(t) + per, s, :n]
    q0 = RQ[:, 0].copy()
    return {"step_fs": float(step), "starts": S, "one_times_fs": ONE_TIMES.copy(), "one_q": one_q, "one_p": one_p, "start_times_fs": np.array(START_TIMES), "roll_steps": K,
            "roll_dq": (RQ - q0[:, None]).astype(np.float32), "roll_p": RP.astype(np.float32), "roll_q0": q0,
            "checks": {"passed": True}, "model": {"predicts_the_change_of_momentum": change}, "path": f"made-up {step} fs{' change' if change else ''}"}


def label_of(run):
    return f"{run['step_fs']:g} fs" + (", predicts the change of momentum" if run["model"]["predicts_the_change_of_momentum"] else "")


class HandPotential:
    """In place of the pool of workers: a state names its molecule by its box, and its energy is V above."""

    def __init__(self):
        self.states, self.seen, self.last_energies = 0, [], None

    def __call__(self, states, n_raw):
        assert n_raw == 0
        out = []
        for st, q, p in states:
            m = int(round(st["cell"][0, 0] - 20.0)); name = NAMES[m]
            assert list(st["numbers"]) == list(SPEC[name]["numbers"]) and q.shape == (len(SPEC[name]["numbers"]), 3) and np.isfinite(q).all(), "a wrong state was sent"
            assert np.sqrt((q ** 2).sum(-1)).max() < 80.0, "a state that has flown apart was sent"
            assert np.allclose(st["masses"], SPEC[name]["mass"], rtol=1e-3), "the masses sent are not the atoms' masses"
            out.append(V(name, q)); self.seen.append((m, q.tobytes()))
        self.states += len(states); self.last_energies = out
        return [q for _, q, _ in states], [p for _, _, p in states]


# ------------------------------------------------------------------ plain loops: energy
def positions(run):
    return run["roll_q0"][:, None] + run["roll_dq"].astype(np.float64), run["roll_p"].astype(np.float64)


def hand_records(run, z, names):
    """Every state of a model that the card says is read, (start time, time read, start) -> what plain loops give."""
    S, step = z["numbers"].shape[0], int(run["step_fs"])
    RQ, RP = positions(run)
    A, K1 = RQ.shape[:2]
    ks = list(range(0, K1, 4 if step < 4 else 1))                 # the card: every step; for the two 1 fs models every 4th step
    rec = {}
    for a, ts in enumerate(START_TIMES):
        for s in range(S):
            name = names[s]; sp = SPEC[name]; n = len(sp["numbers"])
            intact, intact_k = True, []
            for k in range(K1):                                   # intact: every bond within 0.5 A of its true length at this step and at every step before
                qm, t = RQ[a, k, s, :n], I0 + int(ts) + k * step
                if not np.isfinite(qm).all():
                    intact = False
                else:
                    for i, j in sp["bonds"]:
                        if abs(np.linalg.norm(qm[i] - qm[j]) - np.linalg.norm(z["q"][t, s, i] - z["q"][t, s, j])) > 0.5:
                            intact = False
                intact_k.append(intact)
            q_start = z["q"][I0 + int(ts), s, :n]
            for j, k in enumerate(ks):
                t = I0 + int(ts) + k * step
                qm, pm = RQ[a, k, s, :n], RP[a, k, s, :n]
                number = bool(np.isfinite(qm).all() and np.isfinite(pm).all())
                far = bool(number and np.sqrt(((qm - q_start) ** 2).sum(-1)).max() > 50.0)        # an atom further than 50 A from where it started
                r = {"n": n, "kt": KE(name, z["p"][t, s, :n]), "vt": V(name, z["q"][t, s, :n]), "number": number, "far": far, "intact": intact_k[k], "time": float(k * step)}
                if number and not far:
                    r["km"], r["vm"] = KE(name, pm), V(name, qm)
                rec[(a, j, s)] = r
    return rec, len(ks), A


def part_of(r, part):
    return {"total": r["km"] + r["vm"] - r["kt"] - r["vt"], "kinetic": r["km"] - r["kt"], "potential": r["vm"] - r["vt"]}[part]


def per_molecule(rec, A, S, M, mask, part, j, start_ok):
    """Per molecule at one time read: the sum of (model - truth) over the rollouts used, and of 1.5 kB x their atoms."""
    num, den = np.zeros(M), np.zeros(M)
    for a in range(A):
        for s in range(S):
            r = rec[(a, j, s)]
            if start_ok[s] and "km" in r and (mask == EVERY or r["intact"]):
                num[s // 3] += part_of(r, part); den[s // 3] += 1.5 * KB * r["n"]
    return num, den


def rollout_values(rec, A, S, mask, j, mols, start_ok):
    """Each used rollout's own total minus truth in K per atom at one time read, with its molecule."""
    return [(part_of(r, "total") / (1.5 * KB * r["n"]), s // 3) for (a, jj, s), r in rec.items()
            if jj == j and start_ok[s] and "km" in r and s // 3 in mols and (mask == EVERY or r["intact"])]


def value_at(rec, J, A, S, M, part, t, idx, start_ok):
    """A model's pooled value at time t for the molecules idx: at its state at t if it has one, else on the straight line between its two states on either side."""
    times = [rec[(0, j, 0)]["time"] for j in range(J)]
    pooled = lambda j: (lambda nd: nd[0][idx].sum() / nd[1][idx].sum())(per_molecule(rec, A, S, M, INTACT, part, j, start_ok))    # noqa: E731
    if t in times:
        return pooled(times.index(t))
    j1 = min(j for j in range(J) if times[j] > t); j0 = j1 - 1
    w = (t - times[j0]) / (times[j1] - times[j0])
    return (1 - w) * pooled(j0) + w * pooled(j1)


# ------------------------------------------------------------------ plain loops: bonds
def length(q, i, j):
    return float(np.sqrt(((q[i] - q[j]) ** 2).sum()))


def hand_bonds(run, z, names):
    """Per bond of every start: stretch and error after one step, after 10 steps and at about 180 fs; and the rollouts that came apart."""
    S, step = z["numbers"].shape[0], int(run["step_fs"])
    RQ, _ = positions(run)
    A, K1 = RQ.shape[:2]
    Tn = z["q"].shape[0]
    rows, events = [], []
    late = min(range(1, K1), key=lambda k: (abs(k * step - 180.0), k))                    # the whole number of steps closest to 180 fs (the earlier one if two are as close)
    for s in range(S):
        name = names[s]; sp = SPEC[name]; n = len(sp["numbers"])
        true_len = {b: np.array([length(z["q"][t, s], *b) for t in range(Tn)]) for b in sp["bonds"]}
        usual = {b: true_len[b].mean() for b in sp["bonds"]}                              # the bond's usual length: its mean over the whole true path
        intact = np.ones((A, K1), bool)
        for a, ts in enumerate(START_TIMES):
            good = True
            for k in range(K1):
                qm, t = RQ[a, k, s, :n], I0 + int(ts) + k * step
                if not np.isfinite(qm).all() or any(abs(length(qm, *b) - true_len[b][t]) > 0.5 for b in sp["bonds"]):
                    good = False
                intact[a, k] = good
            if not intact[a, -1]:
                k = int(np.flatnonzero(~intact[a])[0]); qm, t = RQ[a, k, s, :n], I0 + int(ts) + k * step
                ev = {"start": s, "start_time_fs": float(ts), "step": k}
                if not np.isfinite(qm).all():
                    ev["nan"] = True
                else:
                    errs = {b: length(qm, *b) - true_len[b][t] for b in sp["bonds"]}
                    b = max(errs, key=lambda bb: abs(errs[bb]))
                    ev.update({"bond_type": bond_type(name, *b), "kind": bond_kind(name, *b), "error_A": errs[b], "beyond": sum(1 for v in errs.values() if abs(v) > 0.5)})
                events.append(ev)
        for b in sp["bonds"]:
            r = {"s": s, "mol": s // 3, "kind": bond_kind(name, *b), "type": bond_type(name, *b), "one": [], "k10": [], "late": [], "late_fs": float(late * step)}
            for i, t1 in enumerate(ONE_TIMES):
                t = I0 + int(t1) + step                                                   # where the single step lands
                r["one"].append((true_len[b][t] - usual[b], length(run["one_q"][i, s], *b) - true_len[b][t], bool(true_len[b][t + 1] > true_len[b][t - 1])))
            for a, ts in enumerate(START_TIMES):
                if K1 > 10 and intact[a, 10]:
                    t = I0 + int(ts) + 10 * step
                    r["k10"].append((true_len[b][t] - usual[b], length(RQ[a, 10, s], *b) - true_len[b][t], bool(true_len[b][t + 1] > true_len[b][t - 1])))
                if intact[a, late]:
                    r["late"].append(length(RQ[a, late, s], *b) - true_len[b][I0 + int(ts) + late * step])
            rows.append(r)
    return rows, events


def three(x, e):
    """Slope of error against stretch, the swing of the model over the true swing, and how far the two are in step."""
    x, e = np.asarray(x, float), np.asarray(e, float)
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    return np.polyfit(x, e, 1)[0], np.std(x + e) / np.std(x), np.corrcoef(x + e, x)[0, 1]


def rms(v):
    v = np.asarray(v, float)
    return float(np.sqrt((v ** 2).mean())) if len(v) else np.nan


# ------------------------------------------------------------------ the tests
def test_energy(z, names, runs):
    S, M = z["numbers"].shape[0], len(NAMES)
    unseen = [m for m in range(M) if m % 2 == 1]
    pot = HandPotential()
    t0 = time.time()
    out = se.energy_analysis(z, runs, pot, workers=1, n_draws=N_DRAWS, seed=0, log=quiet)
    json.dumps(out, allow_nan=False)
    print(f"      energy analysis of {len(runs)} models: {pot.states} states sent, {time.time() - t0:.0f} s", flush=True)
    check("no state was sent to the potential twice", len(set(pot.seen)) == len(pot.seen))
    g = np.random.default_rng(0)                                   # the drawings, as R15 makes them
    draws = {ALL: np.arange(M)[g.integers(0, M, size=(N_DRAWS, M))]}
    draws[UNSEEN] = np.array(unseen)[g.integers(0, len(unseen), size=(N_DRAWS, len(unseen)))]
    sets = {ALL: np.arange(M), UNSEEN: np.array(unseen)}
    start_ok = np.ones(S, bool)

    # ---- the check on the true path: every time at which any model is read
    offs = sorted({k * int(r["step_fs"]) for r in runs for k in range(0, r["roll_dq"].shape[1], 4 if r["step_fs"] < 4 else 1)})
    largest = np.zeros(S); pooled_num = np.zeros(len(offs)); pooled_den = 0.0
    for s in range(S):
        name = names[s]; n = len(SPEC[name]["numbers"])
        for ts in START_TIMES:
            e0 = KE(name, z["p"][I0 + int(ts), s, :n]) + V(name, z["q"][I0 + int(ts), s, :n])
            for jj, off in enumerate(offs):
                t = I0 + int(ts) + off
                de = KE(name, z["p"][t, s, :n]) + V(name, z["q"][t, s, :n]) - e0
                largest[s] = max(largest[s], abs(de) / (1.5 * KB * n)); pooled_num[jj] += de
            pooled_den += 1.5 * KB * n
    c = out["checks"]
    check(f"check on the true path: {c['true_states_read']} true states at {len(offs)} times per start time (by hand {4 * len(offs) * S}); a start changes by at most {c['truth_largest_change_of_a_start_K']:.5f} K "
          f"(by hand {largest.max():.5f}), typical start {c['truth_typical_largest_change_of_a_start_K']:.5f} ({np.median(largest):.5f}), pooled at most {c['truth_pooled_largest_change_K']:.6f} ({np.abs(pooled_num / pooled_den).max():.6f}); passes",
          c["true_states_read"] == 4 * len(offs) * S and close(c["truth_largest_change_of_a_start_K"], largest.max()) and close(c["truth_typical_largest_change_of_a_start_K"], np.median(largest))
          and close(c["truth_pooled_change_K"]["value"], pooled_num / pooled_den, 1e-7) and c["truth_pooled_change_K"]["time_fs"] == [float(o) for o in offs]
          and c["starts_left_out_because_their_true_path_changes_its_energy"] == [] and c["truth_keeps_its_total_energy"] is True and largest.max() < 0.5
          and c["starts_changing_by_half_a_kelvin_or_more"] == 0)

    recs = {}
    for r in runs:
        label = label_of(r)
        rec, J, A = hand_records(r, z, names)
        recs[label] = (rec, J, A)
        m = out["models"][label]
        ok_all = m["time_fs"] == [rec[(0, j, 0)]["time"] for j in range(J)]
        worst = 0.0
        for name in (ALL, UNSEEN):
            for mask in (INTACT, EVERY):
                blk = m["by_molecules"][name][mask]
                for part in ("total", "kinetic", "potential"):
                    hv, hc = [], []
                    for j in range(J):
                        num, den = per_molecule(rec, A, S, M, mask, part, j, start_ok)
                        hv.append(num[sets[name]].sum() / den[sets[name]].sum() if den[sets[name]].sum() > 0 else np.nan)
                        hc.append(sum(1 for a in range(A) for s in range(S) if s // 3 in sets[name] and "km" in rec[(a, j, s)] and (mask == EVERY or rec[(a, j, s)]["intact"])))
                    got = blk[f"{part}_minus_truth_K"]["value"]
                    same = close(got, hv)
                    ok_all &= same and blk["rollouts"] == hc
                    if same:
                        worst = max(worst, float(np.nanmax(np.abs(np.array([np.nan if v is None else v for v in got], float) - np.array(hv)))))
                    else:
                        print(f"      differs: {label} | {name} | {mask} | {part}")
        check(f"{label}: total, kinetic and potential minus truth for both sets of molecules and both sets of rollouts at all {J} times, and the numbers of rollouts, against plain loops (largest difference {worst:.1e} K)", ok_all)
        ok_u = True
        for j in sorted({1, J // 2, J - 1}):
            for name in (ALL, UNSEEN):
                for mask in (INTACT, EVERY):
                    blk = m["by_molecules"][name][mask]
                    num, den = per_molecule(rec, A, S, M, mask, "total", j, start_ok)
                    hu = np.std([num[d].sum() / den[d].sum() for d in draws[name] if den[d].sum() > 0], ddof=1)
                    vals = rollout_values(rec, A, S, mask, j, set(sets[name].tolist()), start_ok)
                    v = np.array([x for x, _ in vals]); vm = np.array([mm for _, mm in vals])
                    med_d = [np.median(np.concatenate([v[vm == mm] for mm in d])) for d in draws[name] if sum((vm == mm).sum() for mm in d) > 0]
                    for part in ("kinetic", "potential"):
                        pn, pd_ = per_molecule(rec, A, S, M, mask, part, j, start_ok)
                        if not close(blk[f"{part}_minus_truth_K"]["uncertainty"][j], np.std([pn[d].sum() / pd_[d].sum() for d in draws[name] if pd_[d].sum() > 0], ddof=1)):
                            ok_u = False; print(f"      the uncertainty of the {part} part differs at time index {j}: {label} | {name} | {mask}")
                    ok_j = (close(blk["total_minus_truth_K"]["uncertainty"][j], hu) and close(blk["size_of_a_rollouts_total_minus_truth_K"]["value"][j], rms(v))
                            and close(blk["median_over_rollouts_total_minus_truth_K"]["value"][j], np.median(v) if len(v) else np.nan)
                            and close(blk["median_over_rollouts_total_minus_truth_K"]["uncertainty"][j], np.std(med_d, ddof=1) if len(med_d) > 10 else np.nan)
                            and close(blk["largest_single_rollout_K"][j], np.abs(v).max() if len(v) else np.nan))
                    if not ok_j:
                        print(f"      differs at time index {j}: {label} | {name} | {mask}")
                    ok_u &= ok_j
        check(f"{label}: at three times, the uncertainties of the total, the kinetic and the potential part (the same drawings by plain loops), the size of a rollout's total minus truth, the median over the rollouts "
              "(numpy's median of the rollouts written out, and of every drawing's rollouts written out) and the largest single rollout", ok_u)
        temp = sum(rec[(a, 0, s)]["kt"] for a in range(A) for s in range(S)) / sum(1.5 * KB * rec[(a, 0, s)]["n"] for a in range(A) for s in range(S))
        sw = m["states_without_an_energy"]
        n_nan, n_far = sum(1 for r_ in rec.values() if not r_["number"]), sum(1 for r_ in rec.values() if r_["far"])
        tt, _, _ = None, None, None
        truth_line = [sum(rec[(a, j, s)]["kt"] + rec[(a, j, s)]["vt"] - rec[(a, 0, s)]["kt"] - rec[(a, 0, s)]["vt"] for a in range(A) for s in range(S))
                      / sum(1.5 * KB * rec[(a, j, s)]["n"] for a in range(A) for s in range(S)) for j in range(J)]
        check(f"{label}: true temperature at the start {m['true_temperature_at_the_start_K']:.3f} K (by hand {temp:.3f}); states without an energy: not a number {sw['not a number']} ({n_nan}), "
              f"flown apart {sw['an atom further than 50 A from where it started']} ({n_far}); the pooled true total minus its start at the model's own times",
              close(m["true_temperature_at_the_start_K"], temp) and sw["not a number"] == n_nan and sw["an atom further than 50 A from where it started"] == n_far and sw["the potential gave no number"] == 0
              and close(m["by_molecules"][ALL]["truth_total_minus_its_start_K"]["value"], truth_line, 1e-7) and tt is None)

    # ---- the models side by side at 180 fs; differences; trend; the step in line
    cmp_ = out["compared_at_one_time"]

    def hand_at(label, part, name):
        """The model's pooled value at 180 fs for a set of molecules and then for each of its drawings: at the model's state at
        180 fs if it has one, otherwise on the straight line between its two states on either side."""
        rec, J, A = recs[label]
        times = [rec[(0, j, 0)]["time"] for j in range(J)]
        js = [times.index(180.0)] if 180.0 in times else [max(j for j in range(J) if times[j] < 180.0), min(j for j in range(J) if times[j] > 180.0)]
        nd = [per_molecule(rec, A, S, M, INTACT, part, j, start_ok) for j in js]
        vals = []
        for d in [sets[name]] + list(draws[name]):
            r = [num[d].sum() / den[d].sum() for num, den in nd]
            vals.append(r[0] if len(r) == 1 else r[0] + (180.0 - times[js[0]]) / (times[js[1]] - times[js[0]]) * (r[1] - r[0]))
        return np.array(vals), [times[j] for j in js]
    hand = {(lb, part, name): hand_at(lb, part, name)[0] for lb in recs for part in ("total", "kinetic", "potential") for name in (ALL, UNSEEN)}
    ok_c, shown, shares = True, [], {}
    for label, (rec, J, A) in recs.items():
        blk = cmp_["models"][label]
        used = hand_at(label, "total", ALL)[1]
        times = [rec[(0, j, 0)]["time"] for j in range(J)]
        per_state = [sum(1 for a in range(A) for s in range(S) if "km" in rec[(a, times.index(u), s)] and rec[(a, times.index(u), s)]["intact"]) for u in used]
        shares[label] = per_state
        ok_c &= blk["from_states_at_fs"] == used and close(blk["share_of_rollouts_intact"], min(per_state) / (A * S))
        for name in (ALL, UNSEEN):
            for part in ("total", "kinetic", "potential"):
                got, h = blk["by_molecules"][name][f"{part}_minus_truth_K"], hand[(label, part, name)]
                ok_c &= close(got["value"], h[0]) and close(got["uncertainty"], np.std(h[1:], ddof=1))
        shown.append(f"{label} from {used}")
    two_states_differ = [lb for lb, v in shares.items() if len(v) == 2 and v[0] != v[1]]
    check("the models side by side at 180 fs: total, kinetic and potential minus truth and their uncertainties for both sets of molecules (plain loops over all drawings), taken at the model's state at 180 fs or on the "
          f"straight line between its two states on either side ({'; '.join(shown)}); the share of rollouts intact is that of the state with fewer (the two states differ for {two_states_differ})",
          ok_c and len(two_states_differ) >= 3)
    ok_d = True
    for row in cmp_["differences"]:
        for name in (ALL, UNSEEN):
            hv = hand[(row["first"], "total", name)] - hand[(row["second"], "total", name)]
            got = row["by_molecules"][name]
            ok_d &= close(got["value_K"], hv[0]) and close(got["uncertainty_K"], np.std(hv[1:], ddof=1))
    check(f"the differences between models at 180 fs ({', '.join(r['first'] + ' minus ' + r['second'] for r in cmp_['differences'])}) and their uncertainties with the molecules drawn together, for both sets of molecules, "
          f"by plain loops over all {N_DRAWS} drawings",
          ok_d and len(cmp_["differences"]) == 4 and [(r["first"], r["second"]) for r in cmp_["differences"]] == [("32 fs", "8 fs"), ("64 fs", "8 fs"), ("1 fs", "8 fs"), ("1 fs, predicts the change of momentum", "1 fs")]
          and not close(cmp_["differences"][0]["by_molecules"][ALL]["value_K"], cmp_["differences"][0]["by_molecules"][UNSEEN]["value_K"], 1e-3))
    tr = cmp_["trend_with_the_step"]
    in_trend = ["4 fs", "8 fs", "9 fs", "11 fs", "12 fs", "15 fs", "16 fs"]
    xs = np.array([4.0, 8, 9, 11, 12, 15, 16])
    ok_t, said = tr["models"] == in_trend, []
    for name in (ALL, UNSEEN):
        slopes = np.array([np.polyfit(xs, [hand[(lb, "total", name)][i] for lb in in_trend], 1)[0] for i in range(N_DRAWS + 1)])
        means = np.array([np.mean([hand[(lb, "total", name)][i] for lb in in_trend]) for i in range(N_DRAWS + 1)])
        tb = tr["by_molecules"][name]
        ok_t &= (close(tb["slope_K_per_fs"], slopes[0]) and close(tb["slope_uncertainty"], np.std(slopes[1:], ddof=1)) and close(tb["change_over_the_range_K"], 12 * slopes[0])
                 and close(tb["change_over_the_range_uncertainty_K"], 12 * np.std(slopes[1:], ddof=1)) and close(tb["mean_of_the_models_K"], means[0]) and close(tb["mean_uncertainty_K"], np.std(means[1:], ddof=1))
                 and close(tb["largest_loss_K"], min(hand[(lb, "total", name)][0] for lb in in_trend)) and close(tb["smallest_loss_K"], max(hand[(lb, "total", name)][0] for lb in in_trend)))
        said.append(f"{name}: slope {tb['slope_K_per_fs']:+.4f} +- {tb['slope_uncertainty']:.4f} K per fs (numpy's straight-line fit through the by-hand values {slopes[0]:+.4f} +- {np.std(slopes[1:], ddof=1):.4f})")
    check("the trend with the step over the seven models from 4 to 16 fs (the 1 fs models, 32 fs and 64 fs are not in it), for both sets of molecules: " + "; ".join(said)
          + "; the change from 4 to 16 fs is the slope x 12; the mean of the models; the largest and the smallest loss",
          ok_t and not close(tr["by_molecules"][ALL]["slope_K_per_fs"], tr["by_molecules"][UNSEEN]["slope_K_per_fs"], 1e-3))
    ok_l = True
    for name in (ALL, UNSEEN):
        il = out["step_in_line_against_its_neighbours"]["by_molecules"][name]
        hl = hand[("12 fs", "total", name)] - 0.5 * (hand[("9 fs", "total", name)] + hand[("15 fs", "total", name)])
        ok_l &= close(il["value_K"], hl[0]) and close(il["uncertainty_K"], np.std(hl[1:], ddof=1))
    il = out["step_in_line_against_its_neighbours"]["by_molecules"][ALL]
    check(f"the 12 fs model against the mean of the 9 and 15 fs models at 180 fs, for both sets of molecules, by plain loops (all molecules: {il['value_K']:+.4f} +- {il['uncertainty_K']:.4f} K)", ok_l)
    pm = out["per_molecule_sums"]
    ok_p = pm["molecules"] == [f"{m:02d}_{n}" for m, n in enumerate(NAMES)] and pm["never_seen_in_training"] == [m % 2 == 1 for m in range(M)]
    for label in ("1 fs", "12 fs", "64 fs"):
        rec, J, A = recs[label]
        for part in ("total", "kinetic", "potential"):
            for j in (1, J - 1):
                num, den = per_molecule(rec, A, S, M, INTACT, part, j, start_ok)
                ok_p &= close(pm["models"][label][part][j], num, 1e-7) and close(pm["models"][label]["den"][j], den, 1e-7)       # 1.5 kB x atoms: the code's Boltzmann constant and ase's differ in the seventh digit
    check("the per-molecule sums written into the result are the by-hand sums (three models, three parts, two times), with the molecules' names and which were never seen", ok_p)
    lines = se.summary_energy(out)
    ok_pr = True
    for label in recs:                                             # every printed number of the lines at 180 fs is the result's own number in its place
        a_ = cmp_["models"][label]["by_molecules"][ALL]
        want = f"{label}: " + " | ".join(f"{a_[k + '_minus_truth_K']['value']:+.2f} +- {a_[k + '_minus_truth_K']['uncertainty']:.2f}" for k in ("total", "kinetic", "potential")) + f" | {cmp_['models'][label]['share_of_rollouts_intact']:.3f} | "
        ok_pr &= sum(1 for ln in lines if ln.startswith(want)) == 1
    for row in cmp_["differences"]:
        want = f"{row['first']} minus {row['second']}: " + "; ".join(f"{name} {b_['value_K']:+.2f} +- {b_['uncertainty_K']:.2f} K" for name, b_ in row["by_molecules"].items())
        ok_pr &= want in lines
    for name in (ALL, UNSEEN):
        b_ = cmp_["trend_with_the_step"]["by_molecules"][name]
        want = (f"{name}: slope {b_['slope_K_per_fs']:+.3f} +- {b_['slope_uncertainty']:.3f} K per fs of step; from the shortest to the longest step {b_['change_over_the_range_K']:+.2f} +- "
                f"{b_['change_over_the_range_uncertainty_K']:.2f} K; mean of the models {b_['mean_of_the_models_K']:+.2f} +- {b_['mean_uncertainty_K']:.2f} K (from {b_['largest_loss_K']:+.2f} to {b_['smallest_loss_K']:+.2f})")
        ok_pr &= want in lines
        b_ = out["step_in_line_against_its_neighbours"]["by_molecules"][name]
        ok_pr &= any(ln.startswith(f"{name}: {b_['value_K']:+.2f} +- {b_['uncertainty_K']:.2f} K (totals: 12 fs {b_['totals_K']['12 fs']:+.2f}, 9 fs {b_['totals_K']['9 fs']:+.2f}, 15 fs {b_['totals_K']['15 fs']:+.2f})") for ln in lines)
    a12 = cmp_["models"]["12 fs"]["by_molecules"][ALL]
    check("what is printed: a line per model at 180 fs with total, kinetic and potential in that order, the four differences with their uncertainties for both sets of molecules, the trend (the largest loss before the "
          "smallest) and the step in line, each number the result's own number in its place",
          ok_pr and abs(a12["kinetic_minus_truth_K"]["value"] - a12["potential_minus_truth_K"]["value"]) > 0.01
          and abs(cmp_["trend_with_the_step"]["by_molecules"][ALL]["largest_loss_K"] - cmp_["trend_with_the_step"]["by_molecules"][ALL]["smallest_loss_K"]) > 0.01)
    return out


def test_bonds(z, names, runs):
    S, M = z["numbers"].shape[0], len(NAMES)
    unseen = [m for m in range(M) if m % 2 == 1]
    with tempfile.TemporaryDirectory() as tmp:
        xyz = os.path.join(tmp, "train.xyz")                       # made-up training frames: the true states at three times of every second start
        frames = [ase.Atoms(numbers=SPEC[names[s]]["numbers"], positions=z["q"][t, s, :len(SPEC[names[s]]["numbers"])], cell=z["cells"][s], pbc=True) for s in range(0, S, 2) for t in (0, 100, 200)]
        ase.io.write(xyz, frames, format="extxyz")
        t0 = time.time()
        out = se.bonds_analysis(z, runs, workers=1, n_draws=N_DRAWS, seed=0, log=quiet, train_xyz=xyz)
    json.dumps(out, allow_nan=False)
    print(f"      bonds analysis of {len(runs)} models: {time.time() - t0:.0f} s", flush=True)
    T = sa.prepare_truth(z, [1.0, 11.0, 12.0], START_TIMES, 1, quiet)
    check(f"the bonds the code finds are the bonds the molecules were built with, and their types are the card's names written by hand ({sorted(set(T['name'].tolist()))})",
          all(sorted(map(tuple, T["bonds"][s].tolist())) == SPEC[names[s]]["bonds"] for s in range(S))
          and all(list(T["name"][T["rows"][s]]) == [bond_type(names[s], *b) for b in sorted(map(tuple, T["bonds"][s].tolist()))] for s in range(S)))
    hand_train = {}
    for s in range(0, S, 2):
        for b in SPEC[names[s]]["bonds"]:
            hand_train[bond_type(names[s], *b)] = hand_train.get(bond_type(names[s], *b), 0) + 3
    tr = out["bond_types_in_the_training_frames"]
    check(f"bond types of the made-up training frames (36 frames, pairs at the distance of their nearest copy): {tr['bonds']} bonds, by hand from the molecules' own bonds {sum(hand_train.values())}; no atom without a bond",
          tr["count"] == dict(sorted(hand_train.items(), key=lambda kv: -kv[1])) and tr["frames"] == 36 and tr["atoms_without_a_bond"] == 0
          and all(close(tr["of_1000_bonds"][k], 1000.0 * v / sum(hand_train.values())) for k, v in hand_train.items()))
    g = np.random.default_rng(0)
    draws = {ALL: np.arange(M)[g.integers(0, M, size=(N_DRAWS, M))]}
    draws[UNSEEN] = np.array(unseen)[g.integers(0, len(unseen), size=(N_DRAWS, len(unseen)))]
    sets = {ALL: list(range(M)), UNSEEN: unseen}
    total = {"n": 0, "nan": 0, "kind": {}, "type": {}, "rollouts": 0}
    fewer_with_values = False
    for r in runs:
        label = label_of(r)
        rows, events = hand_bonds(r, z, names)
        m = out["models"][label]
        # ---- error against stretch
        ok_s, n_checked = True, 0
        for set_name, key in (("one step from a true state", "one"), ("after 10 steps of a rollout", "k10")):
            if key == "k10" and r["roll_dq"].shape[1] <= 10:
                ok_s &= set_name not in m["error_against_stretch"][ALL]
                continue
            for name in (ALL, UNSEEN):
                for kind in KINDS:
                    for which, keep in (("all moments", lambda up: True), ("the true bond is getting longer", lambda up: up), ("the true bond is getting shorter", lambda up: not up)):
                        vals = [(x, e, row["mol"]) for row in rows if row["kind"] == kind and row["mol"] in sets[name] for x, e, up in row[key] if keep(up)]
                        got = m["error_against_stretch"][name][set_name][kind][which]
                        x, e = np.array([v[0] for v in vals]), np.array([v[1] for v in vals])
                        hs, hw, hi = three(x, e)
                        ok_here = got["values"] == len(vals) and close(got["slope_A_per_A"], hs) and close(got["swing_of_model_over_true"], hw) and close(got["in_step"], hi) and close(got["error_size_A"], rms(e))
                        edges = (-np.inf,) + EDGES + (np.inf,)
                        for b, row in enumerate(got["bins"]):
                            inb = (x >= edges[b]) & (x < edges[b + 1]) if len(x) else np.zeros(0, bool)
                            ok_here &= row["values"] == int(inb.sum()) and close(row["error_mean_A"], e[inb].mean() if inb.any() else np.nan) and close(row["error_size_A"], rms(e[inb]))
                            ok_here &= row["molecules"] == len({v[2] for v, i_ in zip(vals, inb) if i_})
                        if which == "all moments" and name == ALL and len(vals) > 2:                 # the three uncertainties over the same drawings, a molecule drawn twice counting twice
                            mol = np.array([v[2] for v in vals])
                            hd = np.array([three(np.concatenate([x[mol == mm] for mm in d]), np.concatenate([e[mol == mm] for mm in d])) for d in draws[name] if sum((mol == mm).sum() for mm in d) > 2])
                            ok_here &= close(got["slope_uncertainty"], np.std(hd[:, 0][np.isfinite(hd[:, 0])], ddof=1)) and close(got["swing_uncertainty"], np.std(hd[:, 1][np.isfinite(hd[:, 1])], ddof=1))
                            ok_here &= close(got["in_step_uncertainty"], np.std(hd[:, 2][np.isfinite(hd[:, 2])], ddof=1))
                        if not ok_here:
                            print(f"      differs: {label} | {set_name} | {name} | {kind} | {which}")
                        ok_s &= ok_here; n_checked += 1
        check(f"{label}: error against stretch, {n_checked} tables (two sets of moments, two sets of molecules, four kinds of bond, all moments / getting longer / getting shorter): every bin's count, mean error, "
              "size and molecules, the slope (numpy's straight-line fit), the swing (spread of true stretch + error over spread of true stretch), in step (their correlation) and their uncertainties, by plain loops", ok_s)
        # ---- by type of bond
        ty = m["error_by_type_of_bond"]
        ok_t = close(ty["read_at_fs"], rows[0]["late_fs"])
        for name in (ALL, UNSEEN):
            types = sorted({row["type"] for row in rows if row["mol"] in sets[name]})
            ok_t &= sorted(ty["by_molecules"][name]) == types
            for typ in types:
                mine = [row for row in rows if row["type"] == typ and row["mol"] in sets[name]]
                got = ty["by_molecules"][name][typ]
                ok_t &= got["bonds"] == len(mine) and got["molecules"] == len({row["mol"] for row in mine}) and got["kind"] == mine[0]["kind"]
                for key, pick in (("one_step", lambda row: [v[1] for v in row["one"]]), ("after_10_steps", lambda row: [v[1] for v in row["k10"]]), ("at_about_180_fs", lambda row: row["late"])):
                    if key == "after_10_steps" and r["roll_dq"].shape[1] <= 10:
                        ok_t &= got[key] is None
                        continue
                    v = [x for row in mine for x in pick(row)]
                    with_values = {row["mol"] for row in mine if len(pick(row))}
                    ok_t &= got[key]["values"] == len(v) and close(got[key]["error_A"], rms(v)) and got[key]["molecules"] == len(with_values)
                    fewer_with_values |= len(with_values) < len({row["mol"] for row in mine})
                    ss, cnt = np.zeros(M), np.zeros(M)             # per molecule: the sum of the squared errors and their number, for the drawings
                    for row in mine:
                        ss[row["mol"]] += sum(x * x for x in pick(row)); cnt[row["mol"]] += len(pick(row))
                    hd = [np.sqrt(ss[d].sum() / cnt[d].sum()) for d in draws[name] if cnt[d].sum() > 0]
                    ok_t &= close(got[key]["uncertainty_A"], np.std(hd, ddof=1) if len(hd) > 10 else np.nan)
            dd = ty["difference_of_two_types"]["by_molecules"][name]
            for key, pick in (("one_step", lambda row: [v[1] for v in row["one"]]), ("after_10_steps", lambda row: [v[1] for v in row["k10"]]), ("at_about_180_fs", lambda row: row["late"])):
                if key == "after_10_steps" and r["roll_dq"].shape[1] <= 10:
                    ok_t &= dd[key] is None
                    continue
                def typical(typ, mols):
                    return rms([x for row in rows if row["type"] == typ for _ in range(list(mols).count(row["mol"])) for x in pick(row)])
                hv = typical("C3-H1", sets[name]) - typical("C4-H1", sets[name])
                hu = np.std([v for v in (typical("C3-H1", d) - typical("C4-H1", d) for d in draws[name]) if np.isfinite(v)], ddof=1)
                ok_t &= close(dd[key]["difference_A"], hv) and close(dd[key]["uncertainty_A"], hu)
        check(f"{label}: error by type of bond (after one step, after 10 steps, at {rows[0]['late_fs']:g} fs; bonds, molecules that hold the type, molecules with values, values, uncertainty), and the error of C3-H1 minus that of "
              "C4-H1 at the three moments with the molecules drawn together, by plain loops", ok_t)
        # ---- the first bond to break
        fb = m["first_bond_to_break"]
        got_ev = {(e["start"], e["start_time_fs"]): e for e in fb["events"]}
        ok_f = fb["rollouts"] == 4 * S and fb["rollouts_not_intact_at_the_end"] == len(events) and len(got_ev) == len(events) and fb["of_which_the_state_stopped_being_a_number"] == sum(1 for e in events if e.get("nan"))
        by_kind, by_type = {}, {}
        for e in events:
            ge = got_ev.get((e["start"], e["start_time_fs"]), {})
            ok_f &= ge.get("step") == e["step"] and ge.get("molecule") == f"{e['start'] // 3:02d}_{names[e['start']]}" and close(ge.get("time_fs"), e["step"] * r["step_fs"])
            if e.get("nan"):
                ok_f &= "bond_type" not in ge
            else:
                ok_f &= ge.get("bond_type") == e["bond_type"] and ge.get("kind") == e["kind"] and close(ge.get("error_A"), e["error_A"]) and ge.get("bonds_beyond_the_limit") == e["beyond"]
                by_kind[e["kind"]] = by_kind.get(e["kind"], 0) + 1; by_type[e["bond_type"]] = by_type.get(e["bond_type"], 0) + 1
                total["kind"][e["kind"]] = total["kind"].get(e["kind"], 0) + 1; total["type"][e["bond_type"]] = total["type"].get(e["bond_type"], 0) + 1
        total["n"] += len(events); total["nan"] += sum(1 for e in events if e.get("nan")); total["rollouts"] += 4 * S
        check(f"{label}: the first bond to break in each of its {len(events)} rollouts that are not intact at the end (step, time, molecule, type and kind of the bond furthest off, its error, how many bonds are beyond the limit; "
              f"{sum(1 for e in events if e.get('nan'))} stopped being numbers), by plain loops", ok_f and fb["first_bond_by_kind"] == by_kind and fb["first_bond_by_type"] == by_type)
    check("in at least one model a type of bond has values from fewer molecules than hold it (all rollouts of one molecule came apart before step 10), so the two numbers of molecules are told apart", fewer_with_values)
    fa = out["first_bond_to_break_all_models"]
    all_bonds = [bond_kind(names[s], *b) for s in range(S) for b in SPEC[names[s]]["bonds"]]
    check(f"the first bonds to break added over the models: {fa['rollouts_not_intact_at_the_end']} of {fa['rollouts']} rollouts (by hand {total['n']} of {total['rollouts']}), by kind {fa['first_bond_by_kind']}; "
          f"the share of each kind among all bonds: {dict((k, round(v, 4)) for k, v in fa['share_of_all_bonds_by_kind'].items())} (by hand over every bond of every start)",
          fa["rollouts_not_intact_at_the_end"] == total["n"] and fa["rollouts"] == total["rollouts"] and fa["of_which_the_state_stopped_being_a_number"] == total["nan"] and fa["first_bond_by_kind"] == total["kind"]
          and fa["first_bond_by_type"] == total["type"] and all(close(fa["share_of_all_bonds_by_kind"][k], all_bonds.count(k) / len(all_bonds)) for k in KINDS) and total["n"] >= 8 and len(total["kind"]) >= 2)
    # ---- rare types against hard types, 12 fs model, by hand with ranks written out
    rows12, _ = hand_bonds([r for r in runs if label_of(r) == "12 fs"][0], z, names)
    least = 2                                                      # this world has 8 molecules; the limit itself (8 on the card) is tested in checks/test_steps_energy.py
    rare = se.rare_against_hard({"12 fs": out["models"]["12 fs"]}, tr["of_1000_bonds"], least)["12 fs"]["one_step"]
    pairs = []
    for typ in sorted({row["type"] for row in rows12}):
        mine = [row for row in rows12 if row["type"] == typ]
        if len({row["mol"] for row in mine}) >= least:
            pairs.append((1000.0 * hand_train.get(typ, 0) / sum(hand_train.values()), rms([v[1] for row in mine for v in row["one"]])))
    rank = lambda v: np.array([sorted(v).index(x) + (v.count(x) - 1) / 2.0 for x in v])      # noqa: E731
    hr = np.corrcoef(rank([p[0] for p in pairs]), rank([p[1] for p in pairs]))[0, 1] if len(pairs) >= 4 else None
    check(f"rare types against hard types (12 fs model, one step, types with values from at least {least} molecules; a type absent from the training frames counts as 0): {rare['types']} types, "
          f"rank correlation {se.num(rare['rank_correlation'], '+.4f')} (by hand with the ranks written out {se.num(hr, '+.4f')})", rare["types"] == len(pairs) and close(rare["rank_correlation"], hr) and len(pairs) >= 4)
    lines = se.summary_bonds(out)
    d12 = out["models"]["12 fs"]["error_by_type_of_bond"]["difference_of_two_types"]["by_molecules"]
    want = "12 fs: " + " | ".join(f"{d12[ALL][key]['difference_A']:+.4f} +- {d12[ALL][key]['uncertainty_A']:.4f}" for key in ("one_step", "after_10_steps", "at_about_180_fs"))
    s12 = out["models"]["12 fs"]["error_against_stretch"][ALL]["one step from a true state"]["O-H"]["all moments"]
    want_s = f"O-H {s12['slope_A_per_A']:+.3f} +- {s12['slope_uncertainty']:.3f} | {s12['swing_of_model_over_true']:.3f} +- {s12['swing_uncertainty']:.3f} | {s12['in_step']:.3f} +- {s12['in_step_uncertainty']:.3f} ({s12['values']} values, {s12['molecules']} molecules)"
    check("what is printed for the bonds: the difference of the two C-H types is that of all molecules (not of the never seen), and a slope line gives slope, swing and in step of the result in that order",
          want in lines and abs(d12[ALL]["one_step"]["difference_A"] - d12[UNSEEN]["one_step"]["difference_A"]) > 1e-5 and sum(1 for ln in lines if ln.startswith("12 fs: ") and want_s in ln) >= 1)
    check("what is printed holds the slope lines, the difference of the two C-H types, the rank correlation and the first bonds to break of all models together",
          any(ln.startswith("12 fs: C-H ") and " | " in ln for ln in lines) and any("error of C3-H1 minus error of C4-H1" in ln for ln in lines)
          and any(ln.startswith("--- rank correlation between") for ln in lines) and any(ln.startswith("all models together: ") for ln in lines))
    return out


def test_program():
    """The program from start to end with the real worker processes in their made-up-potential mode (--stub), on a world whose
    true path obeys that potential (springs of 1.5 A between all pairs of atoms): the check on the true path passes."""
    rng = np.random.default_rng(21)
    kinds = {"C3": [6, 6, 6], "C2O": [6, 6, 8], "C4": [6, 6, 6, 6], "C2N": [6, 7, 6]}
    rest = {3: np.array([(0, 0, 0), (1.5, 0, 0), (0.75, 1.299, 0)], float), 4: 1.5 / np.sqrt(8.0) * np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], float)}
    times = np.arange(-60.0, 211.0, 1.0)
    S, nmax = 3 * len(kinds), 4
    q = np.full((len(times), S, nmax, 3), np.nan); p = np.full_like(q, np.nan)
    numbers = np.zeros((S, nmax), int); cells = np.zeros((S, 3, 3)); molecule, split = [], []
    for m, (name, num) in enumerate(kinds.items()):
        n = len(num); mass = AMU[np.array(num)]
        for state in range(3):
            s = 3 * m + state
            numbers[s, :n] = num; cells[s] = np.eye(3) * (25.0 + m); molecule.append(name); split.append("test" if m % 2 else "train")
            x = rest[n] + rng.normal(size=(n, 3)) * 0.05
            v = rng.normal(size=(n, 3)) * np.sqrt(mass[:, None] * KB * 400.0)
            for t in range(len(times)):
                q[t, s, :n], p[t, s, :n] = x, v
                x, v = pw.verlet(pw.stub_forces, x, v, mass, 20, 0.05 * FS)
    z = {"times_fs": times, "q": q, "p": p, "numbers": numbers, "cells": cells, "molecule": np.array(molecule), "split": np.array(split)}
    i0 = 60

    def run_of(step, change=False):
        per, K = int(step), int(192 // step)
        RQ = np.full((4, K + 1, S, nmax, 3), np.nan); RP = np.full_like(RQ, np.nan)
        for a, ts in enumerate(START_TIMES):
            for k in range(K + 1):
                RQ[a, k], RP[a, k] = q[i0 + int(ts) + k * per], p[i0 + int(ts) + k * per]
                if k > 0:
                    RQ[a, k] = RQ[a, k] + rng.normal(size=RQ[a, k].shape) * 0.01
                    RP[a, k] = RP[a, k] * (0.97 if not change else 0.99)
        q0 = RQ[:, 0].copy()
        one_q = np.stack([q[i0 + int(t) + per] for t in ONE_TIMES]); one_p = np.stack([p[i0 + int(t) + per] for t in ONE_TIMES])
        return {"step_fs": float(step), "starts": S, "one_times_fs": ONE_TIMES.copy(), "one_q": one_q, "one_p": one_p, "start_times_fs": np.array(START_TIMES), "roll_steps": K,
                "roll_dq": (RQ - q0[:, None]).astype(np.float32), "roll_p": RP.astype(np.float32), "roll_q0": q0}, {"predicts_the_change_of_momentum": change}
    with tempfile.TemporaryDirectory() as tmp:
        truth = os.path.join(tmp, "truth.npz")
        np.savez_compressed(truth, checks=json.dumps({"agrees_with_r04": True}), **z)
        paths, kept = [], {}
        for step, change in ((1, False), (4, False), (8, False), (9, False), (12, False), (15, False), (16, False), (1, True)):
            r, model = run_of(step, change)
            path = os.path.join(tmp, f"steps_{step}fs{'_change' if change else ''}.npz")
            sr.save(path, r, {"passed": True}, model)
            paths.append(path); kept[(step, change)] = r
        prog = os.path.join(ROOT, "eval", "steps_energy_organic.py")
        out_path = os.path.join(tmp, "out", "energy.json")
        t0 = time.time()
        e = subprocess.run([sys.executable, prog, "--what", "energy", "--truth", truth, "--runs"] + paths + ["--out", out_path, "--n_draws", "60", "--stub", "--worker_python", sys.executable, "--workers_per_gpu", "2"],
                           capture_output=True, text=True)
        print(f"      the program with the real workers: {time.time() - t0:.0f} s", flush=True)
        if e.returncode != 0:
            print(e.stdout[-3000:]); print(e.stderr[-3000:])
        j = json.load(open(out_path)) if os.path.exists(out_path) else {}
        c = j.get("checks", {})
        check(f"the program, --what energy, real worker processes with their made-up potential, a true path that obeys it: exit code {e.returncode}; the check on the true path passes "
              f"(a start changes by at most {c.get('truth_largest_change_of_a_start_K', float('nan')):.4f} K); the models {list(j.get('models', {}))}",
              e.returncode == 0 and c.get("truth_keeps_its_total_energy") is True and c.get("truth_largest_change_of_a_start_K", 1.0) < 0.05
              and list(j.get("models", {})) == ["1 fs", "4 fs", "8 fs", "9 fs", "12 fs", "15 fs", "16 fs", "1 fs, predicts the change of momentum"] and "stopped" not in j)
        if e.returncode == 0:
            r = kept[(12, False)]
            RQ, RP = r["roll_q0"][:, None] + r["roll_dq"].astype(np.float64), r["roll_p"].astype(np.float64)
            num = den = 0.0
            for a, ts in enumerate(START_TIMES):
                for s in range(S):
                    n = int((numbers[s] > 0).sum()); mass = AMU[numbers[s, :n]]; t = i0 + int(ts) + 5 * 12
                    num += (RP[a, 5, s, :n] ** 2 / (2 * mass[:, None])).sum() + pw.stub_energy(RQ[a, 5, s, :n]) - (p[t, s, :n] ** 2 / (2 * mass[:, None])).sum() - pw.stub_energy(q[t, s, :n])
                    den += 1.5 * KB * n
            got = j["models"]["12 fs"]["by_molecules"][ALL][EVERY]["total_minus_truth_K"]["value"][5]
            cmp_ = j["compared_at_one_time"]
            check(f"a number of it by hand with the workers' own formula: the 12 fs model's total minus truth after 5 steps over all rollouts {got:+.4f} K per atom (by hand {num / den:+.4f}); "
                  "every model has a value at 180 fs; the differences with 32 and 64 fs say 'no reading', the other two have values; the trend runs over six models; the step in line has a value; every line is printed",
                  close(got, num / den, 1e-5) and all("by_molecules" in b for b in cmp_["models"].values()) and [("reading" in r_) for r_ in cmp_["differences"]] == [True, True, False, False]
                  and cmp_["trend_with_the_step"]["models"] == ["4 fs", "8 fs", "9 fs", "12 fs", "15 fs", "16 fs"] and "by_molecules" in cmp_["trend_with_the_step"]
                  and "by_molecules" in j["step_in_line_against_its_neighbours"] and "32 fs minus 8 fs: no reading" in e.stdout and "all molecules: slope " in e.stdout and "PASS" in e.stdout
                  and "could not be printed" not in e.stdout and sorted(j["per_molecule_sums"]["molecules"]) == sorted(kinds))
        # ---- a fault in the printing does not lose the result
        out_b = os.path.join(tmp, "out", "bonds.json")
        old_argv, old_summary = sys.argv, se.summary_bonds
        sys.argv = [prog, "--what", "bonds", "--truth", truth, "--runs"] + paths[:2] + ["--out", out_b, "--n_draws", "30"]

        def broken_summary(out):
            raise KeyError("a made-up fault in the printing")
        se.summary_bonds = broken_summary
        try:
            import contextlib
            import io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = se.main()
        finally:
            sys.argv, se.summary_bonds = old_argv, old_summary
        check("a fault in the printing does not lose the result: the file is written first, the fault is reported, and the exit code is that of the analysis",
              rc == 0 and os.path.exists(out_b) and "could not be printed" in buf.getvalue() and list(json.load(open(out_b))["models"]) == ["1 fs", "4 fs"])


def main():
    t0 = time.time()
    z, names = make_world()
    S = z["numbers"].shape[0]
    print(f"      the world: {S} starts of {len(NAMES)} molecules with {sorted({int((z['numbers'][s] > 0).sum()) for s in range(S)})} atoms, stored with {NMAX} places; {time.time() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(5)
    events = {
        12: dict(nan_from=[(2, 7, 5), (0, 16, 1)], broken_from=[(1, 4, 3, 0, 0.8), (3, 13, 20, 1, -0.7), (2, 0, 9, 4, 0.9), (2, 0, 9, 1, 0.6)], blip=[(0, 9, 6, 0, 0.9)],
                far_from=[(3, 20, 8, 0, (0.0, 60.0, 0.0)), (0, 21, 9, 1, (0.0, 0.0, -49.0)), (1, 18, 7, 0, (40.0, 40.0, 0.0))], wild=[(2, 11, 15, 3.0)]),
        9: dict(nan_from=[(1, 2, 11)], broken_from=[(0, 22, 4, 0, 0.6)] + [(a, s, 2, 0, 0.7) for a in range(4) for s in (12, 13, 14)]),      # every rollout of the water molecule comes apart at step 2
        15: dict(p_h=0.9, p_heavy=0.97, broken_from=[(2, 10, 12, 2, 0.7)]),
        1: dict(nan_from=[(3, 5, 131)], broken_from=[(0, 1, 6, 0, 0.9), (2, 18, 150, 1, 0.75)], blip=[(1, 12, 7, 0, 1.0)]),
        4: dict(p_h=1.03, p_heavy=1.0, pos_noise=0.02, broken_from=[(0, 22, 40, 0, 0.6), (1, 5, 2, 1, 0.95)]),
        8: dict(p_h=0.96, p_heavy=0.93, broken_from=[(1, 6, 23, 0, 0.7)]),              # comes apart between the states at 176 and 184 fs
        11: dict(p_h=0.94, p_heavy=0.92, broken_from=[(3, 3, 14, 0, 0.8)]),
        16: dict(p_h=0.93, p_heavy=0.9, broken_from=[(2, 19, 12, 1, 0.8)]),             # between 176 and 192 fs
        32: dict(p_h=0.85, p_heavy=0.9, broken_from=[(1, 15, 4, 0, -0.65), (3, 8, 6, 0, 0.75)]),      # the second between 160 and 192 fs
        64: dict(p_h=0.7, p_heavy=0.8, broken_from=[(0, 0, 2, 0, 0.9), (2, 17, 3, 1, 0.9)]),           # the second between 128 and 192 fs
    }
    runs = [make_run(z, names, step, rng, **events[step]) for step in STEPS]
    runs.append(make_run(z, names, 1, rng, change=True, pos_noise=0.02, nan_from=[(0, 23, 44)], blip=[(1, 12, 7, 0, 1.0)]))
    print(f"      eleven made-up models; {time.time() - t0:.0f} s", flush=True)
    test_energy(z, names, runs)
    test_bonds(z, names, runs)
    test_program()
    print(f"{time.time() - t0:.0f} s")
    print("ALL PASS" if not failed else f"SOME FAILED ({len(failed)})")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
