"""
The mistake of ONE step of each published FlashMD model, against exact dynamics over the same time (a check of R11).

Why. R11 compares the published models with the exact trajectory only at the times that trajectory was saved, every
8 fs. For the 1 fs and 4 fs models the first comparison therefore comes after 8 and 2 model steps, and R11 found them
further from the truth there than one step of the 8 fs model. This script measures what R11 could not: for every model,
the state after a single step from a true state, against the exact state after the same time (1, 4, 8, 16, 32 or 64 fs).

Two stages, because the published models are in the cache of one node and the potential is in the cache of the other:

  model   (FlashMD environment, one graphics card)  for every step length, ONE step of the published model from each
          of R04's 126 starts, with the authors' integrator and no corrections (eval/published_rollout_organic.py's
          published_roller). The states are saved to <out_dir>/model_states.npz.
  exact   (worker processes with PET-MAD)            the exact state of every start after 1, 4, 8, 16, 32 and 64 fs
          (velocity Verlet, 0.25 fs steps, the settings of R04), the potential energy of every exact and every model
          state, the checks, then the comparison. The exact states are saved to <out_dir>/exact_states.npz before
          anything is compared; the result goes to <out_dir>/one_step.json.

What is compared, per step length, group of starts and class of atom (hydrogens, heavier atoms), pooled over all atoms
of the class in the group as in R04 (root mean square):
  position_mistake_A          distance between the model's atom and the exact atom
  moved_A                     how far the atom really moved in that time (for scale)
  velocity_mistake_A_per_ps   the difference between the model's and the exact velocity of the atom
  velocity_change_A_per_ps    how much the atom's velocity really changed in that time (for scale: in 1 fs a velocity
                              changes by a small part of itself, in 8 fs by about all of it)
  velocity_size_A_per_ps      the size of the exact velocity
  momentum_mistake_relative   momentum difference divided by the size of the exact momentum
and per group:
  temperature_minus_exact_K   temperature of the model's state minus that of the exact state: "pooled" (energy of motion
                              of all atoms of the group / (1.5 kB x their number), R11's measure), and the middle start
                              and the mean over starts of the per-start difference
  total_energy_minus_exact_K  the same for the total energy (motion plus potential), pooled; this is the quantity R11
                              found the 1 fs model to gain at every step
Do not read the position mistakes down a column as better or worse: the rows cover different lengths of time. Next to
the 1 fs and 4 fs rows the result gives R11's value after 8 fs (8 and 2 steps) for comparison.

Every model step here starts from a true state. The check cannot see how a model reacts to its own output.

Checks
  a. the exact states after 8, 16, 32 and 64 fs equal the states stored in R04's file at those times
  b. one step of the 8 fs model equals the first step of R11's 8 fs rollout, atom by atom (positions and momenta), and
     its pooled hydrogen mistake equals the number in R11's summary
  c. the exact states after 1 fs and 4 fs, advanced by exact dynamics to 8 fs, equal R04's 8 fs state
A check that cannot be made (a file of R11 is missing, or R04's file does not hold a time) is said so and counts as not passed.
Each exact state is computed from the start in one piece, so one wrong piece cannot spoil another.

Exit code of the exact stage: 0 = result written, every check passed, every start used; 3 = result written, a check
failed or was not made; 2 = result written, checks passed, but a start was left out for a step length (its model state
was not a number); 1 or anything else = an error or a refusal, no result (the message says why). Nothing is
overwritten: an output file that exists stops the stage.

  python eval/one_step_published_organic.py --selftest
  python eval/one_step_published_organic.py --stage model --models 1=/path/flashmd_1fs.pt 4=... --out_dir results/eval/r11/one_step
  python eval/one_step_published_organic.py --stage exact --out_dir results/eval/r11/one_step --worker_gpus 0,1,2,3,4
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from breakdown_organic import GROUPS, MASS  # noqa: E402
from breakdown_water import FS, KB  # noqa: E402

STEPS = (1, 4, 8, 16, 32, 64)
RAW_FS = 0.25
SAVED_FS = 8.0                                             # R04's file holds the exact state every 8 fs
CLASSES = {"hydrogens": lambda z: z == 1, "heavier atoms": lambda z: z > 1}
LIMIT_Q, LIMIT_P = 1e-5, 1e-5                              # checks a, b, c: A, and relative to the largest momentum


def raw_steps(fs):
    n = int(round(fs / RAW_FS))
    assert n >= 0 and abs(n * RAW_FS - fs) < 1e-12, f"{fs} fs is not a whole number of steps of {RAW_FS} fs"
    return n


def masses_of(numbers):
    unknown = sorted(set(int(v) for v in np.unique(numbers)) - set(MASS) - {0})
    assert not unknown, f"no mass in the analysis table for the elements {unknown}"
    return np.where(numbers > 0, np.vectorize(lambda v: MASS.get(int(v), 1.0))(numbers), 1.0).astype(float)


def load_starts(traj):
    with np.load(traj, allow_pickle=False) as f:
        z = {k: f[k] for k in ("numbers", "split", "molecule", "frame", "stride_fs", "truth_q", "truth_p")}
    assert float(z["stride_fs"]) == SAVED_FS, "R04's file is expected to be saved every 8 fs"
    present = z["numbers"] > 0
    n = present.sum(1)
    assert all(present[s, :n[s]].all() for s in range(len(n))), "a molecule's atoms are not the first entries of its row"
    return z, n


def model_stage(z, n_atoms, cells, rollers, log=print):
    """rollers: {step in fs: roll}; roll(numbers, q0, p0, cell, 1) -> ([start, after one step], [same for momenta]).
    Returns the arrays for model_states.npz. A state that is not a number is kept as it is and named in the log."""
    numbers, xq, xp = z["numbers"], z["truth_q"], z["truth_p"]
    S, nmax = numbers.shape
    out = {"numbers": numbers, "split": z["split"], "molecule": z["molecule"], "frame": z["frame"], "q0": xq[0].astype(float), "p0": xp[0].astype(float)}
    for step, roll in rollers.items():
        q, p = np.full((S, nmax, 3), np.nan), np.full((S, nmax, 3), np.nan)
        for s in range(S):
            n = n_atoms[s]
            Q, P = roll(numbers[s, :n], xq[0, s, :n], xp[0, s, :n], np.asarray(cells[s], float), 1)
            assert np.array_equal(Q[0], xq[0, s, :n]) and np.array_equal(P[0], xp[0, s, :n]), "the model step does not start on the truth"
            assert len(Q) == 2 and len(P) == 2, f"start {s}, {step} fs: expected the start and one state after it"
            q[s, :n], p[s, :n] = Q[1], P[1]
        bad = [s for s in range(S) if not (np.isfinite(q[s, :n_atoms[s]]).all() and np.isfinite(p[s, :n_atoms[s]]).all())]
        log(f"{step} fs: one model step from {S} starts" + (f"; starts with a value that is not a number: {bad}" if bad else ""), flush=True)
        out[f"q_{step}"], out[f"p_{step}"] = q, p
    return out


def start_dicts(z, n_atoms, cells):
    return [{"numbers": z["numbers"][s, :n_atoms[s]], "masses": np.full(n_atoms[s], np.nan), "cell": np.asarray(cells[s], float)} for s in range(len(n_atoms))]


def advance(exact, starts, q, p, n_atoms, n_raw):
    """Every start advanced by n_raw steps of 0.25 fs from the padded states q, p. Returns padded (q, p) and the
    potential energy (eV) of every end state. exact(states, n) is the worker pool."""
    S, nmax = q.shape[:2]
    Q, P = exact([(starts[s], q[s, :n_atoms[s]].astype(float), p[s, :n_atoms[s]].astype(float)) for s in range(S)], n_raw)
    v = np.array(exact.last_energies, float)
    assert len(Q) == S and len(P) == S and v.shape == (S,), "the workers returned a different number of states than were sent"
    q1, p1 = np.full((S, nmax, 3), np.nan), np.full((S, nmax, 3), np.nan)
    for s in range(S):
        q1[s, :n_atoms[s]], p1[s, :n_atoms[s]] = Q[s], P[s]
    return q1, p1, v


def exact_states(exact, z, n_atoms, cells, steps):
    """{step in fs: (q, p, potential energy)}: the exact state of every start after that time, each computed from the
    start in one piece."""
    present = z["numbers"] > 0
    starts = start_dicts(z, n_atoms, cells)
    q0, p0 = z["truth_q"][0].astype(float), z["truth_p"][0].astype(float)
    out = {}
    for step in steps:
        q, p, v = advance(exact, starts, q0, p0, n_atoms, raw_steps(step))
        assert np.isfinite(q[present]).all() and np.isfinite(p[present]).all() and np.isfinite(v).all(), \
            f"the exact dynamics returned a value that is not a number at {step} fs"
        out[step] = (q, p, v)
    return out


def usable(m, step, n_atoms):
    """Which starts have a model state made of numbers at this step length."""
    q, p = m[f"q_{step}"], m[f"p_{step}"]
    return np.array([np.isfinite(q[s, :n_atoms[s]]).all() and np.isfinite(p[s, :n_atoms[s]]).all() for s in range(len(n_atoms))])


def model_potentials(exact, z, m, n_atoms, cells, steps):
    """{step: potential energy (eV) of the model's state of every start; NaN where that state is not a number}."""
    starts = start_dicts(z, n_atoms, cells)
    out = {}
    for step in steps:
        ok = np.flatnonzero(usable(m, step, n_atoms))
        v = np.full(len(n_atoms), np.nan)
        if len(ok):
            exact([(starts[s], m[f"q_{step}"][s, :n_atoms[s]], m[f"p_{step}"][s, :n_atoms[s]]) for s in ok], 0)
            got = np.array(exact.last_energies, float)
            assert got.shape == (len(ok),), "the workers returned a different number of energies than states sent"
            v[ok] = got
        out[step] = v
    return out


def largest_difference(qa, pa, qb, pb, present):
    """Largest position difference (A) and largest momentum difference relative to the largest momentum of b."""
    return float(np.abs(qa - qb)[present].max()), float(np.abs(pa - pb)[present].max() / np.abs(pb[present]).max())


def compare(z, m, ex, steps, pot_model=None):
    """m: the arrays of model_states.npz. ex: from exact_states. pot_model: from model_potentials (None: no total
    energy). Returns the result dict."""
    numbers, split = z["numbers"], z["split"]
    present = numbers > 0
    mass = masses_of(numbers)
    n_atoms = present.sum(1)
    q0, p0 = z["truth_q"][0].astype(float), z["truth_p"][0].astype(float)
    assert np.array_equal(m["numbers"], numbers) and np.array_equal(m["q0"][present], q0[present]) and np.array_equal(m["p0"][present], p0[present]), \
        "the model states were not made from these starts"
    to_A_per_ps = FS * 1000.0                              # a velocity in the file's units (A per ASE time unit) x FS x 1000 = A per ps

    def pooled(d2, sel):                                   # root mean square over the chosen atoms
        return float(np.sqrt(d2[sel].mean())) if sel.any() else None

    def kinetic(p):                                        # per start, eV
        return np.where(present, (np.nan_to_num(p) ** 2).sum(-1) / (2 * mass), 0.0).sum(1)
    out = {"steps_fs": list(steps), "groups": {}}
    for gname, gsplit in GROUPS.items():
        g = split == gsplit
        rows = {}
        for step in steps:
            qm, pm = m[f"q_{step}"], m[f"p_{step}"]
            qe, pe, ve = ex[step]
            use = g & usable(m, step, n_atoms)
            row = {"starts": int(g.sum()), "starts_used": int(use.sum())}
            vel2 = lambda a: (a ** 2).sum(-1) / mass ** 2 * to_A_per_ps ** 2   # noqa: E731  squared velocity, (A per ps)^2
            for cname, pick in CLASSES.items():
                sel = pick(numbers) & present & use[:, None]
                if not sel.any():
                    row[cname] = None
                    continue
                row[cname] = {"position_mistake_A": pooled(((qm - qe) ** 2).sum(-1), sel), "moved_A": pooled(((qe - q0) ** 2).sum(-1), sel),
                              "velocity_mistake_A_per_ps": pooled(vel2(pm - pe), sel), "velocity_change_A_per_ps": pooled(vel2(pe - p0), sel),
                              "velocity_size_A_per_ps": pooled(vel2(pe), sel),
                              "momentum_mistake_relative": pooled(((pm - pe) ** 2).sum(-1), sel) / pooled((pe ** 2).sum(-1), sel)}
            if use.any():
                unit = 1.5 * KB * n_atoms
                km, ke = kinetic(pm), kinetic(pe)
                dT = ((km - ke) / unit)[use]
                row["temperature_minus_exact_K"] = {"pooled": float((km - ke)[use].sum() / unit[use].sum()), "median": float(np.median(dT)), "mean": float(dT.mean())}
                if pot_model is not None:
                    dE = (km + pot_model[step] - ke - ve)[use]
                    assert np.isfinite(dE).all(), f"{step} fs: no potential energy for a model state that is made of numbers"
                    row["total_energy_minus_exact_K"] = {"pooled": float(dE.sum() / unit[use].sum()), "median": float(np.median(dE / unit[use]))}
            else:
                row["temperature_minus_exact_K"] = None
            rows[str(step)] = row
        out["groups"][gname] = rows
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- built-in tests
def selftest():
    from petmad_worker import stub_energy, stub_forces, verlet
    ok = True

    def report(name, good):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {name}: {'PASS' if good else 'FAIL'}")
    rng = np.random.default_rng(0)
    rows = ([6, 1, 1, 1, 1], [6, 6, 8, 1, 1, 1, 1, 1, 1], [7, 1, 1, 1], [6, 8, 8, 1])
    S, nmax = 8, 10
    numbers = np.zeros((S, nmax), int)
    for s in range(S):
        numbers[s, :len(rows[s % 4])] = rows[s % 4]
    present = numbers > 0
    n_atoms = present.sum(1)
    mass = masses_of(numbers)
    q0 = np.where(present[..., None], rng.normal(scale=0.9, size=(S, nmax, 3)), np.nan)
    p0 = np.where(present[..., None], rng.normal(size=(S, nmax, 3)) * np.sqrt(mass * KB * 700.0)[..., None], np.nan)
    dt = RAW_FS * FS
    calls = []

    class FakeExact:                                       # the worker's velocity Verlet with its made-up forces and the analysis masses
        last_energies = None

        def __call__(self, states, n_raw):
            calls.append((len(states), n_raw))
            Q, P, V = [], [], []
            for st, q, p in states:
                assert np.isnan(st["masses"]).all()
                m_ = np.array([MASS[int(v)] for v in st["numbers"]])
                a, b = verlet(stub_forces, np.array(q, float), np.array(p, float), m_, n_raw, dt)
                Q.append(a); P.append(b); V.append(stub_energy(a))
            self.last_energies = V
            return Q, P
    fake = FakeExact()
    one = lambda s, n_raw: verlet(stub_forces, q0[s, :n_atoms[s]], p0[s, :n_atoms[s]], mass[s, :n_atoms[s]], n_raw, dt)   # noqa: E731
    # R04's layout: the truth at 0 and 8 fs
    tq, tp = np.full((2, S, nmax, 3), np.nan), np.full((2, S, nmax, 3), np.nan)
    tq[0], tp[0] = q0, p0
    for s in range(S):
        tq[1, s, :n_atoms[s]], tp[1, s, :n_atoms[s]] = one(s, 32)
    z = {"numbers": numbers, "split": np.array(["train"] * 4 + ["test"] * 4), "molecule": np.array([f"m{s}" for s in range(S)]), "frame": np.arange(S),
         "stride_fs": np.array(8.0), "truth_q": tq, "truth_p": tp}
    cells = [np.eye(3) * 30.0] * S
    report("the numbers of steps of 0.25 fs are 4, 16, 32, 64, 128 and 256", [raw_steps(s) for s in STEPS] == [4, 16, 32, 64, 128, 256])

    def made_up_model(step, shrink, shift):
        """One step of `step` fs: the exact state, then every momentum times `shrink`, and atom number k of the molecule
        moved by k x shift A along x (so the mistake differs from atom to atom)."""
        def roll(numbers_, q, p, cell, n_frames):
            assert n_frames == 1
            m_ = np.array([MASS[int(v)] for v in numbers_])
            a, b = verlet(stub_forces, np.array(q, float), np.array(p, float), m_, raw_steps(step), dt)
            a = a + np.arange(len(numbers_))[:, None] * np.array([shift, 0.0, 0.0])
            return [np.array(q, float), a], [np.array(p, float), shrink * b]
        return roll
    steps3 = (1, 4, 8, 16, 64)
    m = model_stage(z, n_atoms, cells, {1: made_up_model(1, 1.0, 0.0), 4: made_up_model(4, 1.0, 0.0), 8: made_up_model(8, 0.9, 0.01),
                                        16: made_up_model(16, 1.0, 0.0), 64: made_up_model(64, 1.1, 0.0)}, log=lambda *a, **k: None)
    report("model stage: one state per start and step length, padded like the file, the start kept",
           sorted(k for k in m if k[:2] in ("q_", "p_")) == sorted(f"{x}_{s}" for x in "qp" for s in steps3) and m["q_8"].shape == (S, nmax, 3)
           and np.isnan(m["q_8"][~present]).all() and np.isfinite(m["q_8"][present]).all() and np.array_equal(m["q0"][present], q0[present]))
    ex = exact_states(fake, z, n_atoms, cells, steps3)
    by_hand = {step: [one(s, raw_steps(step)) for s in range(S)] for step in steps3}
    report("exact stage: every time is computed from the start in one piece with the right number of steps (4, 16, 32, 64, 256), "
           "the state after 8 fs equals the 8 fs state of R04's layout, and the potential energy belongs to the end state",
           [c for c in calls] == [(S, 4), (S, 16), (S, 32), (S, 64), (S, 256)]
           and all(np.array_equal(ex[step][0][s, :n_atoms[s]], by_hand[step][s][0]) and np.array_equal(ex[step][1][s, :n_atoms[s]], by_hand[step][s][1])
                   for step in steps3 for s in range(S))
           and largest_difference(ex[8][0], ex[8][1], tq[1], tp[1], present) == (0.0, 0.0)
           and all(abs(ex[16][2][s] - stub_energy(by_hand[16][s][0])) < 1e-12 for s in range(S)))
    pm_ = model_potentials(fake, z, m, n_atoms, cells, steps3)
    r = compare(z, m, ex, steps3, pm_)
    g = r["groups"]["seen molecules (new states)"]
    # by hand, for the 8 fs made-up model in the first group (starts 0 to 3): atom k is k x 0.01 A off; every momentum is a tenth too small
    seen = np.arange(4)
    k_of = np.tile(np.arange(nmax), (S, 1))
    hyd = (numbers == 1) & (np.arange(S) < 4)[:, None]
    heavy = (numbers > 1) & (np.arange(S) < 4)[:, None]
    rms_k = lambda sel: float(np.sqrt(((0.01 * k_of[sel]) ** 2).mean()))   # noqa: E731
    vel = lambda a, sel: float(np.sqrt((((a ** 2).sum(-1) / mass ** 2)[sel]).mean()) * FS * 1000.0)   # noqa: E731
    K = lambda p: np.where(present, (np.nan_to_num(p) ** 2).sum(-1) / (2 * mass), 0.0).sum(1)   # noqa: E731
    unit = 1.5 * KB * n_atoms
    Ke8 = K(ex[8][1])
    report("comparison, positions: pooled over the atoms of a class (the mistake differs from atom to atom), against the exact state; "
           "the movement is that of the exact state from the start; an exact model has no mistake",
           abs(g["8"]["hydrogens"]["position_mistake_A"] - rms_k(hyd)) < 1e-12 and abs(g["8"]["heavier atoms"]["position_mistake_A"] - rms_k(heavy)) < 1e-12
           and rms_k(hyd) != rms_k(heavy)
           and abs(g["8"]["hydrogens"]["moved_A"] - float(np.sqrt((((ex[8][0] - q0) ** 2).sum(-1))[hyd].mean()))) < 1e-12
           and g["1"]["hydrogens"]["position_mistake_A"] == 0.0 and g["1"]["heavier atoms"]["momentum_mistake_relative"] == 0.0
           and g["64"]["hydrogens"]["moved_A"] > g["1"]["hydrogens"]["moved_A"] > 0)
    report("comparison, momenta: a tenth too small reads 0.1 of their size for both classes and a velocity mistake of a tenth of the exact velocity; "
           "the velocity change is that of the exact state from the start, in A per ps",
           abs(g["8"]["hydrogens"]["momentum_mistake_relative"] - 0.1) < 1e-12 and abs(g["8"]["heavier atoms"]["momentum_mistake_relative"] - 0.1) < 1e-12
           and abs(g["8"]["hydrogens"]["velocity_mistake_A_per_ps"] - 0.1 * vel(ex[8][1], hyd)) < 1e-9
           and abs(g["8"]["hydrogens"]["velocity_size_A_per_ps"] - vel(ex[8][1], hyd)) < 1e-9
           and abs(g["8"]["heavier atoms"]["velocity_change_A_per_ps"] - vel(ex[8][1] - p0, heavy)) < 1e-9
           and g["8"]["hydrogens"]["velocity_size_A_per_ps"] > g["8"]["heavier atoms"]["velocity_size_A_per_ps"] > 0)
    # the unit, by hand: a hydrogen with the energy of motion of 300 K per direction, m v^2 = 3 kB T, moves at 27.2 A per ps (2,725 m/s)
    v_h = np.sqrt(3 * KB * 300.0 / MASS[1]) * FS * 1000.0
    report(f"the velocity unit: a hydrogen at 300 K moves at 27.2 A per ps (got {v_h:.1f})", abs(v_h - 27.2) < 0.2)
    dT8 = -0.19 * Ke8[seen] / unit[seen]
    report("comparison, temperature: momenta a tenth too small give 0.19 of the exact temperature less: pooled over atoms, middle start and mean; "
           "a tenth too large, 0.21 more",
           abs(g["8"]["temperature_minus_exact_K"]["pooled"] - (-0.19 * Ke8[seen].sum() / unit[seen].sum())) < 1e-9
           and abs(g["8"]["temperature_minus_exact_K"]["mean"] - dT8.mean()) < 1e-9 and abs(g["8"]["temperature_minus_exact_K"]["median"] - np.median(dT8)) < 1e-9
           and abs(dT8.mean() - (-0.19 * Ke8[seen].sum() / unit[seen].sum())) > 1e-3
           and abs(g["64"]["temperature_minus_exact_K"]["pooled"] - 0.21 * K(ex[64][1])[seen].sum() / unit[seen].sum()) < 1e-9
           and abs(g["1"]["temperature_minus_exact_K"]["pooled"]) < 1e-12)
    Vm8 = np.array([stub_energy(m["q_8"][s, :n_atoms[s]]) for s in range(S)])
    dE8 = (K(m["p_8"]) + Vm8 - Ke8 - ex[8][2])[seen]
    report("comparison, total energy: motion plus the potential energy of the model's own state, minus the same for the exact state, pooled; "
           "zero for an exact model",
           abs(g["8"]["total_energy_minus_exact_K"]["pooled"] - dE8.sum() / unit[seen].sum()) < 1e-9
           and abs(g["8"]["total_energy_minus_exact_K"]["median"] - np.median(dE8 / unit[seen])) < 1e-9
           and abs(g["8"]["total_energy_minus_exact_K"]["pooled"] - g["8"]["temperature_minus_exact_K"]["pooled"]) > 1e-3
           and abs(g["4"]["total_energy_minus_exact_K"]["pooled"]) < 1e-9 and g["8"]["starts"] == 4 and g["8"]["starts_used"] == 4)
    # a start whose model state is not a number (here: one momentum) is left out of every value of its group and counted
    m2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
    m2["p_8"][1, 0, 0] = np.nan
    pm2 = model_potentials(fake, z, m2, n_atoms, cells, (8,))
    r2 = compare(z, m2, ex, (8,), pm2)
    g2 = r2["groups"]["seen molecules (new states)"]["8"]
    keep = np.array([0, 2, 3])
    hyd3 = (numbers == 1) & np.isin(np.arange(S), keep)[:, None]
    report("a start whose model state is not a number is left out of the positions, the momenta, the temperature and the energy of its group, "
           "gets no potential energy, and the count says so; the other group is untouched",
           g2["starts_used"] == 3 and r2["groups"]["unseen molecules"]["8"]["starts_used"] == 4 and np.isnan(pm2[8][1]) and np.isfinite(pm2[8][[0, 2, 3]]).all()
           and abs(g2["hydrogens"]["position_mistake_A"] - rms_k(hyd3)) < 1e-12 and abs(g2["hydrogens"]["momentum_mistake_relative"] - 0.1) < 1e-12
           and abs(g2["temperature_minus_exact_K"]["pooled"] - (-0.19 * Ke8[keep].sum() / unit[keep].sum())) < 1e-9
           and abs(g2["total_energy_minus_exact_K"]["pooled"] - dE8[[0, 2, 3]].sum() / unit[keep].sum()) < 1e-9
           and r2["groups"]["unseen molecules"]["8"] == r["groups"]["unseen molecules"]["8"])
    m3 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
    m3["q_8"][:4] = np.nan
    r3 = compare(z, m3, ex, (8,), model_potentials(fake, z, m3, n_atoms, cells, (8,)))
    report("a group with no usable start gives empty entries, not an error",
           r3["groups"]["seen molecules (new states)"]["8"] == {"starts": 4, "starts_used": 0, "hydrogens": None, "heavier atoms": None, "temperature_minus_exact_K": None})
    refused = 0
    for key, change in (("q0", 1e-3), ("p0", 1e-3)):
        try:
            compare(z, {**m, key: m[key] + change}, ex, (8,))
        except AssertionError:
            refused += 1
    report("model states that were made from other starts (other positions, or other momenta) are refused", refused == 2)
    # check c's arithmetic: the exact 1 fs state advanced by 28 more steps is the 8 fs state
    q1, p1, _ = ex[1]
    q8, p8, _ = advance(fake, start_dicts(z, n_atoms, cells), q1, p1, n_atoms, raw_steps(8 - 1))
    dq, dp = largest_difference(q8, p8, tq[1], tp[1], present)
    report("the exact 1 fs state advanced by 28 more steps is the 8 fs state of the file (to rounding)", dq < 1e-10 and dp < 1e-10 and raw_steps(7) == 28)
    try:
        masses_of(np.array([[6, 1, 9]]))
        refused = False
    except AssertionError:
        refused = True
    report("an element without a mass in the analysis table is refused", refused)
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(os.path.join(tmp, "t.npz"), **z)
        z2, n2 = load_starts(os.path.join(tmp, "t.npz"))
        np.savez(os.path.join(tmp, "u.npz"), **{**z, "stride_fs": np.array(4.0)})
        try:
            load_starts(os.path.join(tmp, "u.npz"))
            refused = False
        except AssertionError:
            refused = True
        report("load_starts reads the file and the number of atoms of every start, and refuses a file that is not saved every 8 fs",
               (n2 == n_atoms).all() and np.array_equal(z2["numbers"], numbers) and refused)
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("model", "exact"))
    ap.add_argument("--traj", default="results/eval/r04/trajectories.npz")
    ap.add_argument("--train_xyz", default="data/organic8/train.xyz")
    ap.add_argument("--test_xyz", default="data/organic8/test.xyz")
    ap.add_argument("--models", nargs="*", default=[], help="for the model stage: <step in fs>=<model file>, one per step length")
    ap.add_argument("--r11", default="results/eval/r11", help="for the exact stage: where R11's results are (check b and the values after 8 fs)")
    ap.add_argument("--out_dir", default="results/eval/r11/one_step")
    ap.add_argument("--worker_python", default="/storage3/lauren/code/flashmd/.venv/bin/python")
    ap.add_argument("--worker_gpus", default="", help="for the exact stage: the graphics cards for the workers, for example 0,1,2,3,4 (no default: other people use the nodes)")
    ap.add_argument("--workers_per_gpu", type=int, default=3)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.stage:
        ap.error("give --stage model or --stage exact")
    from energy_saved_organic import read_cells
    z, n_atoms = load_starts(args.traj)
    cells = read_cells(z, args.train_xyz, args.test_xyz)
    present = z["numbers"] > 0
    states_path, exact_path, result_path = (os.path.join(args.out_dir, n) for n in ("model_states.npz", "exact_states.npz", "one_step.json"))
    if args.stage == "model":
        if os.path.exists(states_path):
            sys.exit(f"{states_path} exists; nothing is overwritten")
        files = dict(a.split("=", 1) for a in args.models)
        assert sorted(int(k) for k in files) == sorted(STEPS), f"give one model file for each of {STEPS} fs"
        import torch
        from published_rollout_organic import published_roller
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rollers, info = {}, {}
        for step in STEPS:
            rollers[step], info[step] = published_roller(files[str(step)], device, step_fs=float(step), sub=1)   # refuses a file whose own step is not `step`
            info[step]["sha256"] = sha256(files[str(step)])
            print(f"{step} fs: {info[step]}", flush=True)
        out = model_stage(z, n_atoms, cells, rollers)
        os.makedirs(args.out_dir, exist_ok=True)
        with open(states_path + ".tmp", "wb") as f:
            np.savez(f, **out)
        os.replace(states_path + ".tmp", states_path)
        with open(os.path.join(args.out_dir, "models.json"), "w") as f:
            json.dump({str(k): v for k, v in info.items()}, f, indent=1)
        print("wrote", states_path, flush=True)
        return

    for path in (exact_path, result_path):
        if os.path.exists(path):
            sys.exit(f"{path} exists; nothing is overwritten")
    with np.load(states_path, allow_pickle=False) as f:
        m = {k: f[k] for k in f.files}
    from rollout_error_organic import Exact
    if not args.worker_gpus:
        sys.exit("name the graphics cards for the workers with --worker_gpus (for example 0,1,2,3,4)")
    gpus = [int(g) for g in args.worker_gpus.split(",")]
    logs = os.path.join(args.out_dir, f"workers_{time.strftime('%Y%m%d_%H%M%S')}")       # one folder of worker logs per attempt
    os.makedirs(logs)
    exact = Exact(args.worker_python, gpus, args.workers_per_gpu, logs)
    try:
        ex = exact_states(exact, z, n_atoms, cells, STEPS)
        starts = start_dicts(z, n_atoms, cells)
        on = {step: advance(exact, starts, ex[step][0], ex[step][1], n_atoms, raw_steps(SAVED_FS - step)) for step in (1, 4)}   # check c
        pot_model = model_potentials(exact, z, m, n_atoms, cells, STEPS)
    finally:
        exact.close()
    saved = {}
    for step in STEPS:                                      # kept before anything is compared, so that no question needs the dynamics again
        saved[f"q_{step}"], saved[f"p_{step}"], saved[f"potential_eV_{step}"] = ex[step]
        saved[f"model_potential_eV_{step}"] = pot_model[step]
    for step in (1, 4):
        saved[f"q_{step}_advanced_to_8"], saved[f"p_{step}_advanced_to_8"] = on[step][0], on[step][1]
    with open(exact_path + ".tmp", "wb") as f:
        np.savez(f, **saved)
    os.replace(exact_path + ".tmp", exact_path)
    print("wrote", exact_path, flush=True)

    checks, passed = {}, True
    tq, tp = z["truth_q"], z["truth_p"]
    for step in (8, 16, 32, 64):                            # check a
        k = int(round(step / SAVED_FS))
        if k >= tq.shape[0]:
            passed = False
            checks[f"a_exact_{step}_fs_against_R04"] = {"passed": False, "reason": f"not made: R04's file holds {int(tq.shape[0])} saved times and none at {step} fs"}
            print(f"check a, {step} fs: NOT MADE (R04's file holds {int(tq.shape[0])} saved times and none at {step} fs): counted as not passed", flush=True)
            continue
        dq, dp = largest_difference(ex[step][0], ex[step][1], tq[k], tp[k], present)
        good = dq < LIMIT_Q and dp < LIMIT_P
        passed &= good
        checks[f"a_exact_{step}_fs_against_R04"] = {"largest_position_difference_A": dq, "largest_momentum_difference_relative": dp, "passed": bool(good)}
        print(f"check a, {step} fs: the exact state against the state of R04's file: largest difference {dq:.2e} A, momenta {dp:.2e} of the largest "
              f"(limits {LIMIT_Q:g} and {LIMIT_P:g}): {'PASS' if good else 'FAIL'}", flush=True)
    for step in (1, 4):                                     # check c
        dq, dp = largest_difference(on[step][0], on[step][1], tq[1], tp[1], present)
        good = dq < LIMIT_Q and dp < LIMIT_P
        passed &= good
        checks[f"c_exact_{step}_fs_advanced_to_8_fs_against_R04"] = {"largest_position_difference_A": dq, "largest_momentum_difference_relative": dp, "passed": bool(good)}
        print(f"check c, {step} fs: the exact state advanced to 8 fs against the 8 fs state of R04's file: {dq:.2e} A, momenta {dp:.2e}: {'PASS' if good else 'FAIL'}", flush=True)

    out = compare(z, m, ex, STEPS, pot_model)
    # check b: against R11's 8 fs rollout, atom by atom, and against its summary; and R11's values after 8 fs for the short steps
    r11_traj, r11_sum = os.path.join(args.r11, "8fs", "trajectories.npz"), os.path.join(args.r11, "8fs", "summary.json")
    if os.path.exists(r11_traj) and os.path.exists(r11_sum) and usable(m, 8, n_atoms).all():
        with np.load(r11_traj, allow_pickle=False) as f:
            rq, rp = f["published_dq"][1].astype(float), f["published_dp"][1].astype(float)
        dq = float(np.abs((m["q_8"] - tq[1]) - rq)[present].max())
        dp = float(np.abs((m["p_8"] - tp[1]) - rp)[present].max() / np.abs(tp[1][present]).max())
        tab = json.load(open(r11_sum))["distance_from_true_position_A"]["published"]
        nums = {gname: (out["groups"][gname]["8"]["hydrogens"]["position_mistake_A"], tab[gname]["hydrogens"][1]) for gname in GROUPS}
        good = dq < LIMIT_Q and dp < LIMIT_P and all(abs(a - b) < 1e-4 for a, b in nums.values())
        checks["b_8_fs_model_step_against_R11"] = {"largest_position_difference_A": dq, "largest_momentum_difference_relative": dp,
                                                  "hydrogen_mistake_here_and_in_R11_A": {k: list(v) for k, v in nums.items()}, "passed": bool(good)}
        print(f"check b: one step of the 8 fs model against the first step of R11's 8 fs rollout, atom by atom: {dq:.2e} A, momenta {dp:.2e}; "
              f"pooled hydrogen mistake here and in R11: {', '.join(f'{a:.5f} and {b:.5f} A' for a, b in nums.values())}: {'PASS' if good else 'FAIL'}", flush=True)
    else:
        good = False
        checks["b_8_fs_model_step_against_R11"] = {"passed": False, "reason": "not made: R11's 8 fs files are missing, or an 8 fs model state is not a number"}
        print(f"check b: NOT MADE ({r11_traj} or {r11_sum} is missing, or an 8 fs model state is not a number): counted as not passed", flush=True)
    passed &= good
    after8 = {}
    for step in (1, 4, 8):
        path = os.path.join(args.r11, f"{step}fs", "summary.json")
        if os.path.exists(path):
            tab = json.load(open(path))["distance_from_true_position_A"]["published"]
            after8[str(step)] = {gname: {c: tab[gname][c][1] for c in CLASSES if isinstance(tab[gname].get(c), list)} for gname in GROUPS}
    out["R11_distance_from_true_position_after_8_fs_A"] = after8
    out["checks"] = checks
    left_out = {gname: {s: r["starts"] - r["starts_used"] for s, r in out["groups"][gname].items() if r["starts_used"] < r["starts"]} for gname in GROUPS}
    out["starts_left_out"] = left_out
    with open(result_path + ".tmp", "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    os.replace(result_path + ".tmp", result_path)

    for gname in GROUPS:
        for step in STEPS:
            r = out["groups"][gname][str(step)]
            head = f"{gname}, {step} fs ({r['starts_used']} of {r['starts']} starts)"
            if not r["starts_used"]:
                print(f"{head}: no start with a model state made of numbers", flush=True)
                continue
            h, x, t = r["hydrogens"], r["heavier atoms"], r["temperature_minus_exact_K"]
            part = lambda c, name: (f"{name} {c['position_mistake_A']:.4f} A off after moving {c['moved_A']:.4f} A, velocity {c['velocity_mistake_A_per_ps']:.2f} A per ps off "   # noqa: E731
                                    f"after changing by {c['velocity_change_A_per_ps']:.2f} (size {c['velocity_size_A_per_ps']:.1f})") if c else f"{name}: none"
            print(f"{head}: {part(h, 'hydrogens')}; {part(x, 'heavier atoms')}; temperature against exact {t['pooled']:+.2f} K, "
                  f"total energy {r['total_energy_minus_exact_K']['pooled']:+.2f} K per atom", flush=True)
    for gname, d in left_out.items():
        if d:
            print(f"{gname}: starts left out because their model state is not a number, by step length: {d}", flush=True)
    print("wrote", result_path, flush=True)
    sys.exit(3 if not passed else (2 if any(left_out.values()) else 0))


if __name__ == "__main__":
    main()
