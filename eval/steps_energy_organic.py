"""
R16: the energy of the eleven step models' rollouts, and three things about their bonds: the error against how far
a bond is stretched, the error by type of bond, and which bond breaks first. See experiments/R16/card.md.

Nothing here runs a model. It reads what R15 stored (results/eval/r15/steps_<tag>.npz: for every model of the set
of experiments/R12/card.md its single steps from true states and its 300 fs rollouts from the true states at 0, 3,
6 and 9 fs after each of R04's 126 starts) and the true paths of R14 (exact dynamics with PET-MAD, every 1 fs).

  --what bonds     (processors only) three things about the bonds:
    1. error against stretch
      For every bond: how far it is stretched or squeezed at a moment = its true length at that moment minus its
      usual length (the mean of its true length over the whole true path, 60 fs before the start to 1000 fs after).
      Against that, the model's error at the same moment (model bond length minus true bond length):
        - after ONE step from a true state (the single steps of R15), and
        - after 10 steps of a rollout (rollouts still intact by R15's rule; models with fewer than 10 steps: none).
      Per kind of bond (C-H, N-H, O-H, between heavier atoms), in bins of the stretch: the mean error with its sign
      (below zero: the model's bond is too short), the typical size of the error (root mean square), how many
      values and molecules. The same for the moments at which the true bond is getting longer and getting shorter.
      And three numbers over all values of a kind:
        - the slope of the straight line through error against stretch (least squares). A slope of -0.1 means:
          for every 0.01 A that the true bond is stretched, the model's bond is 0.001 A too short, and as much
          too long when it is squeezed. 0: the error does not lean with the stretch. -1: the model's bond has
          nothing left to do with the true bond's swing. The slope alone cannot tell a model that swings less
          from one that swings out of step, so it is split in two:
        - the swing of the model over the true swing: the spread of the model's stretch (the true stretch plus
          the error) over the spread of the true stretch. Below 1: the model's bond swings less than the true one.
        - in step: how closely the model's stretch follows the true stretch from moment to moment (their
          correlation; 1: exactly in step, 0: no relation).
        slope + 1 = swing x in step.
    2. error by type of bond
      The types are the names of eval/vib_cycle_times.py: the two elements, each with its number of bonded
      neighbours (C4-H1: a hydrogen on a carbon with four neighbours; C3-C3: two carbons with three neighbours
      each). Per type: the typical error (root mean square) after one step from a true state, after 10 steps of
      a rollout and about 180 fs into a rollout (intact rollouts), with how many bonds and molecules; the error
      of C3-H1 minus that of C4-H1 with the molecules drawn together; and, when --train_xyz is given, how often
      the type occurs among the bonds of the training frames (the same rule for what a bond is, applied to every
      frame of the file, each pair at the distance of its nearest periodic copy) and the rank correlation between
      that and the error across the types with values from at least 8 molecules.
    3. the first bond to break
      For every rollout that is not intact at its end: the first step at which a bond is more than 0.5 A from its
      true length, and which bond is furthest off at that step (its type and kind). A rollout whose state stopped
      being a number is counted apart. Counts per kind and type, and the list of the events.

  --what energy    (graphics cards: the potential energy of every state comes from PET-MAD 1.0.0, the potential
                    that made the data, through the worker processes of eval/petmad_worker.py asked to take 0 steps)
      For every model and every state of its rollouts that is read (every step; for the 1 fs models every 4th
      step, which is every 4 fs): kinetic energy (ASE's standard masses, as the exact dynamics used), potential
      energy, and their sum, each minus the same for the TRUE state at the same time. Exact dynamics keeps the
      total constant, so "total minus truth" is the energy the model has gained (above zero) or lost (below).
      Unit, as R08: energy per atom divided by 1.5 kB, which reads in kelvin; "kinetic minus truth" is then the
      error of the temperature. Pooled over the atoms of the rollouts that are used:
        - rollouts intact at that step by R15's rule (every bond within 0.5 A of its true length so far): THE
          reading; with how many rollouts that is;
        - all rollouts whose state is a number: beside it (a few rollouts that came apart can carry most of it).
          A state with an atom further than 50 A (distance) from where the atom started is not sent to the
          potential and counts as no number here; how many such states there are is written per model.
      Beside the pooled mean, per time: the typical size (root mean square over rollouts) of a rollout's total
      minus truth, the median over the rollouts (a few wild rollouts cannot carry it) and the largest single
      rollout. "Intact" looks at bond lengths only: a rollout with sound bonds and wild momenta is intact.
      The models side by side at 180 fs (a model without a state there: the straight line between its two states
      on either side): total, kinetic and potential minus truth; the differences 32 minus 8 fs, 64 minus 8 fs,
      1 minus 8 fs and, for the two 1 fs models, change of momentum minus momentum; the trend of the total with
      the step over the models from 4 to 16 fs; and the 12 fs model against the mean of the 9 and 15 fs models.
      Each of these with the molecules drawn together for all models that enter it. The per-molecule sums behind
      the pooled values are written into the result, so that any other difference can be given its uncertainty.
      Check on the true path, made before any model is read (limits set from what R08 measured on these
      molecules; see the constants): the true total energy of every start, at every time any model is read,
      minus its value at the rollout's start.
        - A start that changes by 10 K or more is listed and left out for every model; more than 5 of the 126
          starts left out: the check fails.
        - Pooled over the starts used, the change stays below 0.5 K at every time read; otherwise the check fails.
      After a failed check no state of any model is sent to the potential: the result file holds the check only
      and the exit code is 3 (1: the program refused or stopped with an error).
      The wandering of single starts (R08: typical 0.43 K, worst 3.7 K) is reported; it is the smallest change
      of a model's energy that this measurement could tell from none. Every model's result also carries the
      pooled true total minus its start at the model's own times.

How well a number is known: the molecules are drawn again with replacement (1000 drawings, seed 0, the drawings of
R15's analysis); "uncertainty" is the spread (standard deviation) of the number over the drawings. Given over all
42 molecules (the reading) and over the 21 never seen in training (a check beside it).

Fair between the models: the same true states, start times and total time for every model; the models that
predict the momentum are compared with each other, the 1 fs model that predicts the change of momentum only with
the 1 fs model that predicts the momentum.

  python eval/steps_energy_organic.py --what bonds --truth results/eval/r14/organic_truth.npz \
      --runs results/eval/r15/steps_1fs.npz ... --out results/eval/r16/steps_bonds.json --workers 16 \
      --train_xyz data/organic_steps/organic8/train.xyz
  python eval/steps_energy_organic.py --what energy --truth results/eval/r14/organic_truth.npz \
      --runs results/eval/r15/steps_1fs.npz ... --out results/eval/r16/steps_energy.json --worker_gpus 0,1,2,3
Tests: checks/test_steps_energy.py (made-up molecules and models with known answers; no model, no PET-MAD).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval import steps_analyse_organic as sa  # noqa: E402
from eval import vibrations as vb  # noqa: E402
from eval import vib_cycle_times as ct  # noqa: E402
from breakdown_organic import MASS  # noqa: E402   ASE's standard masses (amu): the masses of the exact dynamics
from breakdown_water import KB  # noqa: E402       eV/K; momenta are in ASE units, so p^2 / (2 m) is in eV with m in amu

READ_EVERY_FS = 4.0               # energy: a rollout's states are read at least this far apart (1 fs models: every 4th step)
# energy, the check on the true path. Exact dynamics keeps the total energy; the true paths were made with 0.25 fs steps, which
# lets it wander a little and come back. R08 measured that wandering on these molecules (about 770 K hot): typical start
# 0.43 K, worst 3.7 K, 61 of 126 starts above 0.5 K, and no drift of the pooled total (constant to 0.1 K). The limits were
# set from those sizes, before any number of R16:
TRUTH_START_LIMIT_K = 10.0        # a start whose true total energy changes by this much or more at a time read is left out: its path is not the exact path
TRUTH_MAY_FAIL = 5                # more starts than this left out, and the result is not to be read
TRUTH_POOLED_LIMIT_K = 0.5        # pooled over the starts used, the true total energy may differ from its value at the rollout's start by less than this at every time read
STRETCH_EDGES_A = (-0.08, -0.05, -0.03, -0.015, -0.005, 0.005, 0.015, 0.03, 0.05, 0.08)
STRETCH_AFTER_STEPS = 10
LATE_FS = 180.0                   # bonds by type: also read at the whole number of steps closest to this time
KINDS = ("C-H", "N-H", "O-H", sa.HEAVY)
BATCH = 10000                     # energy: states sent to the workers in one call
IN_LINE_ENERGY = (12.0, 9.0, 15.0, 180.0)   # energy: the step in line with C-H, the two steps beside it that are in line with nothing, and a time (fs) at which all three have a state
AT_FS = 180.0                     # energy: the time at which the models are compared with each other (a model without a state there: the straight line between its two states on either side)
COMPARE = (("32 fs", "8 fs"), ("64 fs", "8 fs"), ("1 fs", "8 fs"), ("1 fs, predicts the change of momentum", "1 fs"))     # energy: first minus second at AT_FS, with the molecules drawn together
TREND_STEPS = (4.0, 16.0)         # energy: the models (predicting the momentum) with a step in this range make up the trend of the energy with the step
TYPE_PAIR = ("C3-H1", "C4-H1")    # bonds by type: the error of the first minus that of the second, with the molecules drawn together
FAR_A = 50.0                      # energy: a state of a model with an atom further than this from where the atom started is not sent to the potential (the molecule has flown apart)


# ---------------------------------------------------------------- how well a number is known
def subsets_and_draws(T, n_draws, seed):
    """The two sets of molecules and their drawings, made exactly as eval/steps_analyse_organic.analyse makes them."""
    M = len(T["molecules"])
    rng = np.random.default_rng(seed)
    subsets = {"all molecules": np.arange(M), "molecules never seen in training": np.flatnonzero(T["molecule_never_seen"])}
    return {name: {"mols": mols, "draws": mols[rng.integers(0, len(mols), size=(n_draws, len(mols)))] if len(mols) else np.zeros((n_draws, 0), int)}
            for name, mols in subsets.items()}


def ratio(num, den, D, root=False):
    """num, den [..., M]: sums per molecule. Sum of num over the molecules D['mols'] divided by the sum of den
    (root=True: the square root of it), and the spread of the same over the drawings D['draws'].
    Returns (value, uncertainty, number of molecules with something in den), each [...]."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    use, draws = D["mols"], D["draws"]
    f = (lambda v: np.sqrt(np.maximum(v, 0.0))) if root else (lambda v: v)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = f(num[..., use].sum(-1) / den[..., use].sum(-1))
        d = f(num[..., draws].sum(-1) / den[..., draws].sum(-1))             # [..., n_draws]
    value = np.where(den[..., use].sum(-1) > 0, value, np.nan)
    ok = np.isfinite(d)
    n_ok = ok.sum(-1)
    mean = np.where(ok, d, 0.0).sum(-1) / np.maximum(n_ok, 1)
    var = (np.where(ok, d - mean[..., None], 0.0) ** 2).sum(-1) / np.maximum(n_ok - 1, 1)
    unc = np.where(n_ok > 10, np.sqrt(var), np.nan)                          # as sa.spread: more than 10 drawings with a value
    return value, unc, (den[..., use] > 0).sum(-1)


# ---------------------------------------------------------------- error against stretch
def per_molecule(v, mol, M):
    """v [N, bonds] -> its sum per molecule [M] (mol [bonds]: the molecule of each bond)."""
    return np.bincount(mol, weights=np.asarray(v, float).sum(0), minlength=M)


def stretch_table(x, e, mol, M, D):
    """x [N, bonds]: the stretch of the true bond at a moment (A); e [N, bonds]: the model's error at that moment (A).
    Values that are not numbers in either are left out. Returns the bins and the slope."""
    ok = np.isfinite(x) & np.isfinite(e)
    x0, e0 = np.where(ok, x, 0.0), np.where(ok, e, 0.0)
    edges = np.array(STRETCH_EDGES_A, float)
    which = np.digitize(x0, edges)                                           # 0 = below the first edge ... len(edges) = at or above the last
    rows = []
    for b in range(len(edges) + 1):
        m = ok & (which == b)
        cnt = per_molecule(m, mol, M)
        mean_e, mean_u, mols = ratio(per_molecule(np.where(m, e0, 0.0), mol, M), cnt, D)
        size_e, size_u, _ = ratio(per_molecule(np.where(m, e0 ** 2, 0.0), mol, M), cnt, D, root=True)
        mean_x, _, _ = ratio(per_molecule(np.where(m, x0, 0.0), mol, M), cnt, D)
        rows.append({"from_A": None if b == 0 else float(edges[b - 1]), "to_A": None if b == len(edges) else float(edges[b]), "stretch_A": float(mean_x),
                     "error_mean_A": float(mean_e), "error_mean_uncertainty_A": float(mean_u), "error_size_A": float(size_e), "error_size_uncertainty_A": float(size_u),
                     "values": int(cnt[D["mols"]].sum()), "molecules": int(mols)})
    n, sx, se = per_molecule(ok, mol, M), per_molecule(x0, mol, M), per_molecule(e0, mol, M)
    sxe, sxx, see = per_molecule(x0 * e0, mol, M), per_molecule(x0 * x0, mol, M), per_molecule(e0 * e0, mol, M)

    def three(idx):                                                          # idx [..., m]: molecules -> slope, swing of the model over the true swing, in step
        N, SX, SE, SXE, SXX, SEE = (a[idx].sum(-1) for a in (n, sx, se, sxe, sxx, see))
        with np.errstate(divide="ignore", invalid="ignore"):
            vx = SXX - SX * SX / N                                           # N x the spread^2 of the true stretch
            vm = (SXX + 2 * SXE + SEE) - (SX + SE) ** 2 / N                  # the same of the model's stretch (true stretch + error)
            cov = (SXX + SXE) - (SX + SE) * SX / N                           # N x how the two go together
            return (SXE - SX * SE / N) / vx, np.sqrt(np.maximum(vm, 0.0) / vx), cov / np.sqrt(np.maximum(vm, 0.0) * vx)
    total = int(n[D["mols"]].sum())
    value, swing, step_ = (float(v) for v in three(D["mols"])) if total > 2 else (np.nan, np.nan, np.nan)
    d_slope, d_swing, d_step = three(D["draws"]) if total > 2 else (np.array([np.nan]),) * 3
    size_all, size_all_u, _ = ratio(per_molecule(e0 ** 2, mol, M), n, D, root=True)
    return {"bins": rows, "slope_A_per_A": value, "slope_uncertainty": sa.spread(d_slope),
            "swing_of_model_over_true": swing, "swing_uncertainty": sa.spread(d_swing), "in_step": step_, "in_step_uncertainty": sa.spread(d_step),
            "error_size_A": float(size_all), "error_size_uncertainty_A": float(size_all_u), "values": total, "molecules": int((n[D["mols"]] > 0).sum())}


def stretch_inputs(run, T, err, one):
    """For one model: {name of the set of moments: (x, e, lengthening)}, each [N, bonds]. x: the stretch of the true
    bond at the moment the error is taken; e: the model's error; lengthening: the true bond is getting longer there.
    err, one: from sa.bond_errors."""
    per = int(round(run["step_fs"]))
    i0, B, k = T["i0"], len(T["kind"]), STRETCH_AFTER_STEPS
    idx1 = i0 + np.round(np.asarray(run["one_times_fs"], float)).astype(int) + per             # where a single step lands
    has_k = err.shape[1] > k
    idxk = i0 + np.round(np.asarray(run["start_times_fs"], float)).astype(int) + per * k       # where step k of a rollout lands
    x1 = np.full((len(idx1), B), np.nan); up1 = np.zeros((len(idx1), B), bool)
    xk = np.full((len(idxk), B), np.nan); upk = np.zeros((len(idxk), B), bool)
    for s in range(T["S"]):
        rows, X = T["rows"][s], T["X"][s]
        if X.shape[1] == 0:
            continue
        usual = X.mean(0)                                                    # the bond's usual length: its mean over the whole true path
        x1[:, rows] = X[idx1] - usual; up1[:, rows] = X[idx1 + 1] > X[idx1 - 1]
        if has_k:
            xk[:, rows] = X[idxk] - usual; upk[:, rows] = X[idxk + 1] > X[idxk - 1]
    sets = {"one step from a true state": (x1, np.asarray(one, float), up1)}
    if has_k:
        sets[f"after {k} steps of a rollout"] = (xk, np.asarray(err[:, k], float), upk)
    return sets


def stretch_of_model(run, T, Ds, err, one):
    M = len(T["molecules"])
    out = {name: {} for name in Ds}
    for set_name, (x, e, up) in stretch_inputs(run, T, err, one).items():
        for name, D in Ds.items():
            if len(D["mols"]) < 3:
                continue
            res = {}
            for kind in KINDS:
                sel = (T["kind"] == kind)[None, :]
                ek = np.where(sel, e, np.nan)
                res[kind] = {"bonds": int(((T["kind"] == kind) & np.isin(T["mol"], D["mols"])).sum()),
                             "all moments": stretch_table(x, ek, T["mol"], M, D),
                             "the true bond is getting longer": stretch_table(x, np.where(up, ek, np.nan), T["mol"], M, D),
                             "the true bond is getting shorter": stretch_table(x, np.where(~up, ek, np.nan), T["mol"], M, D)}
            out[name][set_name] = res
    return out


# ---------------------------------------------------------------- error by type of bond, and the first bond to break
def late_step(step_fs, K1):
    """The whole number of steps closest to LATE_FS, or None if the rollout has no such step."""
    k = int(round(LATE_FS / step_fs))
    return k if 1 <= k < K1 else None


def by_type_of_model(run, T, Ds, err, one):
    """Per type of bond (name with neighbours): the typical error after one step, after STRETCH_AFTER_STEPS steps
    and at about LATE_FS, over the molecules of each set."""
    M = len(T["molecules"])
    K1 = err.shape[1]
    k10 = STRETCH_AFTER_STEPS if K1 > STRETCH_AFTER_STEPS else None
    kl = late_step(run["step_fs"], K1)
    sets = {"one_step": one, "after_10_steps": None if k10 is None else err[:, k10], "at_about_180_fs": None if kl is None else err[:, kl]}
    out, pair = {}, {}
    for name, D in Ds.items():
        if len(D["mols"]) < 3:
            continue
        res, kept = {}, {}
        for typ in sorted(set(T["name"].tolist())):
            sel = T["name"] == typ
            here = sel & np.isin(T["mol"], D["mols"])
            if not here.any():
                continue
            cyc = T["cycle"][here & T["usable"]]
            row = {"kind": str(T["kind"][sel][0]), "bonds": int(here.sum()), "molecules": int(len(np.unique(T["mol"][here]))),
                   "usable_bonds": int(len(cyc)), "cycle_time_fs_median": float(np.median(cyc)) if len(cyc) else None}
            for key, y in sets.items():
                if y is None:
                    row[key] = None
                    continue
                ss, cnt = sa.mol_sums(y, sel, T["mol"], M)
                value, d, total, mols = sa.typical(ss, cnt, D)
                row[key] = {"error_A": value, "uncertainty_A": sa.spread(d), "values": total, "molecules": mols}
                kept[(typ, key)] = (value, np.asarray(d, float))
            res[typ] = row
        out[name] = res
        first, second = TYPE_PAIR
        pair[name] = {}
        for key in sets:                                                     # the two types from the same drawings of molecules
            if (first, key) in kept and (second, key) in kept:
                (v1, d1), (v2, d2) = kept[(first, key)], kept[(second, key)]
                pair[name][key] = {"difference_A": float(v1 - v2), "uncertainty_A": sa.spread(d1 - d2)}
            else:
                pair[name][key] = None
    return {"read_at_fs": None if kl is None else float(kl * run["step_fs"]), "by_molecules": out,
            "difference_of_two_types": {"what": f"typical error of {TYPE_PAIR[0]} minus that of {TYPE_PAIR[1]} (A); uncertainty with the molecules drawn together for both", "by_molecules": pair}}


def rank_correlation(a, b):
    """Spearman's rank correlation of two lists of numbers (equal values share the mean of their ranks). None with fewer than 4 pairs or when one list does not vary."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) < 4:
        return None

    def ranks(v):
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v)); r[order] = np.arange(len(v), dtype=float)
        for val in np.unique(v):
            same = v == val
            r[same] = r[same].mean()
        return r
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def rare_against_hard(models, of_1000, least_molecules):
    """Per model, over all molecules: across the types of bond with values from at least least_molecules molecules,
    the rank correlation between how common the type is in training (a type that does not occur in the training
    count: 0) and its typical error. Below zero: the rarer types are the harder ones. Says nothing about why.
    Fewer than 4 such types: no number."""
    out = {}
    for label, m in models.items():
        types = m["error_by_type_of_bond"]["by_molecules"].get("all molecules", {})
        row = {}
        for key in ("one_step", "after_10_steps", "at_about_180_fs"):
            pairs = [(float(of_1000.get(t, 0.0)), r[key]["error_A"]) for t, r in types.items()
                     if r.get(key) and r[key]["molecules"] >= least_molecules and r[key]["error_A"] is not None and np.isfinite(r[key]["error_A"])]
            row[key] = {"rank_correlation": rank_correlation([x for x, _ in pairs], [y for _, y in pairs]), "types": len(pairs)}
        out[label] = row
    return out


def first_to_break(run, T, intact):
    """For every rollout that is not intact at its end: the first step that is not intact and the bond that is
    furthest from its true length there. intact [A, K + 1, S] from sa.bond_errors."""
    RQ = run["roll_q0"][:, None] + run["roll_dq"].astype(np.float64)
    A, K1, S = RQ.shape[:3]
    per = int(round(run["step_fs"])); i0 = T["i0"]
    events, by_kind, by_type, not_numbers = [], {}, {}, 0
    for s in range(S):
        rows, bonds, n = T["rows"][s], T["bonds"][s], T["n"][s]
        if len(bonds) == 0:
            continue
        for a, ts in enumerate(run["start_times_fs"]):
            if intact[a, -1, s]:
                continue
            k = int(np.argmin(intact[a, :, s]))                              # the first step that is not intact
            q = RQ[a, k, s, :n]
            ev = {"start": int(s), "start_time_fs": float(ts), "step": k, "time_fs": float(k * run["step_fs"]), "molecule": str(T["molecules"][int(T["mol"][rows][0])])}
            if not np.isfinite(q).all():
                not_numbers += 1
                ev["what"] = "the state stopped being a number"
            else:
                e = vb.values(q, bonds, []) - T["X"][s][i0 + int(round(float(ts))) + per * k]
                b = int(np.argmax(np.abs(e)))
                typ, kind = str(T["name"][rows][b]), str(T["kind"][rows][b])
                ev.update({"what": "a bond is more than 0.5 A from its true length", "bond_type": typ, "kind": kind, "error_A": float(e[b]),
                           "bonds_beyond_the_limit": int((np.abs(e) > sa.BROKEN_A).sum())})
                by_kind[kind] = by_kind.get(kind, 0) + 1
                by_type[typ] = by_type.get(typ, 0) + 1
            events.append(ev)
    with_bonds = int(sum(1 for s in range(S) if len(T["bonds"][s])) * A)
    return {"rollouts": with_bonds, "rollouts_not_intact_at_the_end": len(events), "of_which_the_state_stopped_being_a_number": not_numbers,
            "first_bond_by_kind": by_kind, "first_bond_by_type": by_type, "events": events}


def count_bond_types(xyz, log=print, max_frames=0):
    """How often each type of bond occurs in the frames of an extended-xyz file. A pair of atoms is a bond by the rule
    of eval/vibrations.find_bonds (distance below BOND_FACTOR x the sum of the two radii), applied to one frame; in
    a periodic box the distance of a pair is that to the nearest copy, pair by pair, so neither a molecule written
    across the edge of its box nor one longer than half its box is cut. Named by
    eval/vib_cycle_times.names_with_neighbours. From single frames: a bond that is stretched beyond the rule's
    distance in a frame is missed in that frame; atoms left without any bond are counted as a check."""
    import ase.io
    from ase.geometry import get_distances
    counts, frames, lonely_atoms, lonely_frames, t0 = {}, 0, 0, 0, time.time()
    for atoms in ase.io.iread(xyz, index=":", format="extxyz"):
        zn = np.asarray(atoms.numbers)
        unknown = sorted(set(zn.tolist()) - set(vb.RADIUS))
        if unknown:
            raise ValueError(f"frame {frames} of {xyz} holds elements without a radius in eval/vibrations.py: {unknown}")
        pos = np.asarray(atoms.positions, float)
        if atoms.pbc.any() and abs(atoms.cell.volume) > 0:
            d = get_distances(pos, cell=atoms.cell, pbc=atoms.pbc)[1]
        else:
            d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        r = np.array([vb.RADIUS[int(v)] for v in zn])
        i, j = np.triu_indices(len(zn), 1)
        keep = d[i, j] < vb.BOND_FACTOR * (r[i] + r[j])
        bonds = np.stack([i[keep], j[keep]], 1)
        for nm in ct.names_with_neighbours(zn, bonds, np.zeros((0, 3), int)):
            counts[nm] = counts.get(nm, 0) + 1
        alone = int((np.bincount(bonds.reshape(-1), minlength=len(zn)) == 0).sum())
        lonely_atoms += alone; lonely_frames += alone > 0
        frames += 1
        if frames % 20000 == 0:
            log(f"  training frames: {frames}, {time.time() - t0:.0f} s", flush=True)
        if max_frames and frames >= max_frames:
            break
    total = sum(counts.values())
    log(f"  bond types of {frames} frames of {xyz}: {total} bonds of {len(counts)} types; {lonely_frames} frames hold an atom without any bond ({lonely_atoms} atoms), {time.time() - t0:.0f} s", flush=True)
    return {"file": xyz, "frames": frames, "bonds": total, "frames_with_an_atom_without_a_bond": int(lonely_frames), "atoms_without_a_bond": int(lonely_atoms),
            "count": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
            "of_1000_bonds": {k: 1000.0 * v / total for k, v in sorted(counts.items(), key=lambda kv: -kv[1])} if total else {}}


# ---------------------------------------------------------------- energy
def potential_energies(exact, starts, which, Q, known, log=print, what=""):
    """which [N]: the start of each state; Q: list of positions [n, 3] per state. Returns the potential energy (eV)
    of every state. known: a dict that carries energies from one call to the next: the potential energy depends
    only on the atoms, the box and the positions, so a state with exactly the same three is not sent twice."""
    t0 = time.time()
    tag = {}
    keys, fresh = [], {}
    for s, q in zip(which, Q):
        s = int(s)
        if s not in tag:
            tag[s] = np.asarray(starts[s]["numbers"]).tobytes() + np.asarray(starts[s]["cell"], float).tobytes()
        q = np.ascontiguousarray(q, dtype=np.float64)
        assert np.isfinite(q).all(), "a state that is not a number was about to be sent to the workers"
        key = (tag[s], q.tobytes())
        keys.append(key)
        if key not in known and key not in fresh:
            fresh[key] = (starts[s], q, np.zeros_like(q))                    # 0 steps are taken: the momenta are not used
    items = list(fresh.items())
    for i in range(0, len(items), BATCH):
        part = items[i:i + BATCH]
        exact([st for _, st in part], 0)
        got = [float(e) for e in exact.last_energies]
        assert len(got) == len(part), "the workers returned a different number of energies than states sent"
        known.update(zip([k for k, _ in part], got))
        log(f"  {what}: {min(i + BATCH, len(items))}/{len(items)} new states evaluated, {time.time() - t0:.0f} s", flush=True)
    return np.array([known[k] for k in keys], float)


def read_steps(step_fs, K1):
    """The steps of a rollout whose states are read: every step, or for a step shorter than READ_EVERY_FS as many
    steps apart as make READ_EVERY_FS."""
    every = max(1, int(np.ceil(READ_EVERY_FS / step_fs - 1e-9)))
    return every, np.arange(0, K1, every)


def start_states(z):
    """Per start: its atoms, their masses (ASE's standard ones) and its box, as the workers take them; and the arrays the kinetic energy needs."""
    numbers = z["numbers"]
    S, nmax = numbers.shape
    present = numbers > 0
    n_atoms = present.sum(1)
    mass = np.ones((S, nmax))
    for zn, mm in MASS.items():
        mass[numbers == zn] = mm
    assert set(np.unique(numbers[present]).tolist()) <= set(MASS), "an element without a mass"
    assert all(present[s, :n_atoms[s]].all() for s in range(S)), "the atoms of a start are not stored first, before its empty places"
    starts = [{"numbers": numbers[s, :n_atoms[s]], "masses": mass[s, :n_atoms[s]], "cell": np.asarray(z["cells"][s], float)} for s in range(S)]
    return starts, present, n_atoms, mass


def truth_energy(z, T, runs, exact, known, log=print):
    """The check on the true path. For every start and start time: the true total energy at every time that any
    model is read, minus its value at the rollout's start. Returns (start_ok [S], checks dict)."""
    starts, present, n_atoms, mass = start_states(z)
    S = len(starts)
    first = runs[0]
    t_start = np.round(np.asarray(first["start_times_fs"], float)).astype(int)
    offs = set()
    for r in runs:
        per = int(round(float(r["step_fs"])))
        _, ks = read_steps(float(r["step_fs"]), int(r["roll_dq"].shape[1]))
        offs |= set((per * ks).tolist())
    offs = np.array(sorted(offs), int)
    assert offs[0] == 0
    idx = T["i0"] + t_start[:, None] + offs[None, :]                         # [A, J]
    assert idx.max() < z["q"].shape[0], "the true path is shorter than the rollouts"
    tq, tp = z["q"][idx], z["p"][idx]
    here = present[None, None, :, :, None]
    assert np.isfinite(np.where(here, tq, 0.0)).all() and np.isfinite(np.where(here, tp, 0.0)).all(), "the true path has values that are not numbers"
    A, J = idx.shape
    flat = [(a, j, s) for a in range(A) for j in range(J) for s in range(S)]
    v = potential_energies(exact, starts, [s for _, _, s in flat], [tq[a, j, s, :n_atoms[s]] for a, j, s in flat], known, log, "true states").reshape(A, J, S)
    if not np.isfinite(v).all():
        raise RuntimeError(f"the potential gave no number for {int((~np.isfinite(v)).sum())} true states (starts {np.flatnonzero((~np.isfinite(v)).any((0, 1))).tolist()}): nothing can be read")
    k = ((np.where(here, tp, 0.0) ** 2).sum(-1) / (2 * mass)).sum(-1)
    unit = 1.5 * KB * n_atoms
    change = (k + v - (k + v)[:, :1]) / unit                                 # [A, J, S] kelvin per atom
    largest = np.abs(change).max((0, 1))                                     # [S]
    in_a_molecule = T["start_mol"] >= 0                                      # a start without a bond is in no molecule
    left_out = np.flatnonzero(largest >= TRUTH_START_LIMIT_K)
    start_ok = (largest < TRUTH_START_LIMIT_K) & in_a_molecule
    if start_ok.any():
        pooled = (change * unit)[:, :, start_ok].sum((0, 2)) / (A * unit[start_ok].sum())
        pooled_largest = float(np.abs(pooled).max())
    else:
        pooled, pooled_largest = np.full(J, np.nan), float("nan")
    ok = bool(len(left_out) <= TRUTH_MAY_FAIL and np.isfinite(pooled_largest) and pooled_largest < TRUTH_POOLED_LIMIT_K)
    checks = {"truth_keeps_its_total_energy": ok,
              "starts_left_out_because_their_true_path_changes_its_energy": [int(s) for s in left_out],
              "truth_pooled_largest_change_K": pooled_largest,
              "truth_pooled_change_K": {"time_fs": offs.astype(float).tolist(), "value": pooled.tolist()},
              "truth_largest_change_of_a_start_K": float(largest.max()), "truth_typical_largest_change_of_a_start_K": float(np.median(largest)),
              "starts_changing_by_half_a_kelvin_or_more": int((largest >= 0.5).sum()), "starts_changing_by_one_kelvin_or_more": int((largest >= 1.0).sum()),
              "starts": int(S), "true_states_read": int(A * J * S)}
    log(f"check on the true path ({A * J * S} states, {J} times per start time): a start's total energy changes by at most {largest.max():.2f} K per atom (typical start {np.median(largest):.2f} K; "
        f"{int((largest >= 0.5).sum())} of {S} starts by 0.5 K or more, {int((largest >= 1.0).sum())} by 1 K or more); {len(left_out)} starts change by {TRUTH_START_LIMIT_K:g} K or more and are left out "
        f"(at most {TRUTH_MAY_FAIL} may); pooled over the starts used the largest change is {pooled_largest:.3f} K (limit {TRUTH_POOLED_LIMIT_K} K)  {'PASS' if ok else 'FAIL'}", flush=True)
    return start_ok, checks


def energy_of_run(run, z, T, exact, known, Ds, start_ok, log=print):
    """One model, over the starts of start_ok (from truth_energy). Returns (label, result dict)."""
    from eval.steps_run_organic import read_rollouts
    starts, present, n_atoms, mass = start_states(z)
    S = len(starts)
    _, intact_all, _, _ = sa.bond_errors(run, z, T)
    RQ, RP = read_rollouts(run)
    A, K1 = RQ.shape[:2]
    assert RQ.shape[2] == S
    step = float(run["step_fs"]); per = int(round(step)); i0 = T["i0"]
    every, ks = read_steps(step, K1)
    J = len(ks)
    t_start = np.round(np.asarray(run["start_times_fs"], float)).astype(int)
    idx = i0 + t_start[:, None] + per * ks[None, :]                          # [A, J] rows of the true path
    tq, tp = z["q"][idx], z["p"][idx]                                        # [A, J, S, nmax, 3]
    mq, mp = RQ[:, ks], RP[:, ks]
    here = present[None, None, :, :, None]
    numbers_all = np.isfinite(np.where(here, mq, 0.0)).all((-1, -2)) & np.isfinite(np.where(here, mp, 0.0)).all((-1, -2))     # [A, J, S]
    q_start = z["q"][i0 + t_start][:, None]                                  # [A, 1, S, nmax, 3] where every atom started
    moved = np.sqrt((np.where(here, np.nan_to_num(mq, posinf=np.inf, neginf=-np.inf) - q_start, 0.0) ** 2).sum(-1))      # [A, J, S, nmax] how far every atom is from where it started
    near = (moved <= FAR_A).all(-1)
    fin = numbers_all & near                                                 # the states whose energy is asked for
    assert np.isfinite(np.where(here, tq, 0.0)).all() and np.isfinite(np.where(here, tp, 0.0)).all(), "the true path has values that are not numbers"
    unit = 1.5 * KB * n_atoms                                                # [S] eV per molecule -> kelvin per atom

    def kinetic(p):
        return ((np.where(here, np.nan_to_num(p), 0.0) ** 2).sum(-1) / (2 * mass)).sum(-1)      # [A, J, S]

    label = f"{step:g} fs" + (", predicts the change of momentum" if run["model"].get("predicts_the_change_of_momentum") else "")
    flat = [(a, j, s) for a in range(A) for j in range(J) for s in range(S)]
    vt = potential_energies(exact, starts, [s for _, _, s in flat], [tq[a, j, s, :n_atoms[s]] for a, j, s in flat], known, log, f"{label}, true states").reshape(A, J, S)
    live = [(a, j, s) for a, j, s in flat if fin[a, j, s]]
    vm = np.full((A, J, S), np.nan)
    got = potential_energies(exact, starts, [s for _, _, s in live], [mq[a, j, s, :n_atoms[s]] for a, j, s in live], known, log, f"{label}, the model's states")
    for (a, j, s), v in zip(live, got):
        vm[a, j, s] = v
    kt, km = kinetic(tp), np.where(fin, kinetic(mp), np.nan)
    assert np.isfinite(vt).all(), "no energy for a state of the true path"
    total_t = kt + vt
    start_ok = np.asarray(start_ok, bool) & (T["start_mol"] >= 0)            # a start without a bond is in no molecule
    d = {"total": (km + vm) - (kt + vt), "kinetic": km - kt, "potential": vm - vt}
    has = fin & np.isfinite(vm) & start_ok[None, None, :]
    masks = {"rollouts intact at that step": has & intact_all[:, ks], "all rollouts that are numbers": has}
    M = len(T["molecules"])
    member = np.zeros((M, S))
    member[T["start_mol"][T["start_mol"] >= 0], np.flatnonzero(T["start_mol"] >= 0)] = 1.0

    def per_mol(v):                                                          # [A, J, S] -> [J, M]
        return v.sum(0) @ member.T

    res = {"step_fs": step, "read_every_steps": int(every), "time_fs": (ks * step).tolist(), "rollouts": int(A * start_ok.sum()),
           "states_without_an_energy": {"not a number": int((~numbers_all)[:, :, start_ok].sum()), f"an atom further than {FAR_A:g} A from where it started": int((numbers_all & ~near)[:, :, start_ok].sum()),
                                        "the potential gave no number": int((fin & ~np.isfinite(vm))[:, :, start_ok].sum())},
           "true_temperature_at_the_start_K": float(kt[:, 0][:, start_ok].sum() / (unit[start_ok].sum() * A)), "by_molecules": {}}
    for name, D in Ds.items():
        if len(D["mols"]) < 3:
            res["by_molecules"][name] = {"note": "fewer than three such molecules; nothing computed"}
            continue
        of = np.isin(T["start_mol"], D["mols"])
        every_rollout = np.broadcast_to(start_ok[None, None, :], (A, J, S))
        tv, tu, _ = ratio(per_mol(np.where(every_rollout, total_t - total_t[:, :1], 0.0)), per_mol(np.where(every_rollout, unit[None, None, :], 0.0)), D)
        block = {"truth_total_minus_its_start_K": {"value": tv.tolist(), "uncertainty": tu.tolist()}}
        for mname, m in masks.items():
            den = per_mol(np.where(m, unit[None, None, :], 0.0))
            cnt = per_mol(m.astype(float))
            one = {"rollouts": m[:, :, of].sum((0, 2)).astype(int).tolist()}
            for part, v in d.items():
                value, unc, mols = ratio(per_mol(np.where(m, v, 0.0)), den, D)
                one[f"{part}_minus_truth_K"] = {"value": value.tolist(), "uncertainty": unc.tolist()}
            size, size_u, mols = ratio(per_mol(np.where(m, (d["total"] / unit[None, None, :]) ** 2, 0.0)), cnt, D, root=True)
            one["size_of_a_rollouts_total_minus_truth_K"] = {"value": size.tolist(), "uncertainty": size_u.tolist()}
            # beside the pooled mean, two numbers that a few wild rollouts cannot carry or hide: the median over the rollouts, and the largest single rollout
            med, med_u, big = np.full(J, np.nan), np.full(J, np.nan), np.full(J, np.nan)
            in_set = np.zeros(M); in_set[D["mols"]] = 1.0
            times_drawn = np.stack([np.bincount(dr, minlength=M) for dr in D["draws"]]).astype(float) if len(D["draws"]) else np.zeros((0, M))
            mol_of = np.where(T["start_mol"] >= 0, T["start_mol"], 0)
            for j in range(J):
                use = (m[:, j, :] & (T["start_mol"] >= 0)[None, :]).ravel()
                vals = np.where(use, (d["total"][:, j, :] / unit[None, :]).ravel(), 0.0)
                mol_r = np.broadcast_to(mol_of[None, :], (A, S)).ravel()
                w_value = in_set[mol_r] * use
                med[j] = weighted_median(vals, w_value)
                med_u[j] = sa.spread(weighted_median(vals, times_drawn[:, mol_r] * use[None, :]))
                if w_value.sum() > 0:
                    big[j] = np.abs(vals[w_value > 0]).max()
            one["median_over_rollouts_total_minus_truth_K"] = {"value": med.tolist(), "uncertainty": med_u.tolist()}
            one["largest_single_rollout_K"] = big.tolist()
            one["molecules"] = np.asarray(mols).astype(int).tolist()
            block[mname] = one
        res["by_molecules"][name] = block
    m = masks["rollouts intact at that step"]
    sums = {"time_fs": ks * step, "den": per_mol(np.where(m, unit[None, None, :], 0.0)), "rollouts_intact": m.sum((0, 2)), "rollouts": int(A * start_ok.sum())}
    for part, v in d.items():
        sums[part] = per_mol(np.where(m, v, 0.0))                            # [J, M] per molecule, rollouts intact at that step: for comparisons between models
    return label, res, sums


def weighted_median(values, weights):
    """values [R]; weights [..., R], whole numbers of times each value counts (0: not at all). The median of the values
    counted that often (with an even count: the mean of the two middle ones, as numpy's median) -> [...]; not a
    number where nothing counts."""
    values = np.asarray(values, float)
    order = np.argsort(values, kind="stable")
    vs = values[order]
    cw = np.cumsum(np.asarray(weights, float)[..., order], -1)
    W = cw[..., -1:]
    lower = (cw >= 0.5 * W).argmax(-1)
    upper = (cw > 0.5 * W).argmax(-1)
    return np.where(W[..., 0] > 0, 0.5 * (vs[lower] + vs[upper]), np.nan)


def at_time(sm, part, t, idx):
    """The pooled value (K per atom) of one model's part ("total", "kinetic" or "potential", minus truth; rollouts
    intact at that step) at time t for the molecules idx [..., m]: at the model's state at t if it has one, otherwise
    on the straight line between its two states on either side. Returns (value [...], the times of the states used);
    (None, []) if t is outside the model's rollout."""
    tt = np.asarray(sm["time_fs"], float)
    if t < tt[0] - 1e-9 or t > tt[-1] + 1e-9:
        return None, []

    def r(j):
        with np.errstate(divide="ignore", invalid="ignore"):
            return sm[part][j][idx].sum(-1) / sm["den"][j][idx].sum(-1)
    j1 = int(np.searchsorted(tt, t - 1e-9))                                  # the first state at or after t
    if abs(tt[j1] - t) < 1e-9:
        return r(j1), [float(tt[j1])]
    j0 = j1 - 1
    w = (t - tt[j0]) / (tt[j1] - tt[j0])
    return (1.0 - w) * r(j0) + w * r(j1), [float(tt[j0]), float(tt[j1])]


def compared_at(sums, Ds, t=AT_FS):
    """The models side by side at one time (AT_FS): every model's total, kinetic and potential energy minus truth
    there; the differences of COMPARE; and the trend of the total with the step over the models of TREND_STEPS.
    Every uncertainty is taken with the molecules drawn together for all models that enter the number."""
    per_model = {}
    for lb, sm in sums.items():
        _, used = at_time(sm, "total", t, np.arange(sm["den"].shape[1]))
        if not used:
            per_model[lb] = {"reading": "no reading", "why": f"the rollout does not reach {t:g} fs"}
            continue
        js = [int(np.argmin(np.abs(np.asarray(sm["time_fs"], float) - u))) for u in used]
        blk = {"from_states_at_fs": used, "share_of_rollouts_intact": float(min(sm["rollouts_intact"][j] for j in js) / max(sm["rollouts"], 1)), "by_molecules": {}}
        for name, D in Ds.items():
            if len(D["mols"]) < 3:
                continue
            blk["by_molecules"][name] = {}
            for part in ("total", "kinetic", "potential"):
                v, _ = at_time(sm, part, t, D["mols"]); dv, _ = at_time(sm, part, t, D["draws"])
                blk["by_molecules"][name][f"{part}_minus_truth_K"] = {"value": float(v), "uncertainty": sa.spread(dv)}
        per_model[lb] = blk
    differences = []
    for first, second in COMPARE:
        row = {"first": first, "second": second, "what": f"total energy minus truth at {t:g} fs of the {first} model minus that of the {second} model (K per atom); below zero: the first has lost more or gained less"}
        if first not in sums or second not in sums or "reading" in per_model[first] or "reading" in per_model[second]:
            row.update({"reading": "no reading", "why": "one of the two models is not among the runs or does not reach that time"})
        else:
            row["by_molecules"] = {}
            for name, D in Ds.items():
                if len(D["mols"]) < 3:
                    continue
                v = at_time(sums[first], "total", t, D["mols"])[0] - at_time(sums[second], "total", t, D["mols"])[0]
                dv = at_time(sums[first], "total", t, D["draws"])[0] - at_time(sums[second], "total", t, D["draws"])[0]
                row["by_molecules"][name] = {"value_K": float(v), "uncertainty_K": sa.spread(dv)}
        differences.append(row)
    lo, hi = TREND_STEPS
    labels = sorted((lb for lb in sums if "change" not in lb and lo <= float(lb.split()[0]) <= hi and "reading" not in per_model[lb]), key=lambda lb: float(lb.split()[0]))
    trend = {"what": f"the straight line (least squares) through total energy minus truth at {t:g} fs against the step length, over the models that predict the momentum with steps from {lo:g} to {hi:g} fs: "
                     "its slope (K per atom per fs of step; below zero: a longer step has lost more), the change along the line from the shortest to the longest of these steps, and the mean of the models' values",
             "models": labels}
    if len(labels) < 4:
        trend.update({"reading": "no reading", "why": "fewer than four such models"})
    else:
        x = np.array([float(lb.split()[0]) for lb in labels]); xc = x - x.mean()
        trend["by_molecules"] = {}
        for name, D in Ds.items():
            if len(D["mols"]) < 3:
                continue
            v = np.array([at_time(sums[lb], "total", t, D["mols"])[0] for lb in labels])                  # [models]
            dv = np.stack([at_time(sums[lb], "total", t, D["draws"])[0] for lb in labels])                # [models, drawings]
            slope, d_slope = float((xc * v).sum() / (xc ** 2).sum()), (xc[:, None] * dv).sum(0) / (xc ** 2).sum()
            trend["by_molecules"][name] = {"slope_K_per_fs": slope, "slope_uncertainty": sa.spread(d_slope),
                                           "change_over_the_range_K": slope * float(x.max() - x.min()), "change_over_the_range_uncertainty_K": sa.spread(d_slope) * float(x.max() - x.min()),
                                           "mean_of_the_models_K": float(v.mean()), "mean_uncertainty_K": sa.spread(dv.mean(0)),
                                           "largest_loss_K": float(v.min()), "smallest_loss_K": float(v.max())}
    return {"time_fs": float(t), "models": per_model, "differences": differences, "trend_with_the_step": trend}


def in_line_energy(sums, Ds):
    """The question of R15 asked of the energy: does the model whose step is in line with C-H (12 fs) lose or gain
    more than the two models beside it that are in line with nothing (9 and 15 fs)? At 180 fs, where all three have
    a state: the 12 fs model's total minus truth, minus the mean of the other two's; rollouts intact at that step.
    The uncertainty is taken over the same drawings of molecules for the three models together."""
    step, left, right, t = IN_LINE_ENERGY
    labels = [f"{v:g} fs" for v in (step, left, right)]
    what = (f"total energy minus truth of the {labels[0]} model at {t:g} fs, minus the mean of the same for the {labels[1]} and {labels[2]} models (K per atom); "
            "rollouts intact at that step; above zero: the model in line with C-H has gained more or lost less than its neighbours")
    if not all(lb in sums for lb in labels):
        return {"what": what, "reading": "no reading", "why": "one of the three models is not among the runs"}
    js = []
    for lb in labels:
        tt = np.asarray(sums[lb]["time_fs"], float)
        j = int(np.argmin(np.abs(tt - t)))
        if abs(tt[j] - t) > 1e-6:
            return {"what": what, "reading": "no reading", "why": f"the {lb} model has no state at {t:g} fs"}
        js.append(j)

    def stat(idx):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = [sums[lb]["total"][j][idx].sum(-1) / sums[lb]["den"][j][idx].sum(-1) for lb, j in zip(labels, js)]
        return r[0] - 0.5 * (r[1] + r[2]), r
    out = {}
    for name, D in Ds.items():
        if len(D["mols"]) < 3:
            continue
        v, parts = stat(D["mols"])
        dv, _ = stat(D["draws"])
        out[name] = {"value_K": float(v), "uncertainty_K": sa.spread(dv), "totals_K": {lb: float(pv) for lb, pv in zip(labels, parts)}}
    return {"what": what, "time_fs": float(t), "by_molecules": out}


def energy_analysis(z, runs, exact, workers=1, n_draws=1000, seed=0, log=print):
    first = runs[0]
    for r in runs:
        assert list(r["start_times_fs"]) == list(first["start_times_fs"]) and int(r["starts"]) == int(first["starts"]), f"{r['path']} was not made with the start times and starts of {first['path']}"
    steps = sorted({r["step_fs"] for r in runs} | {11.0, 12.0})
    T = sa.prepare_truth(z, steps, first["start_times_fs"], workers, log)
    Ds = subsets_and_draws(T, n_draws, seed)
    known, models, sums = {}, {}, {}
    start_ok, checks = truth_energy(z, T, runs, exact, known, log)
    out = {"tested_on": "R04's 126 starts: 63 states of 21 molecules the models were trained on and 63 states of 21 molecules they never saw; true paths from exact PET-MAD dynamics; "
                        f"the rollouts R15 stored, from the true states at {list(first['start_times_fs'])} fs after each start",
           "unit": "energy per atom divided by 1.5 kB (kelvin), pooled over the atoms of the rollouts used; minus the true state at the same time",
           "uncertainty": f"spread over {n_draws} drawings of the molecules with replacement (seed {seed})",
           "which_reading_counts": "rollouts intact at that step, over all molecules; the molecules never seen in training and all rollouts that are numbers are given beside it; "
                                   "beside the pooled mean, the median over the rollouts and the largest single rollout",
           "limits": {"intact_A": sa.BROKEN_A, "read_every_fs": READ_EVERY_FS, "a_start_is_left_out_from_K": TRUTH_START_LIMIT_K, "starts_that_may_be_left_out": TRUTH_MAY_FAIL,
                      "truth_pooled_change_below_K": TRUTH_POOLED_LIMIT_K, "not_sent_beyond_A": FAR_A, "compared_at_fs": AT_FS},
           "checks": checks,
           "run_checks": {os.path.basename(r["path"]): r["checks"].get("passed") for r in runs},
           "molecules": len(T["molecules"]), "molecules_never_seen_in_training": int(T["molecule_never_seen"].sum()), "models": models}
    if not checks["truth_keeps_its_total_energy"]:
        out["stopped"] = "the check on the true path failed: no state of any model was sent to the potential, and there is no result to read"
        log(out["stopped"], flush=True)
        return sa.clean(out)
    for r in sorted(runs, key=lambda r: (bool(r["model"].get("predicts_the_change_of_momentum")), r["step_fs"])):
        label, res, sums_r = energy_of_run(r, z, T, exact, known, Ds, start_ok, log)
        assert label not in models, "two runs of the same kind have the same step"
        models[label] = res
        sums[label] = sums_r
        k180 = int(np.argmin(np.abs(np.array(res["time_fs"]) - 180.0)))
        b = res["by_molecules"]["all molecules"]["rollouts intact at that step"]
        log(f"{label}: total energy minus truth at {res['time_fs'][k180]:g} fs {num(b['total_minus_truth_K']['value'][k180])} K per atom ({b['rollouts'][k180]} rollouts intact)", flush=True)
    out["step_in_line_against_its_neighbours"] = in_line_energy(sums, Ds)
    out["compared_at_one_time"] = compared_at(sums, Ds)
    out["per_molecule_sums"] = {"what": "for every model and time read, per molecule: the sum over its rollouts intact at that step of total, kinetic and potential energy minus truth (eV), and of 1.5 kB x atoms (eV per K). "
                                        "A pooled value in K per atom is a sum of the first over molecules divided by the same sum of the last; with these, any difference between models can be given an uncertainty "
                                        "with the molecules drawn together",
                                "molecules": [str(m) for m in T["molecules"]], "never_seen_in_training": [bool(v) for v in T["molecule_never_seen"]],
                                "models": {lb: {"time_fs": sm["time_fs"], "den": sm["den"], "total": sm["total"], "kinetic": sm["kinetic"], "potential": sm["potential"],
                                                "rollouts_intact": sm["rollouts_intact"], "rollouts": sm["rollouts"]} for lb, sm in sums.items()}}
    return sa.clean(out)


def bonds_analysis(z, runs, workers=1, n_draws=1000, seed=0, log=print, train_xyz=None, max_train_frames=0):
    first = runs[0]
    for r in runs:
        assert list(r["start_times_fs"]) == list(first["start_times_fs"]) and list(r["one_times_fs"]) == list(first["one_times_fs"]) and int(r["starts"]) == int(first["starts"]), \
            f"{r['path']} was not made with the start times, single-step times and starts of {first['path']}"
    steps = sorted({r["step_fs"] for r in runs} | {11.0, 12.0})
    train = count_bond_types(train_xyz, log, max_train_frames) if train_xyz else None       # first: a file that cannot be read stops the stage before anything else is computed
    T = sa.prepare_truth(z, steps, first["start_times_fs"], workers, log)
    Ds = subsets_and_draws(T, n_draws, seed)
    models = {}
    for r in sorted(runs, key=lambda r: (bool(r["model"].get("predicts_the_change_of_momentum")), r["step_fs"])):
        label = f"{r['step_fs']:g} fs" + (", predicts the change of momentum" if r["model"].get("predicts_the_change_of_momentum") else "")
        assert label not in models, "two runs of the same kind have the same step"
        err, intact, one, _ = sa.bond_errors(r, z, T)
        models[label] = {"step_fs": r["step_fs"], "error_against_stretch": stretch_of_model(r, T, Ds, err, one),
                         "error_by_type_of_bond": by_type_of_model(r, T, Ds, err, one), "first_bond_to_break": first_to_break(r, T, intact)}
        log(f"{label}: done; {models[label]['first_bond_to_break']['rollouts_not_intact_at_the_end']} rollouts not intact at the end", flush=True)
    both = [m for lb, m in models.items()]
    broke = {"rollouts": int(sum(m["first_bond_to_break"]["rollouts"] for m in both)),
             "rollouts_not_intact_at_the_end": int(sum(m["first_bond_to_break"]["rollouts_not_intact_at_the_end"] for m in both)),
             "of_which_the_state_stopped_being_a_number": int(sum(m["first_bond_to_break"]["of_which_the_state_stopped_being_a_number"] for m in both)),
             "first_bond_by_kind": {}, "first_bond_by_type": {},
             "share_of_all_bonds_by_kind": {k: float((T["kind"] == k).mean()) for k in KINDS},
             "note": "added over the models; the same start can come apart in several models and is then counted once for each"}
    for m in both:
        for key in ("first_bond_by_kind", "first_bond_by_type"):
            for k, v in m["first_bond_to_break"][key].items():
                broke[key][k] = broke[key].get(k, 0) + int(v)
    out = {"tested_on": "R04's 126 starts: 63 states of 21 molecules the models were trained on and 63 states of 21 molecules they never saw; true paths from exact PET-MAD dynamics; "
                        "the single steps and rollouts R15 stored",
           "stretch_is": "the true length of the bond at the moment the error is taken, minus the mean of its true length over the whole true path (A)",
           "error_is": "model bond length minus true bond length at the same moment (A); below zero: the model's bond is too short",
           "slope_is": "of the straight line through all values of error against stretch (least squares); 0: the error does not lean with the stretch; -1: the model's bond has nothing left to do with the true swing",
           "swing_of_model_over_true_is": "the spread of the model's stretch (true stretch + error) over the spread of the true stretch; below 1: the model's bond swings less than the true one",
           "in_step_is": "the correlation of the model's stretch with the true stretch over all values; slope + 1 = swing x in step",
           "types_are": "the two elements of a bond, each with its number of bonded neighbours (C4-H1: a hydrogen on a carbon with four neighbours)",
           "uncertainty": f"spread over {n_draws} drawings of the molecules with replacement (seed {seed})",
           "which_reading_counts": "all molecules; the molecules never seen in training are given beside it. A bin or a type is read only if at least "
                                   f"{sa.MIN_MOLECULES} molecules hold values in it",
           "limits": {"stretch_edges_A": list(STRETCH_EDGES_A), "after_steps": STRETCH_AFTER_STEPS, "late_fs": LATE_FS, "intact_A": sa.BROKEN_A, "least_molecules": sa.MIN_MOLECULES},
           "run_checks": {os.path.basename(r["path"]): r["checks"].get("passed") for r in runs},
           "bond_types_in_the_test_molecules": {t: int((T["name"] == t).sum()) for t in sorted(set(T["name"].tolist()))},
           "bond_types_in_the_training_frames": train,
           "first_bond_to_break_all_models": broke,
           "rare_types_against_hard_types": rare_against_hard(sa.clean(models), train["of_1000_bonds"], sa.MIN_MOLECULES) if train else None,
           "molecules": len(T["molecules"]), "molecules_never_seen_in_training": int(T["molecule_never_seen"].sum()), "models": models}
    return sa.clean(out)


# ---------------------------------------------------------------- what is printed
def num(v, fmt="+.2f"):
    return "none" if v is None else format(v, fmt)


def summary_energy(out):
    lines = [f"{out['molecules']} molecules, {out['molecules_never_seen_in_training']} never seen in training. Unit: {out['unit']}.",
             f"check, the true path keeps its total energy: pooled over the starts used it changes by at most {num(out['checks']['truth_pooled_largest_change_K'], '.3f')} K "
             f"(limit {out['limits']['truth_pooled_change_below_K']} K); a single start by at most {num(out['checks']['truth_largest_change_of_a_start_K'], '.2f')} K "
             f"(typical start {num(out['checks']['truth_typical_largest_change_of_a_start_K'], '.2f')} K); starts left out "
             f"{out['checks']['starts_left_out_because_their_true_path_changes_its_energy']}: {'PASS' if out['checks']['truth_keeps_its_total_energy'] else 'FAIL'}"]
    for name in ("all molecules", "molecules never seen in training"):
        lines.append(f"--- {name}, rollouts intact at that step (beside each: all rollouts that are numbers)")
        for label, m in out["models"].items():
            blk = m["by_molecules"].get(name, {})
            if "rollouts intact at that step" not in blk:
                continue
            t = np.array(m["time_fs"], float)
            parts = []
            for want in (60.0, 120.0, 180.0, 300.0):
                j = int(np.argmin(np.abs(t - want)))
                if abs(t[j] - want) > 16.0:
                    continue
                i, a = blk["rollouts intact at that step"], blk["all rollouts that are numbers"]
                parts.append(f"at {t[j]:g} fs total {num(i['total_minus_truth_K']['value'][j])} +- {num(i['total_minus_truth_K']['uncertainty'][j], '.2f')} K "
                             f"(kinetic {num(i['kinetic_minus_truth_K']['value'][j])}, potential {num(i['potential_minus_truth_K']['value'][j])}; {i['rollouts'][j]} rollouts; "
                             f"all rollouts: total {num(a['total_minus_truth_K']['value'][j])} K, {a['rollouts'][j]} rollouts)")
            lines.append(f"{label}: " + "; ".join(parts))
    if out.get("stopped"):
        lines.append(out["stopped"])
        return lines
    il = out.get("step_in_line_against_its_neighbours", {})
    lines.append(f"--- the step in line with C-H against its neighbours: {il.get('what')}")
    if il.get("reading") == "no reading":
        lines.append(f"no reading: {il.get('why')}")
    for name, b in il.get("by_molecules", {}).items():
        lines.append(f"{name}: {num(b['value_K'])} +- {num(b['uncertainty_K'], '.2f')} K (totals: " + ", ".join(f"{lb} {num(v)}" for lb, v in b["totals_K"].items()) + ")")
    c = out.get("compared_at_one_time", {})
    lines.append(f"--- all molecules, the models side by side at {num(c.get('time_fs'), 'g')} fs (rollouts intact at that step; a model without a state there: the straight line between its two states on either side): "
                 "total | kinetic | potential minus truth (K per atom) | share of rollouts intact | median over rollouts and largest single rollout at the state nearest to that time")
    for label, b in c.get("models", {}).items():
        if "reading" in b:
            lines.append(f"{label}: no reading: {b['why']}")
            continue
        a = b["by_molecules"]["all molecules"]
        m = out["models"][label]
        tt = np.array(m["time_fs"], float); j = int(np.argmin(np.abs(tt - c["time_fs"])))
        i = m["by_molecules"]["all molecules"]["rollouts intact at that step"]
        lines.append(f"{label}: " + " | ".join(f"{num(a[k + '_minus_truth_K']['value'])} +- {num(a[k + '_minus_truth_K']['uncertainty'], '.2f')}" for k in ("total", "kinetic", "potential"))
                     + f" | {b['share_of_rollouts_intact']:.3f} | at {tt[j]:g} fs median {num(i['median_over_rollouts_total_minus_truth_K']['value'][j])} +- "
                       f"{num(i['median_over_rollouts_total_minus_truth_K']['uncertainty'][j], '.2f')}, largest {num(i['largest_single_rollout_K'][j], '.1f')}")
    lines.append(f"--- differences between models at {num(c.get('time_fs'), 'g')} fs, the molecules drawn together (first minus second)")
    for row in c.get("differences", []):
        if "reading" in row:
            lines.append(f"{row['first']} minus {row['second']}: no reading: {row['why']}")
        else:
            lines.append(f"{row['first']} minus {row['second']}: " + "; ".join(f"{name} {num(b['value_K'])} +- {num(b['uncertainty_K'], '.2f')} K" for name, b in row["by_molecules"].items()))
    tr = c.get("trend_with_the_step", {})
    lines.append(f"--- the trend with the step over {tr.get('models')}")
    if "reading" in tr:
        lines.append(f"no reading: {tr['why']}")
    for name, b in tr.get("by_molecules", {}).items():
        lines.append(f"{name}: slope {num(b['slope_K_per_fs'], '+.3f')} +- {num(b['slope_uncertainty'], '.3f')} K per fs of step; from the shortest to the longest step {num(b['change_over_the_range_K'])} +- "
                     f"{num(b['change_over_the_range_uncertainty_K'], '.2f')} K; mean of the models {num(b['mean_of_the_models_K'])} +- {num(b['mean_uncertainty_K'], '.2f')} K "
                     f"(from {num(b['largest_loss_K'])} to {num(b['smallest_loss_K'])})")
    return lines


def summary_bonds(out):
    lines = [f"{out['molecules']} molecules, {out['molecules_never_seen_in_training']} never seen in training. Error (A) against stretch (A): slope (0: no lean; -1: nothing left of the true swing), "
             "then the swing of the model over the true swing (below 1: the model swings less) and how far the two are in step (1: exactly)."]
    for name in ("all molecules", "molecules never seen in training"):
        for set_name in ("one step from a true state", f"after {STRETCH_AFTER_STEPS} steps of a rollout"):
            lines.append(f"--- {name}, {set_name}: slope | swing | in step, by kind of bond")
            for label, m in out["models"].items():
                blk = m["error_against_stretch"].get(name, {}).get(set_name)
                if not blk:
                    continue
                lines.append(f"{label}: " + "; ".join(f"{kind} {num(blk[kind]['all moments']['slope_A_per_A'], '+.3f')} +- {num(blk[kind]['all moments']['slope_uncertainty'], '.3f')} | "
                                                       f"{num(blk[kind]['all moments']['swing_of_model_over_true'], '.3f')} +- {num(blk[kind]['all moments']['swing_uncertainty'], '.3f')} | "
                                                       f"{num(blk[kind]['all moments']['in_step'], '.3f')} +- {num(blk[kind]['all moments']['in_step_uncertainty'], '.3f')} "
                                                       f"({blk[kind]['all moments']['values']} values, {blk[kind]['all moments']['molecules']} molecules)" for kind in KINDS))
    train = (out.get("bond_types_in_the_training_frames") or {}).get("of_1000_bonds", {})
    for label, m in out["models"].items():
        types = m["error_by_type_of_bond"]["by_molecules"].get("all molecules", {})
        lines.append(f"--- all molecules, {label}: error by type of bond (types held by at least {out['limits']['least_molecules']} molecules), one step | after 10 steps | at about 180 fs | of 1000 training bonds")
        for typ, row in sorted(types.items(), key=lambda kv: -kv[1]["bonds"]):
            if row["molecules"] < out["limits"]["least_molecules"]:
                continue
            cell = lambda v: "none" if not v else f"{num(v['error_A'], '.4f')} +- {num(v['uncertainty_A'], '.4f')}"     # noqa: E731
            lines.append(f"    {typ} ({row['kind']}; {row['bonds']} bonds, {row['molecules']} molecules, cycle {num(row['cycle_time_fs_median'], '.1f')} fs): "
                         f"{cell(row['one_step'])} | {cell(row['after_10_steps'])} | {cell(row['at_about_180_fs'])} | {num(train.get(typ), '.1f')}")
    lines.append(f"--- all molecules: error of {TYPE_PAIR[0]} minus error of {TYPE_PAIR[1]} (A), the molecules drawn together: one step | after 10 steps | at about 180 fs")
    for label, m in out["models"].items():
        dd = m["error_by_type_of_bond"]["difference_of_two_types"]["by_molecules"].get("all molecules", {})
        lines.append(f"{label}: " + " | ".join("none" if not dd.get(key) else f"{num(dd[key]['difference_A'], '+.4f')} +- {num(dd[key]['uncertainty_A'], '.4f')}" for key in ("one_step", "after_10_steps", "at_about_180_fs")))
    rare = out.get("rare_types_against_hard_types")
    if rare:
        lines.append("--- rank correlation between how common a type of bond is in the training frames and its error (below zero: rarer types are harder), one step | after 10 steps | at about 180 fs")
        for label, r in rare.items():
            lines.append(f"{label}: " + " | ".join(f"{num(r[key]['rank_correlation'], '+.2f')} ({r[key]['types']} types)" for key in ("one_step", "after_10_steps", "at_about_180_fs")))
    lines.append("--- the first bond to break in the rollouts that are not intact at their end")
    for label, m in out["models"].items():
        f = m["first_bond_to_break"]
        lines.append(f"{label}: {f['rollouts_not_intact_at_the_end']} of {f['rollouts']} rollouts ({f['of_which_the_state_stopped_being_a_number']} stopped being a number); "
                     f"first bond by kind {f['first_bond_by_kind']}; by type {f['first_bond_by_type']}")
    f = out["first_bond_to_break_all_models"]
    lines.append(f"all models together: {f['rollouts_not_intact_at_the_end']} of {f['rollouts']} rollouts ({f['of_which_the_state_stopped_being_a_number']} stopped being a number); first bond by kind {f['first_bond_by_kind']}; "
                 "share of all bonds by kind " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in f["share_of_all_bonds_by_kind"].items()))
    return lines


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, choices=("bonds", "energy"))
    ap.add_argument("--truth", required=True)
    ap.add_argument("--runs", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1, help="processes for the cycle times of the true paths")
    ap.add_argument("--n_draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worker_python", default="/storage3/lauren/code/flashmd/.venv/bin/python", help="energy: the python of the PET-MAD workers")
    ap.add_argument("--worker_gpus", default="", help="energy: comma-separated graphics cards for the workers")
    ap.add_argument("--workers_per_gpu", type=int, default=3)
    ap.add_argument("--train_xyz", default="", help="bonds: the training frames whose bond types are counted (empty: not counted)")
    ap.add_argument("--max_train_frames", type=int, default=0, help="bonds: count only the first so many training frames (0: all)")
    ap.add_argument("--stub", action="store_true", help="energy: the workers' made-up potential in place of PET-MAD (tests of the bookkeeping only)")
    ap.add_argument("--ignore_checks", action="store_true", help="also take runs whose own checks failed")
    args = ap.parse_args()
    if os.path.exists(args.out):
        print(f"{args.out} exists; nothing is overwritten"); return 1
    with np.load(args.truth, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    tc = json.loads(str(z["checks"])) if "checks" in z else {}
    if not tc.get("agrees_with_r04") and not args.stub:
        print(f"{args.truth}: its own check against R04's true path did not pass (or was not made); nothing is analysed"); return 1
    runs = [sa.load_run(p) for p in args.runs]
    bad = [r["path"] for r in runs if not r["checks"].get("passed")]
    if bad and not args.ignore_checks:
        print(f"these runs did not pass their own checks and nothing is analysed: {bad}"); return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.what == "bonds":
        if args.train_xyz and not os.path.isfile(args.train_xyz):
            print(f"{args.train_xyz} (the training frames) is not there; nothing is analysed"); return 1
        out = bonds_analysis(z, runs, args.workers, args.n_draws, args.seed, train_xyz=args.train_xyz or None, max_train_frames=args.max_train_frames)
        summary, rc = summary_bonds, 0
    else:
        gpus = [g for g in args.worker_gpus.split(",") if g != ""]
        if not gpus and not args.stub:
            print("no graphics card given for the workers (--worker_gpus)"); return 1
        from eval.rollout_error_organic import Exact
        log_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "energy_workers_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(log_dir, exist_ok=True)
        exact = Exact(args.worker_python, gpus or [None], args.workers_per_gpu, log_dir, stub=args.stub, timeout=7200.0)
        try:
            out = energy_analysis(z, runs, exact, args.workers, args.n_draws, args.seed)
            out["seconds_per_energy"] = None if not np.isfinite(exact.seconds_per_call) else float(exact.seconds_per_call)
        finally:
            exact.close()
        summary, rc = summary_energy, (0 if out["checks"]["truth_keeps_its_total_energy"] else 3)
    out["truth"] = args.truth; out["runs"] = args.runs
    with open(args.out + ".tmp", "w") as f:
        json.dump(out, f, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)                                  # a result file that exists is complete
    print("wrote", args.out, flush=True)
    try:                                                                     # the result is on disk before anything is printed from it
        for line in summary(out):
            print(line)
    except Exception as e:                                                   # noqa: BLE001
        print(f"the result is written, but its lines could not be printed: {e!r}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
