"""
The lean of the model's one-step mistake, the energy one step adds or removes, and what happens when a rollout
runs away. Organic 8 fs model. Only saved files are read: results/eval/r04/trajectories.npz (R04: exact
trajectories and the model's rollout for 192 fs, every atom) and results/eval/r09/rollout.npz (R09: the model
rolled out for 5 ps with no corrections). Nothing is run on a model. See experiments/lean_and_runaways/card.md.

Notation. x is a state (positions q, momenta p). G(x) is 8 fs of exact dynamics, F(x) one step of the model and
e = F(x) - G(x) the model's mistake. For a set of atoms,  <a, b> = sum over the atoms of a . b / mass  (twice an
energy when a and b are momenta).

Part 1. One step from a true state (R04: x = a true start, G(x) = the saved truth 8 fs later, F(x) = the first
step of the saved model rollout). For hydrogens, heavier atoms and all atoms, and for sets of starts:
  speed answered for a true 100     100 <F_p, G_p> / <G_p, G_p>: the part of the true momentum that is in the answer
  change answered for a true 100    the same for the change of momentum over the step, F_p - p against G_p - p
  displacement answered ...         the same for the displacement, without the masses
  mistake energy (K)                <e_p, e_p> / 2, per atom, in kelvin (divided by 1.5 kB)
  lean                              - <G_p, e_p> / <e_p, e_p>. Three values to compare it with:
                                      0    the mistake is unrelated to the true motion (a random mistake added to
                                           the truth): the kinetic energy rises by the mistake energy;
                                      1/2  the kinetic energy is unchanged;
                                      1    the answer is unrelated to its own mistake, <F_p, e_p> = 0. This is what
                                           an answer at the centre of the model's doubt gives (the mean of the
                                           outcomes the model cannot tell apart): the kinetic energy falls by the
                                           mistake energy. A model that answers a fixed share a of the truth,
                                           F = a G, has lean 1 / (1 - a), far above 1.
                                    In every case: kinetic energy of F - kinetic energy of G = mistake energy x (1 - 2 lean).
  Uncertainty: molecules are drawn again with replacement (their starts stay together); the spread of the
  result over the draws is given as "+-".
  Easy and hard atoms of one kind: an atom is ranked by its squared momentum mistake / mass averaged over the
  OTHER starts of its molecule (never the start that is measured), and is "hard" if that is above the median of
  its kind. The measures above are then taken separately for the two halves, on the starts that were left out
  of the ranking.

Part 2. The energy one step adds (R09: the total energy of the model's state is saved at every step, and exact
dynamics keeps it, so the change from one state to the next is the mistake of that one step in energy). Per
set of rollouts and per window of steps, in kelvin per atom and step: total, kinetic and potential. The first
step starts from a true state; there the kinetic change is also given against the exact step (R04), and the
rest of the total change is the potential part.

Part 3. Runaways (total energy more than 500 K per atom above the start at the last followed step, as in
eval/direct_measures_organic.py).
  a. the molecules: formula, atoms, seen or unseen, how many of the starts run away;
  b. is a runaway molecule different before anything has gone wrong (its size, its elements, the temperature
     of its starts, the model's one-step mistake from the true start)? Per measure: the median over the runaway
     molecules, over the others, and of 100 pairs (one runaway molecule, one other) in how many the runaway's
     value is the larger (50 = no difference);
  c. the start of the climb: the first step from which the energy stays more than 50 K per atom above the
     start; the time it then takes from 50 to 100, 100 to 200 and 200 to 400 K (equal times: the energy
     doubles at a fixed rate; times that double: it rises at a fixed rate);
  d. everything R09 saved, lined up on the start of the climb (48 steps before to 48 after): energy, kinetic and
     potential change per step, the longest and shortest bond against the range the true trajectory of the same
     start shows in 192 fs, the closest pair of atoms, the speed and displacement answered for a true 100 from
     the model's own state, the size of the mistake and how alike it is to the mistake one step before. Next
     to every runaway value: the mean over the rollouts that neither run away nor stop, at the same steps.

Checks, printed with PASS or FAIL (results are written either way): the two files hold the same starts; the
kinetic energy R09 saved at the start and after one step equals the one computed here from R04.

One step of other models. Part 1, and the energy of the model's state against the exact state (total, kinetic,
potential; kelvin per atom, pooled as in part 2), can also be taken from files that hold one step of several
models from the same starts:
  --one_step_published MODEL_STATES EXACT_STATES   the two files of eval/one_step_published_organic.py (one step of
                                                   each published model, 1 to 64 fs, and the exact states)
  --one_step_own FILE                              the file of eval/one_step_own_organic.py (our own 8 fs models)

  python eval/lean_and_runaways_organic.py --r04 results/eval/r04/trajectories.npz --r09 results/eval/r09/rollout.npz \
      --out results/eval/lean_and_runaways/organic8.json
  python eval/lean_and_runaways_organic.py --one_step_published results/eval/r11/one_step/model_states.npz \
      results/eval/r11/one_step/exact_states.npz --out results/eval/lean_and_runaways/published_one_step.json
  python eval/lean_and_runaways_organic.py --one_step_own results/eval/lean_and_runaways/one_step_own.npz \
      --out results/eval/lean_and_runaways/own_one_step.json
  python eval/lean_and_runaways_organic.py --selftest
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_organic import find_bonds  # noqa: E402
from breakdown_water import FS, KB  # noqa: E402
from direct_measures_organic import RUNAWAY_K, formula, masses_of, write_json  # noqa: E402

WINDOWS = ((0, 1), (1, 24), (24, 125), (125, None))      # steps [from, to): the first step; to 192 fs; to 1 ps; the rest
ONSET_K = 50.0               # the climb starts at the first step from which the energy stays this far above the start (K per atom)
ONSET_OTHER = (25.0, 100.0)  # the same with other limits, to see how much the answer depends on the limit
CLIMB_K = (50.0, 100.0, 200.0, 400.0)
SPAN = 48                    # steps before and after the start of the climb that are lined up
BEFORE, AFTER = (-16, 0), (0, 16)                         # offsets [from, to) summarised as "just before" and "just after"
DRAWS = 2000
TERMS = ("n", "GG", "FG", "FF", "ee", "Ge", "dGdG", "dFdG", "eq2", "dGq2", "dFqdGq", "Gv2", "ev2")
VEL = FS * 1000.0            # a velocity in the files' units -> A per ps


# ----------------------------------------------------------------------------------------------------------------
# Part 1: one step from a true state
# ----------------------------------------------------------------------------------------------------------------

def one_step_arrays(z4):
    """R04's arrays -> the true start (q0, p0), the exact state 8 fs later (Gq, Gp) and the model's (Fq, Fp), each
    [S, nmax, 3] with zeros where there is no atom; m [S, nmax] (1 where there is no atom); use [S]: the model's
    step holds numbers for every atom of the start."""
    numbers = z4["numbers"]
    present = numbers > 0

    def fill(a):
        return np.where(present[:, :, None], np.asarray(a, float), 0.0)
    for k in ("truth_q", "truth_p"):
        assert np.isfinite(np.asarray(z4[k][:2], float)[:, present]).all(), f"{k}: a true state holds a value that is not a number"
    for k in ("model_dq", "model_dp"):
        assert (np.asarray(z4[k][0])[present] == 0).all(), f"{k}: the model's rollout does not start on the true start"
    q0, p0, Gq, Gp = fill(z4["truth_q"][0]), fill(z4["truth_p"][0]), fill(z4["truth_q"][1]), fill(z4["truth_p"][1])
    dq, dp = np.asarray(z4["model_dq"][1], float), np.asarray(z4["model_dp"][1], float)
    use = np.array([bool(np.isfinite(dq[s][present[s]]).all() and np.isfinite(dp[s][present[s]]).all()) for s in range(len(numbers))])
    Fq, Fp = Gq + np.nan_to_num(fill(dq)), Gp + np.nan_to_num(fill(dp))
    return {"q0": q0, "p0": p0, "Gq": Gq, "Gp": Gp, "Fq": Fq, "Fp": Fp, "m": np.where(present, masses_of(numbers), 1.0), "use": use}


def atom_terms(a):
    """Per atom [S, nmax, len(TERMS)]: the products the measures are made of (see TERMS)."""
    m = a["m"]
    e, eq = a["Fp"] - a["Gp"], a["Fq"] - a["Gq"]
    dG, dF, dGq, dFq = a["Gp"] - a["p0"], a["Fp"] - a["p0"], a["Gq"] - a["q0"], a["Fq"] - a["q0"]

    def w(u, v):
        return (u * v).sum(-1) / m
    return np.stack([np.ones_like(m), w(a["Gp"], a["Gp"]), w(a["Fp"], a["Gp"]), w(a["Fp"], a["Fp"]), w(e, e), w(a["Gp"], e), w(dG, dG), w(dF, dG),
                     (eq ** 2).sum(-1), (dGq ** 2).sum(-1), (dFq * dGq).sum(-1), w(a["Gp"], a["Gp"]) / m, w(e, e) / m], axis=-1)


def measures(t):
    """t [..., len(TERMS)] summed terms -> dict of arrays [...] (NaN where a sum it is divided by is zero)."""
    t = np.asarray(t, float)
    g = {k: t[..., i] for i, k in enumerate(TERMS)}

    def div(a, b):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)
    per_atom = 2 * 1.5 * KB * g["n"]
    return {"speed_answered_for_a_true_100": 100 * div(g["FG"], g["GG"]),
            "change_of_momentum_answered_for_a_true_100": 100 * div(g["dFdG"], g["dGdG"]),
            "displacement_answered_for_a_true_100": 100 * div(g["dFqdGq"], g["dGq2"]),
            "lean": -div(g["Ge"], g["ee"]),
            "mistake_energy_K": div(g["ee"], per_atom),
            "kinetic_energy_minus_exact_K": div(g["FF"] - g["GG"], per_atom),
            "mistake_velocity_A_per_ps": np.sqrt(div(g["ev2"], g["n"])) * VEL,
            "true_velocity_A_per_ps": np.sqrt(div(g["Gv2"], g["n"])) * VEL,
            "mistake_position_A": np.sqrt(div(g["eq2"], g["n"])),
            "true_displacement_A": np.sqrt(div(g["dGq2"], g["n"]))}


def by_molecule_sums(x, molecule, rows):
    """x [S, T] -> [molecules among rows, T]: the sum over each molecule's starts in `rows`."""
    names = sorted(set(molecule[rows].tolist()))
    return np.array([x[rows][molecule[rows] == q].sum(0) for q in names]).reshape(len(names), x.shape[1])


def report(terms, mask, molecule, rows, rng, draws=DRAWS):
    """terms [S, nmax, T], mask [S, nmax] the atoms counted, rows the starts counted. Every measure as
    [value, spread over draws of molecules]; "atoms", "starts", "molecules"."""
    per_start = (terms * mask[:, :, None]).sum(1)
    M = by_molecule_sums(per_start, molecule, rows)
    out = {"atoms": int(mask[rows].sum()), "starts": int(len(rows)), "molecules": int(len(M))}
    if out["atoms"] == 0:
        return out
    value = measures(M.sum(0))
    spread = {k: np.nan for k in value}
    if len(M) > 1:
        drawn = measures(M[rng.integers(len(M), size=(draws, len(M)))].sum(1))
        spread = {k: (np.nanstd(v) if np.isfinite(v).sum() > 1 else np.nan) for k, v in drawn.items()}
    out.update({k: [float(value[k]), float(spread[k])] for k in value})
    return out


def hard_atoms(e2m, numbers, molecule):
    """e2m [S, nmax]: every atom's squared momentum mistake / mass. Returns rank [S, nmax]: the mean of e2m over the
    other starts of the same molecule (NaN: no atom, or the molecule has one start, or its starts do not list the
    same atoms in the same order); hard, easy [S, nmax] bool: rank above / at or below the median of the atom's
    kind (hydrogen, heavier); and the number of starts left out."""
    S = len(numbers)
    rank = np.full(e2m.shape, np.nan)
    left_out = 0
    for q in sorted(set(molecule.tolist())):
        rows = np.flatnonzero(molecule == q)
        if len(rows) < 2 or not all(np.array_equal(numbers[rows[0]], numbers[r]) for r in rows):
            left_out += len(rows)
            continue
        tot = e2m[rows].sum(0)
        for r in rows:
            rank[r] = (tot - e2m[r]) / (len(rows) - 1)
    rank[numbers == 0] = np.nan
    hard, easy = np.zeros(e2m.shape, bool), np.zeros(e2m.shape, bool)
    for kind in (numbers == 1, numbers > 1):
        got = kind & np.isfinite(rank)
        if got.any():
            med = np.median(rank[got])
            hard |= got & (rank > med)
            easy |= got & (rank <= med)
    assert S == len(molecule)
    return rank, hard, easy, left_out


def part_one(z4, run, rng):
    """run [S] bool: the rollout from this start runs away (None: not known)."""
    numbers, split, molecule = z4["numbers"], z4["split"], z4["molecule"]
    a = one_step_arrays(z4)
    terms = atom_terms(a)
    use = a["use"]
    kinds = {"hydrogens": numbers == 1, "heavier atoms": numbers > 1, "all atoms": numbers > 0}
    sets = {"all starts": use, "seen molecules": use & (split == "train"), "unseen molecules": use & (split == "test")}
    if run is not None:
        sets.update({"starts whose rollout runs away": use & run, "starts whose rollout does not run away": use & ~run})
    out = {"starts_left_out_because_the_model_returned_no_number": [int(s) for s in np.flatnonzero(~use)], "sets": {}}
    for sname, rows in sets.items():
        rows = np.flatnonzero(rows)
        if len(rows):
            out["sets"][sname] = {kname: report(terms, kmask, molecule, rows, rng) for kname, kmask in kinds.items()}
    e2m = terms[:, :, TERMS.index("ee")]
    rank, hard, easy, left_out = hard_atoms(np.where(use[:, None], e2m, np.nan), numbers, molecule)
    rows = np.flatnonzero(use)
    out["easy_and_hard_atoms"] = {"starts_left_out_of_the_ranking": int(left_out), "halves": {
        kname: {"easy": report(terms, kmask & easy, molecule, rows, rng), "hard": report(terms, kmask & hard, molecule, rows, rng)}
        for kname, kmask in list(kinds.items())[:2]}}
    return out, a, terms


# ----------------------------------------------------------------------------------------------------------------
# Part 2: the energy one step adds
# ----------------------------------------------------------------------------------------------------------------

def rollout_arrays(z9):
    done = int(z9["steps_done"])
    numbers = z9["numbers"]
    N = (numbers > 0).sum(1)
    unit = 1.5 * KB * N
    alive = z9["alive_at"][:done + 1].astype(bool)
    K, P = z9["state_kinetic_eV"][:done + 1].astype(float), z9["state_potential_eV"][:done + 1].astype(float)
    assert alive[0].all(), "a rollout is not followed even at its start"
    S = numbers.shape[0]
    last = np.array([np.flatnonzero(alive[:, s])[-1] for s in range(S)])
    dE = (K + P - (K + P)[0]) / unit
    fin = dE[last, np.arange(S)]
    assert np.isfinite(fin).all(), "a rollout has no energy at its last followed step"
    run = fin > RUNAWAY_K
    stopped = z9["broke_step"] >= 0
    return {"done": done, "unit": unit, "alive": alive, "K": K, "P": P, "dE": dE, "last": last, "run": run, "stopped": stopped,
            "neither": ~run & ~stopped, "stride": float(z9["stride_fs"]), "N": N}


def onset_steps(dE, last, limit):
    """dE [T, S]: energy above the start (K per atom); last [S]: the last followed step. Per start: the first step
    from which the energy stays above `limit` up to the last followed step (one past the last step at which it is
    not above; a step without an energy counts as not above); -1 if the rollout does not end above the limit."""
    out = np.full(dE.shape[1], -1)
    for s in range(dE.shape[1]):
        d = dE[:last[s] + 1, s]
        if d[-1] > limit:
            below = np.flatnonzero(~(d > limit))
            out[s] = below[-1] + 1 if len(below) else 0
    return out


def step_changes(r):
    """Per step k and start: the change from state k to state k + 1 of kinetic and potential energy (eV), NaN unless
    both states are followed and have an energy. [done, S] each."""
    ok = r["alive"][:-1] & r["alive"][1:]
    dK = np.where(ok, r["K"][1:] - r["K"][:-1], np.nan)
    dP = np.where(ok, r["P"][1:] - r["P"][:-1], np.nan)
    return dK, dP


def pooled_per_step(d, unit, molecule, rows, rng, draws=DRAWS):
    """d [steps, S] energy changes (eV, NaN = not counted). Sum over the counted steps and the starts in rows /
    sum of 1.5 kB x atoms over the same: kelvin per atom and step. [value, spread over draws of molecules, steps counted]."""
    fin = np.isfinite(d)
    x = np.stack([np.where(fin, d, 0.0).sum(0), fin.sum(0) * unit], axis=1)
    M = by_molecule_sums(x, molecule, rows)
    count = int(fin[:, rows].sum())
    if count == 0:
        return [None, None, 0]
    value = M[:, 0].sum() / M[:, 1].sum()
    spread = np.nan
    if len(M) > 1:
        t = M[rng.integers(len(M), size=(draws, len(M)))].sum(1)
        v = t[:, 0][t[:, 1] > 0] / t[:, 1][t[:, 1] > 0]
        spread = v.std() if len(v) > 1 else np.nan
    return [float(value), float(spread), count]


def part_two(z9, r, onset, a, terms, rng):
    molecule, split = z9["molecule"], z9["split"]
    dK, dP = step_changes(r)
    S = len(molecule)
    steps = np.arange(r["done"])[:, None]
    before_climb = r["run"][None] & (steps + 1 < onset[None])
    sets = {"rollouts that neither run away nor stop": (r["neither"], None),
            "the same, seen molecules": (r["neither"] & (split == "train"), None),
            "the same, unseen molecules": (r["neither"] & (split == "test"), None),
            "runaways, before the climb starts": (r["run"], before_climb),
            "all rollouts": (np.ones(S, bool), None)}
    out = {"unit": "kelvin per atom and step (one step is %g fs)" % r["stride"], "sets": {}}
    for name, (rows, keep) in sets.items():
        rows = np.flatnonzero(rows)
        if len(rows) == 0:
            continue
        w = {}
        for lo, hi in WINDOWS:
            hi_ = r["done"] if hi is None else min(hi, r["done"])
            if lo >= hi_:
                continue
            sel = np.zeros((r["done"], 1), bool)
            sel[lo:hi_] = True
            sel = sel & (keep if keep is not None else True)
            k_, p_ = np.where(sel, dK, np.nan), np.where(sel, dP, np.nan)
            w[f"steps {lo} to {hi_ - 1}"] = {"total": pooled_per_step(k_ + p_, r["unit"], molecule, rows, rng),
                                              "kinetic": pooled_per_step(k_, r["unit"], molecule, rows, rng),
                                              "potential": pooled_per_step(p_, r["unit"], molecule, rows, rng)}
        out["sets"][name] = {"rollouts": int(len(rows)), "windows": w}
    # the first step against the exact step: kinetic from R04 (F against G), potential = the rest of the total change
    kin_exact = 0.5 * terms[:, :, TERMS.index("FF")].sum(1) - 0.5 * terms[:, :, TERMS.index("GG")].sum(1)       # eV per start
    kin_exact = np.where(a["use"], kin_exact, np.nan)[None]
    tot0 = (dK + dP)[:1]
    first = {}
    for name, (rows, keep) in sets.items():
        rows = np.flatnonzero(rows)
        if len(rows) == 0 or keep is not None:
            continue
        both = np.where(np.isfinite(tot0) & np.isfinite(kin_exact), 1.0, np.nan)
        first[name] = {"total": pooled_per_step(tot0 * both, r["unit"], molecule, rows, rng),
                       "kinetic_against_the_exact_step": pooled_per_step(kin_exact * both, r["unit"], molecule, rows, rng),
                       "potential_against_the_exact_step": pooled_per_step((tot0 - kin_exact) * both, r["unit"], molecule, rows, rng)}
    out["first_step_against_the_exact_step"] = first
    return out


# ----------------------------------------------------------------------------------------------------------------
# Part 3: runaways
# ----------------------------------------------------------------------------------------------------------------

def pairs_in_100(a, b):
    """Of 100 pairs (one value of a, one of b), in how many a's is the larger (a tie counts half). None without values."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return None
    return float(100.0 * ((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))


def truth_bond_range(z4):
    """Per start: the largest and the smallest value of (bond length / its length at the start) over all bonds and
    all saved times of the exact trajectory. Bonds as in R09 (found from the whole exact trajectory). NaN without a bond."""
    numbers = z4["numbers"]
    S = numbers.shape[0]
    hi, lo = np.full(S, np.nan), np.full(S, np.nan)
    for s in range(S):
        n = int((numbers[s] > 0).sum())
        q = np.asarray(z4["truth_q"][:, s, :n], float)
        i, j = find_bonds(q, numbers[s, :n])[:2]
        if len(i):
            d = np.linalg.norm(q[:, i] - q[:, j], axis=-1)
            hi[s], lo[s] = (d / d[0]).max(), (d / d[0]).min()
    return hi, lo


def lined_up(X, onset, rows, controls, span=SPAN):
    """X [T, S] (NaN = no value). For every offset t in -span .. span: the mean over the runaways `rows` of
    X[onset + t], the number of runaways with a value there, and the mean over the same runaways of (the mean of X
    over `controls` at the same step). Lists of length 2 span + 1 (None where there is no value)."""
    T = X.shape[0]
    run, n, ctrl = [], [], []
    for t in range(-span, span + 1):
        a, c = [], []
        for s in rows:
            k = onset[s] + t
            if 0 <= k < T and np.isfinite(X[k, s]):
                a.append(X[k, s])
                cc = X[k, controls]
                cc = cc[np.isfinite(cc)]
                c.append(cc.mean() if len(cc) else np.nan)
        c = np.array(c)
        run.append(float(np.mean(a)) if a else None)
        n.append(len(a))
        ctrl.append(float(c[np.isfinite(c)].mean()) if np.isfinite(c).any() else None)
    return run, n, ctrl


def window_mean(run, n, ctrl, span, lo, hi):
    """The lists of lined_up -> the mean over the offsets [lo, hi), weighted by the number of runaways with a value:
    [runaways, the others at the same steps, values counted]."""
    idx = [t + span for t in range(lo, hi) if n[t + span] > 0]
    tot = sum(n[i] for i in idx)
    if tot == 0:
        return [None, None, 0]
    c = [(ctrl[i], n[i]) for i in idx if ctrl[i] is not None]
    return [float(sum(run[i] * n[i] for i in idx) / tot), float(sum(v * w for v, w in c) / sum(w for _, w in c)) if c else None, int(tot)]


def part_three(z4, z9, r, onset, a, terms, rng):
    numbers, split, molecule = z9["numbers"], z9["split"], z9["molecule"]
    S = len(molecule)
    run, done, stride = r["run"], r["done"], r["stride"]
    names = sorted(set(molecule.tolist()))
    first = {q: np.flatnonzero(molecule == q) for q in names}
    out = {"limit_K": RUNAWAY_K, "rollouts": int(S), "runaways": int(run.sum())}

    # a. the molecules
    out["molecules"] = [{"molecule": str(q), "formula": formula(numbers[rows[0]]), "atoms": int((numbers[rows[0]] > 0).sum()),
                         "group": "seen" if split[rows[0]] == "train" else "unseen", "starts": int(len(rows)), "starts_that_run_away": int(run[rows].sum()),
                         "climb_starts_at_fs": [float(onset[s] * stride) if onset[s] >= 0 else None for s in rows]}
                        for q, rows in first.items()]

    # b. is a runaway molecule different before anything has gone wrong
    use = a["use"]
    dK, dP = step_changes(r)
    tot0 = (dK + dP)[0] / r["unit"]
    H, X = numbers == 1, numbers > 1
    per_start = {k: (terms * mask[:, :, None]).sum(1) for k, mask in (("h", H), ("x", X), ("all", numbers > 0))}
    ev = np.sqrt(np.where(numbers > 0, terms[:, :, TERMS.index("ev2")], 0.0)) * VEL

    def mol(rows):
        rows = rows[use[rows]]
        if len(rows) == 0:
            return None
        mh, mx, ma = (measures(per_start[k][rows].sum(0)) for k in ("h", "x", "all"))
        n = numbers[rows[0]]
        return {"atoms": float((n > 0).sum()), "hydrogens_in_100_atoms": 100.0 * (n == 1).sum() / (n > 0).sum(),
                "has_nitrogen": float((n == 7).any()), "has_oxygen": float((n == 8).any()),
                "temperature_of_the_starts_K": float((r["K"][0, rows] / r["unit"][rows]).mean()),
                "hydrogen_velocity_mistake_A_per_ps": float(mh["mistake_velocity_A_per_ps"]),
                "heavier_velocity_mistake_A_per_ps": float(mx["mistake_velocity_A_per_ps"]),
                "hydrogen_position_mistake_A": float(mh["mistake_position_A"]), "heavier_position_mistake_A": float(mx["mistake_position_A"]),
                "largest_velocity_mistake_of_one_atom_A_per_ps": float(ev[rows].max()),
                "mistake_energy_K": float(ma["mistake_energy_K"]), "lean": float(ma["lean"]),
                "hydrogen_speed_answered_for_a_true_100": float(mh["speed_answered_for_a_true_100"]),
                "energy_change_of_the_first_step_K": float(np.nanmean(tot0[rows])) if np.isfinite(tot0[rows]).any() else np.nan}
    feats = {q: mol(rows) for q, rows in first.items()}
    is_run = {q: bool(run[rows].any()) for q, rows in first.items()}
    unseen = {q: bool(split[rows[0]] == "test") for q, rows in first.items()}
    keys = list(next(v for v in feats.values() if v is not None).keys())
    out["before_anything_goes_wrong"] = {}
    for label, pick in (("all molecules", lambda q: True), ("unseen molecules only", lambda q: unseen[q])):
        yes = [q for q in names if feats[q] is not None and pick(q) and is_run[q]]
        no = [q for q in names if feats[q] is not None and pick(q) and not is_run[q]]
        tab = {}
        for k in keys:
            x, y = np.array([feats[q][k] for q in yes]), np.array([feats[q][k] for q in no])
            tab[k] = {"median_runaway_molecules": float(np.nanmedian(x)) if np.isfinite(x).any() else None,
                      "median_other_molecules": float(np.nanmedian(y)) if np.isfinite(y).any() else None,
                      "of_100_pairs_runaway_larger": pairs_in_100(x, y)}
        out["before_anything_goes_wrong"][label] = {"runaway_molecules": len(yes), "other_molecules": len(no), "measures": tab}
    out["molecules_with_some_starts_running_away"] = [
        {"molecule": str(q), "starts": [{"start": int(s), "runs_away": bool(run[s]), "temperature_K": float(r["K"][0, s] / r["unit"][s]),
                                         "energy_change_of_the_first_step_K": float(tot0[s]),
                                         "mistake_energy_K": float(measures(per_start["all"][s])["mistake_energy_K"]) if use[s] else None,
                                         "lean": float(measures(per_start["all"][s])["lean"]) if use[s] else None} for s in rows]}
        for q, rows in first.items() if 0 < run[rows].sum() < len(rows)]

    # c. the start of the climb
    rows = np.flatnonzero(run)
    ctrl = np.flatnonzero(r["neither"])
    on = onset[rows]
    assert (on >= 1).all(), "a runaway without a start of its climb"
    cl = {"limit_K": ONSET_K, "starts_at_fs": {"earliest": float(on.min() * stride), "median": float(np.median(on) * stride), "latest": float(on.max() * stride),
                                                "each": [float(v * stride) for v in on]},
          "with_other_limits_median_fs": {str(v): float(np.median(onset_steps(r["dE"], r["last"], v)[rows]) * stride) for v in ONSET_OTHER}}
    cross = np.array([onset_steps(r["dE"], r["last"], v) for v in CLIMB_K])[:, rows]                       # [limits, runaways]
    full = (cross >= 0).all(0)
    cl["time_between_limits_fs"] = {f"{int(CLIMB_K[i])} to {int(CLIMB_K[i + 1])} K": float(np.median((cross[i + 1] - cross[i])[full]) * stride) if full.any() else None
                                    for i in range(len(CLIMB_K) - 1)}
    cl["runaways_that_pass_every_limit"] = int(full.sum())
    out["start_of_the_climb"] = cl

    # d. lined up on the start of the climb
    def pad(x):                                                                                             # [done, S] -> [done + 1, S]
        return np.concatenate([x, np.full((1, S), np.nan)], axis=0)
    hi, lo = truth_bond_range(z4)
    mH = masses_of(np.array([[1]]))[0, 0]
    Q = {"energy_above_the_start_K": r["dE"],
         "kinetic_change_K_per_step": pad(dK / r["unit"]), "potential_change_K_per_step": pad(dP / r["unit"]),
         "total_change_K_per_step": pad((dK + dP) / r["unit"]),
         "longest_bond_against_the_longest_in_the_true_trajectory": z9["state_bond_ratio_longest"][:done + 1] / hi[None],
         "shortest_bond_against_the_shortest_in_the_true_trajectory": z9["state_bond_ratio_shortest"][:done + 1] / lo[None],
         "closest_pair_A": z9["state_closest_pair_A"][:done + 1],
         "temperature_K": r["K"] / r["unit"]}
    for j, c in enumerate(("hydrogens", "heavier_atoms")):
        Q[f"speed_answered_for_a_true_100_{c}"] = pad(100.0 * z9["share_of_true_momentum"][:done, :, j])
        Q[f"displacement_answered_for_a_true_100_{c}"] = pad(100.0 * z9["share_of_true_displacement"][:done, :, j])
        Q[f"position_mistake_A_{c}"] = pad(z9["mistake_position_A"][:done, :, j])
        Q[f"momentum_mistake_like_the_one_before_{c}"] = pad(z9["alike_momentum"][:done, :, 0, j])
        Q[f"position_mistake_like_the_one_before_{c}"] = pad(z9["alike_position"][:done, :, 0, j])
    Q["velocity_mistake_A_per_ps_hydrogens"] = pad(z9["mistake_momentum"][:done, :, 0] / mH * VEL)
    lined = {"offsets_in_steps": list(range(-SPAN, SPAN + 1)), "step_fs": stride, "runaways": int(len(rows)), "others": int(len(ctrl)), "measures": {}}
    for k, X_ in Q.items():
        X_ = np.where(r["alive"], np.asarray(X_, float), np.nan)
        a_, n_, c_ = lined_up(X_, onset, rows, ctrl)
        lined["measures"][k] = {"runaways": a_, "runaways_with_a_value": n_, "others_at_the_same_steps": c_,
                                "long_before": window_mean(a_, n_, c_, SPAN, -SPAN, BEFORE[0]),
                                "just_before": window_mean(a_, n_, c_, SPAN, *BEFORE), "just_after": window_mean(a_, n_, c_, SPAN, *AFTER)}
    out["lined_up_on_the_start_of_the_climb"] = lined
    return out


def file_checks(z4, z9, a, terms):
    same = bool(np.array_equal(z4["numbers"], z9["numbers"]) and np.array_equal(z4["molecule"], z9["molecule"]) and np.array_equal(z4["split"], z9["split"]))
    out = {"the_two_files_hold_the_same_starts": same}
    if same:
        m, present = a["m"], z4["numbers"] > 0
        k0 = (np.where(present, (a["p0"] ** 2).sum(-1) / m, 0.0)).sum(1) / 2
        k1 = terms[:, :, TERMS.index("FF")].sum(1) / 2
        g0 = np.abs(z9["state_kinetic_eV"][0] / k0 - 1)
        ok1 = a["use"] & np.isfinite(z9["state_kinetic_eV"][1])
        g1 = np.abs(z9["state_kinetic_eV"][1][ok1] / k1[ok1] - 1)
        out.update({"kinetic_energy_at_the_start_largest_relative_gap": float(g0.max()), "kinetic_energy_at_the_start_agrees": bool(g0.max() < 1e-6),
                    "kinetic_energy_after_one_step_largest_relative_gap": float(g1.max()) if len(g1) else None,
                    "kinetic_energy_after_one_step_agrees": bool(len(g1) > 0 and g1.max() < 1e-3)})
    return out


def analyse(z4, z9, seed=0):
    rng = np.random.default_rng(seed)
    r = rollout_arrays(z9)
    onset = onset_steps(r["dE"], r["last"], ONSET_K)
    one, a, terms = part_one(z4, r["run"], rng)
    checks = file_checks(z4, z9, a, terms)
    assert checks["the_two_files_hold_the_same_starts"], "the two files do not hold the same starts"
    return {"checks": checks, "one_step_from_a_true_state": one, "energy_per_step": part_two(z9, r, onset, a, terms, rng),
            "runaways": part_three(z4, z9, r, onset, a, terms, rng)}


def one_step_report(numbers, split, molecule, q0, p0, Gq, Gp, Fq, Fp, VG, VF, rng):
    """Part 1 for one model, and the energy of its state against the exact state. q0, p0: the true starts; Gq, Gp:
    the exact states after the model's step length; Fq, Fp: the model's states (a start whose state is not a number
    is left out); VG, VF [S]: potential energy (eV) of the exact and of the model's state."""
    present = numbers > 0
    zero = np.where(present[:, :, None], 0.0, np.nan) * np.ones((1, 1, 3))
    z = {"numbers": numbers, "split": split, "molecule": molecule, "truth_q": np.stack([q0, Gq]), "truth_p": np.stack([p0, Gp]),
         "model_dq": np.stack([zero, np.asarray(Fq, float) - np.asarray(Gq, float)]), "model_dp": np.stack([zero, np.asarray(Fp, float) - np.asarray(Gp, float)])}
    one, a, terms = part_one(z, None, rng)
    unit = 1.5 * KB * present.sum(1)
    kin = 0.5 * (terms[:, :, TERMS.index("FF")].sum(1) - terms[:, :, TERMS.index("GG")].sum(1))
    pot = np.asarray(VF, float) - np.asarray(VG, float)
    ok = a["use"] & np.isfinite(pot)
    kin, pot = np.where(ok, kin, np.nan), np.where(ok, pot, np.nan)
    energy = {}
    for sname, mask in (("all starts", ok), ("seen molecules", ok & (split == "train")), ("unseen molecules", ok & (split == "test"))):
        rows = np.flatnonzero(mask)
        if len(rows):
            energy[sname] = {"starts": int(len(rows)), "total": pooled_per_step((kin + pot)[None], unit, molecule, rows, rng)[:2],
                             "kinetic": pooled_per_step(kin[None], unit, molecule, rows, rng)[:2], "potential": pooled_per_step(pot[None], unit, molecule, rows, rng)[:2]}
    one["energy_of_the_models_state_minus_the_exact_states_K"] = energy
    one["starts_without_a_potential_energy"] = [int(s) for s in np.flatnonzero(a["use"] & ~np.isfinite(pot))]
    return one


def published_models(m, e, rng):
    """m, e: the arrays of model_states.npz and exact_states.npz -> {"<step> fs": one_step_report}."""
    steps = sorted(int(k[2:]) for k in m if k.startswith("q_") and k[2:].isdigit())
    assert steps, "the file of model states holds no step length"
    return {f"{step} fs": one_step_report(m["numbers"], m["split"], m["molecule"], m["q0"], m["p0"], e[f"q_{step}"], e[f"p_{step}"], m[f"q_{step}"], m[f"p_{step}"],
                                          e[f"potential_eV_{step}"], e[f"model_potential_eV_{step}"], rng) for step in steps}


def own_models(f, rng):
    """f: the arrays of eval/one_step_own_organic.py's file -> {label: one_step_report}."""
    return {str(lab): one_step_report(f["numbers"], f["split"], f["molecule"], f["q0"], f["p0"], f["q_exact"], f["p_exact"], f[f"q_{lab}"], f[f"p_{lab}"],
                                      f["potential_eV_exact"], f[f"potential_eV_{lab}"], rng) for lab in f["labels"].tolist()}


def print_one_step(name, one):
    for sname, kinds in one["sets"].items():
        for kname, w in kinds.items():
            print(f"{name}, {sname}, {kname}: for a true speed of 100 the model answers {w['speed_answered_for_a_true_100'][0]:.2f} +- "
                  f"{w['speed_answered_for_a_true_100'][1]:.2f}; lean {w['lean'][0]:.2f} +- {w['lean'][1]:.2f}; mistake energy {w['mistake_energy_K'][0]:.2f} K; "
                  f"kinetic energy against the exact step {w['kinetic_energy_minus_exact_K'][0]:+.2f} K")
    for kname, h in one["easy_and_hard_atoms"]["halves"].items():
        for x in ("easy", "hard"):
            w = h[x]
            if w["atoms"]:
                print(f"{name}, {x} {kname}: answers {w['speed_answered_for_a_true_100'][0]:.2f} +- {w['speed_answered_for_a_true_100'][1]:.2f} for 100; "
                      f"lean {w['lean'][0]:.2f} +- {w['lean'][1]:.2f}; mistake energy {w['mistake_energy_K'][0]:.2f} K")
    for sname, v in one.get("energy_of_the_models_state_minus_the_exact_states_K", {}).items():
        print(f"{name}, {sname}: energy of the model's state minus the exact state's: total {v['total'][0]:+.2f} +- {v['total'][1]:.2f} K per atom, "
              f"kinetic {v['kinetic'][0]:+.2f}, potential {v['potential'][0]:+.2f}")


R04_KEYS = ("numbers", "split", "molecule", "stride_fs", "truth_q", "truth_p", "model_dq", "model_dp")
R09_KEYS = ("steps_done", "stride_fs", "numbers", "split", "molecule", "alive_at", "broke_step", "state_potential_eV", "state_kinetic_eV",
            "state_bond_ratio_longest", "state_bond_ratio_shortest", "state_closest_pair_A", "mistake_position_A", "mistake_momentum",
            "share_of_true_momentum", "share_of_true_displacement", "alike_position", "alike_momentum")


# ----------------------------------------------------------------------------------------------------------------
# built-in tests on made-up data
# ----------------------------------------------------------------------------------------------------------------

def made_up(rng, n_mol=40, steps=200, kind="noise"):
    """Made-up files in the layouts of R04 and R09. Every molecule has 3 starts. kind: how the model's step is made
    ("noise": truth + a random mistake; "centre": the truth is the answer + a random part; "share": 0.9 x truth)."""
    S, nmax = 3 * n_mol, 12
    numbers = np.zeros((S, nmax), np.int32)
    molecule = np.array([f"mol{i:02d}" for i in range(n_mol) for _ in range(3)])
    split = np.array(["train" if i < n_mol // 2 else "test" for i in range(n_mol) for _ in range(3)])
    for i in range(n_mol):
        n = int(rng.integers(6, nmax + 1))
        row = np.array([6, 8, 7][: 1 + i % 3] + [6] * 2 + [1] * (n - 3 - i % 3))
        numbers[3 * i:3 * i + 3, :n] = row
    present = numbers > 0
    m = np.where(present, masses_of(numbers), 1.0)
    hard = (np.arange(nmax)[None] % 2 == 0) & present                                   # every second atom has a mistake three times larger
    q = np.full((3, S, nmax, 3), np.nan)
    p = np.full((3, S, nmax, 3), np.nan)
    q[0][present] = rng.normal(size=(present.sum(), 3)) * 3
    p[0][present] = (rng.normal(size=(present.sum(), 3)) * np.sqrt(m[present] * 0.03)[:, None])
    size = (np.sqrt(m * 0.03) * np.where(hard, 0.45, 0.15))[:, :, None]
    if kind == "centre":
        Fp = p[0] * 0.8 + rng.normal(size=p[0].shape) * np.sqrt(m * 0.01)[:, :, None]
        Gp = Fp + rng.normal(size=p[0].shape) * size
    else:
        Gp = p[0] * 0.8 + rng.normal(size=p[0].shape) * np.sqrt(m * 0.01)[:, :, None]
        Fp = 0.9 * Gp if kind == "share" else Gp + rng.normal(size=p[0].shape) * size
    Gq = q[0] + 0.1 * rng.normal(size=q[0].shape)
    Fq = Gq + 0.01 * rng.normal(size=q[0].shape)
    q[1], p[1] = Gq, Gp
    q[2], p[2] = q[0] + 0.2 * (Gq - q[0]), p[0]
    dq, dp = np.full(q.shape, np.nan, np.float32), np.full(q.shape, np.nan, np.float32)
    dq[0][present], dp[0][present] = 0, 0
    dq[1], dp[1] = (Fq - Gq).astype(np.float32), (Fp - Gp).astype(np.float32)
    z4 = {"numbers": numbers, "split": split, "molecule": molecule, "stride_fs": np.array(8.0), "truth_q": q, "truth_p": p, "model_dq": dq, "model_dp": dp}

    N = present.sum(1)
    unit = 1.5 * KB * N
    Fp32 = np.where(present[:, :, None], Gp + dp[1].astype(float), 0.0)
    K = np.zeros((steps + 1, S))
    K[0] = (np.where(present, (np.nan_to_num(p[0]) ** 2).sum(-1) / m, 0.0)).sum(1) / 2
    K[1:] = ((Fp32 ** 2).sum(-1) / m * present).sum(1) / 2
    P = np.zeros((steps + 1, S))
    run = np.zeros(S, bool)
    run[3 * (n_mol - 4):] = True                                                        # the last four molecules: every start runs away
    run[3 * (n_mol - 5)] = True                                                         # one more molecule: one start of three
    onset = np.where(run, 40 + 7 * (np.arange(S) % 5), -1)
    k = np.arange(steps + 1)[:, None]
    climb = np.where(run[None] & (k >= onset[None]), 60.0 * 2.0 ** ((k - onset[None]) / 10.0), 0.0)        # K per atom above the start
    E = (K[0] + P[0])[None] + climb * unit[None] + np.where(run[None], 0.0, 0.2 * k * unit[None])           # the others: +0.2 K per step
    P = E - K
    alive = np.ones((steps + 1, S), bool)
    broke = np.full(S, -1)
    s_stop = 3 * (n_mol - 1)                                                            # one runaway is stopped at step 150
    alive[151:, s_stop], broke[s_stop] = False, 150
    s_dip = 3 * (n_mol - 2)                                                             # one runaway is above the limit early, then below again
    E[5:9, s_dip] += 80.0 * unit[s_dip]
    P = E - K
    P[~alive], Kf = np.nan, K.copy()
    Kf[~alive] = np.nan
    meas = (np.arange(steps)[:, None, None] < 32) | ((np.arange(steps)[:, None, None] % 16) < 2)
    off = (np.arange(steps)[:, None] - onset[None]).astype(float)                       # steps since the start of the climb (runaways)
    share = np.where(run[None], np.where(off >= 0, 1.2, 0.97), 0.98)[:, :, None] * np.ones((1, 1, 2))
    share = np.where(meas & alive[:-1, :, None], share, np.nan)
    bond = np.where(run[None], 1.0 + 0.001 * np.clip(np.arange(steps + 1)[:, None] - onset[None], 0, None), 1.0)
    z9 = {"steps_done": np.array(steps), "stride_fs": np.array(8.0), "numbers": numbers, "split": split, "molecule": molecule, "alive_at": alive,
          "broke_step": broke, "state_potential_eV": P, "state_kinetic_eV": Kf, "state_bond_ratio_longest": np.where(alive, bond, np.nan),
          "state_bond_ratio_shortest": np.where(alive, 1.0, np.nan), "state_closest_pair_A": np.where(alive, 1.0, np.nan),
          "mistake_position_A": np.where(np.isfinite(share), 0.01, np.nan), "mistake_momentum": np.where(np.isfinite(share), 0.02, np.nan),
          "share_of_true_momentum": share, "share_of_true_displacement": share,
          "alike_position": np.where(np.isfinite(share), 0.5, np.nan)[:, :, None, :] * np.ones((1, 1, 3, 1)),
          "alike_momentum": np.where(np.isfinite(share), 0.5, np.nan)[:, :, None, :] * np.ones((1, 1, 3, 1))}
    return z4, z9, {"run": run, "onset": onset, "hard": hard, "s_stop": s_stop, "s_dip": s_dip, "unit": unit}


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    rng = np.random.default_rng(1)

    # one atom by hand: m = 2, G = (3, 0, 0), F = (2, 1, 0), start p = (1, 0, 0)
    a = {"m": np.array([[2.0]]), "Gp": np.array([[[3.0, 0, 0]]]), "Fp": np.array([[[2.0, 1, 0]]]), "p0": np.array([[[1.0, 0, 0]]]),
         "q0": np.zeros((1, 1, 3)), "Gq": np.array([[[0.2, 0, 0]]]), "Fq": np.array([[[0.1, 0.1, 0]]])}
    v = measures(atom_terms(a)[0, 0])
    per = 2 * 1.5 * KB
    check("one atom by hand: speed 66.67, change 50, displacement 50, lean 1.5, mistake energy and kinetic change",
          abs(v["speed_answered_for_a_true_100"] - 200 / 3) < 1e-9 and abs(v["change_of_momentum_answered_for_a_true_100"] - 50) < 1e-9
          and abs(v["displacement_answered_for_a_true_100"] - 50) < 1e-9 and abs(v["lean"] - 1.5) < 1e-12
          and abs(v["mistake_energy_K"] - 1.0 / per) < 1e-9 and abs(v["kinetic_energy_minus_exact_K"] - (-2.0 / per)) < 1e-9
          and abs(v["mistake_velocity_A_per_ps"] - np.sqrt(2) / 2 * VEL) < 1e-9 and abs(v["mistake_position_A"] - np.sqrt(0.02)) < 1e-12)

    res = {}
    for kind in ("noise", "centre", "share"):
        z4, z9, known = made_up(np.random.default_rng(2), kind=kind)
        res[kind] = (analyse(z4, z9), z4, z9, known)
    for kind, (out, z4, z9, known) in res.items():
        allv = out["one_step_from_a_true_state"]["sets"]["all starts"]
        ident = all(abs(w["kinetic_energy_minus_exact_K"][0] - w["mistake_energy_K"][0] * (1 - 2 * w["lean"][0])) < 1e-6 * abs(w["mistake_energy_K"][0])
                    for sets in out["one_step_from_a_true_state"]["sets"].values() for w in sets.values())
        check(f"{kind}: kinetic change = mistake energy x (1 - 2 lean) in every set and kind of atom", ident)
        check(f"{kind}: the checks between the two files pass", all(v for k, v in out["checks"].items() if k.endswith("agrees") or k.startswith("the_two")))
        lean, sp = allv["all atoms"]["lean"], allv["hydrogens"]["speed_answered_for_a_true_100"]
        if kind == "noise":
            check("noise: lean 0 within 4 spreads, spread below 0.1; speed answered 100 within 4 spreads", abs(lean[0]) < 4 * lean[1] and lean[1] < 0.1 and abs(sp[0] - 100) < 4 * sp[1])
        if kind == "centre":
            check("centre: lean 1 within 4 spreads, spread below 0.1; speed answered below 100", abs(lean[0] - 1) < 4 * lean[1] and lean[1] < 0.1 and sp[0] < 100 - 4 * sp[1])
            h = out["one_step_from_a_true_state"]["easy_and_hard_atoms"]["halves"]["hydrogens"]
            check("centre: the ranking finds the atoms with the larger mistake (hard half: mistake energy more than 3 times the easy half's)",
                  h["hard"]["mistake_energy_K"][0] > 3 * h["easy"]["mistake_energy_K"][0])
            check("centre: lean 1 in both halves, and the hard half answers a lower speed",
                  all(abs(h[x]["lean"][0] - 1) < 4 * h[x]["lean"][1] + 0.02 for x in ("easy", "hard"))
                  and h["hard"]["speed_answered_for_a_true_100"][0] < h["easy"]["speed_answered_for_a_true_100"][0] - 1)
        if kind == "share":
            check("share: speed answered 90 and lean 10 exactly", abs(sp[0] - 90) < 1e-4 and abs(lean[0] - 10) < 1e-3)
            h = out["one_step_from_a_true_state"]["easy_and_hard_atoms"]["halves"]["hydrogens"]
            check("share: the two halves answer the same speed", abs(h["hard"]["speed_answered_for_a_true_100"][0] - h["easy"]["speed_answered_for_a_true_100"][0]) < 1e-4)

    out, z4, z9, known = res["noise"]
    # the ranking never uses the measured start
    e2m = np.array([[1.0, 5.0], [2.0, 7.0], [4.0, 100.0], [9.0, 9.0]])
    nums = np.array([[1, 1], [1, 1], [1, 1], [1, 1]])
    rank, hard, easy, left = hard_atoms(e2m, nums, np.array(["a", "a", "a", "b"]))
    check("ranking by hand: mean of the other starts; a molecule with one start is left out",
          np.allclose(rank[:3], [[3.0, 53.5], [2.5, 52.5], [1.5, 6.0]]) and np.isnan(rank[3]).all() and left == 1 and hard.sum() == 3 and easy.sum() == 3
          and not hard[3].any() and not easy[3].any())
    rank2, _, _, left2 = hard_atoms(e2m[:3], np.array([[1, 1], [1, 6], [1, 1]]), np.array(["a", "a", "a"]))
    check("ranking: a molecule whose starts list different atoms is left out", np.isnan(rank2).all() and left2 == 3)

    r = rollout_arrays(z9)
    onset = onset_steps(r["dE"], r["last"], ONSET_K)
    check("runaways and the start of the climb are found, also after an early rise that came back and for a stopped rollout",
          np.array_equal(r["run"], known["run"]) and np.array_equal(onset[known["run"]], known["onset"][known["run"]]) and (onset[~known["run"]] == -1).all()
          and r["last"][known["s_stop"]] == 150 and r["stopped"][known["s_stop"]] and not r["neither"][known["s_stop"]])
    check("onset by hand", np.array_equal(onset_steps(np.array([[0.0, 0, 0], [60, 60, 10], [10, 70, 70], [70, np.nan, 20], [80, 90, 51]]).reshape(5, 3),
                                                      np.array([4, 4, 4]), 50.0), [3, 4, 4]))
    cl = out["runaways"]["start_of_the_climb"]
    check("time between limits for an energy that doubles every 10 steps: 64, 80, 80 fs",
          cl["time_between_limits_fs"] == {"50 to 100 K": 64.0, "100 to 200 K": 80.0, "200 to 400 K": 80.0} and cl["runaways_that_pass_every_limit"] == int(known["run"].sum()))
    li = out["runaways"]["lined_up_on_the_start_of_the_climb"]
    e = li["measures"]["energy_above_the_start_K"]
    t0 = SPAN
    check("lined up: energy 0 one step before the climb, 60 at its start, 120 ten steps later; the others at the same steps",
          abs(e["runaways"][t0 - 1]) < 1e-6 and abs(e["runaways"][t0] - 60) < 1e-6 and abs(e["runaways"][t0 + 10] - 120) < 1e-6
          and e["runaways_with_a_value"][t0] == int(known["run"].sum())
          and abs(e["others_at_the_same_steps"][t0] - 0.2 * known["onset"][known["run"]].mean()) < 1e-6)
    sh = li["measures"]["speed_answered_for_a_true_100_hydrogens"]
    rows = np.flatnonzero(known["run"])
    n_meas = sum(1 for s in rows if (known["onset"][s] < 32 or known["onset"][s] % 16 < 2))
    check("lined up: a measure saved only at some steps is averaged over the runaways that have it (97 before, 120 after, 98 for the others)",
          sh["runaways_with_a_value"][t0] == n_meas and abs(sh["just_before"][0] - 97) < 1e-9 and abs(sh["just_after"][0] - 120) < 1e-9
          and abs(sh["just_after"][1] - 98) < 1e-9 and abs(sh["long_before"][0] - 97) < 1e-9)
    a_, n_, c_ = lined_up(np.array([[1.0, 10], [2, 20], [3, 30], [np.nan, 40]]), np.array([2, -1]), [0], [1], span=2)
    check("lined up by hand", a_ == [1.0, 2.0, 3.0, None, None] and n_ == [1, 1, 1, 0, 0] and c_ == [10.0, 20.0, 30.0, None, None]
          and window_mean(a_, n_, c_, 2, -2, 0) == [1.5, 15.0, 2] and window_mean(a_, n_, c_, 2, 1, 3) == [None, None, 0])
    w = out["energy_per_step"]["sets"]["rollouts that neither run away nor stop"]["windows"]
    check("energy per step: +0.2 K per atom and step for the others in every window after the first step",
          all(abs(w[k]["total"][0] - 0.2) < 1e-9 for k in w) and list(w) == ["steps 0 to 0", "steps 1 to 23", "steps 24 to 124", "steps 125 to 199"])
    wr = out["energy_per_step"]["sets"]["runaways, before the climb starts"]["windows"]
    check("energy per step: 0 for the runaways before the climb (the early rise that came back sums to 0)", all(abs(v["total"][0]) < 1e-9 for v in wr.values() if v["total"][2])
          and wr["steps 125 to 199"]["total"] == [None, None, 0] and wr["steps 1 to 23"]["total"][2] > 0)
    f = out["energy_per_step"]["first_step_against_the_exact_step"]["rollouts that neither run away nor stop"]
    all_ = out["one_step_from_a_true_state"]["sets"]["starts whose rollout does not run away"]["all atoms"]
    check("first step: kinetic part against the exact step equals part 1's, and total = kinetic + potential",
          abs(f["total"][0] - f["kinetic_against_the_exact_step"][0] - f["potential_against_the_exact_step"][0]) < 1e-9
          and abs(pooled_per_step((0.5 * (atom_terms(one_step_arrays(z4))[:, :, 3] - atom_terms(one_step_arrays(z4))[:, :, 1]).sum(1))[None], known["unit"], z4["molecule"],
                                  np.flatnonzero(~known["run"]), rng)[0] - all_["kinetic_energy_minus_exact_K"][0]) < 1e-9)
    check("pooled per step by hand: (1 + 3 + 5) eV over 1.5 kB x (2 x 2 + 1 x 4) atoms",
          abs(pooled_per_step(np.array([[1.0, 5.0], [3.0, np.nan]]), 1.5 * KB * np.array([2, 4]), np.array(["a", "b"]), np.array([0, 1]), rng)[0] - 9 / (1.5 * KB * 8)) < 1e-9)
    b = out["runaways"]["before_anything_goes_wrong"]["all molecules"]
    check("molecules: 5 runaway molecules of 40, one of them with one start of three; pairs in 100 by hand",
          b["runaway_molecules"] == 5 and b["other_molecules"] == 35 and len(out["runaways"]["molecules_with_some_starts_running_away"]) == 1
          and sum(m_["starts_that_run_away"] for m_ in out["runaways"]["molecules"]) == int(known["run"].sum())
          and pairs_in_100([1, 2, 3], [2, 0]) == 100 * 4.5 / 6 and pairs_in_100([np.nan], [1]) is None)
    hi, lo = truth_bond_range(z4)
    check("bond range of the true trajectory is at least 1 at its largest and at most 1 at its smallest", (hi[np.isfinite(hi)] >= 1).all() and (lo[np.isfinite(lo)] <= 1).all())
    bad = dict(z9)
    bad["state_kinetic_eV"] = z9["state_kinetic_eV"] * 1.01
    check("a file whose kinetic energy does not match is reported", not file_checks(z4, bad, one_step_arrays(z4), atom_terms(one_step_arrays(z4)))["kinetic_energy_at_the_start_agrees"])
    # one step of other models, from the files of the two one-step scripts
    present = z4["numbers"] > 0
    q0, p0, Gq, Gp = z4["truth_q"][0], z4["truth_p"][0], z4["truth_q"][1], z4["truth_p"][1]
    Fq, Fp = Gq + z4["model_dq"][1], Gp + z4["model_dp"][1]
    S = len(present)
    VG = np.linspace(-3.0, -1.0, S)
    VF = VG + 2.0 * known["unit"]                                                       # the model's state: potential 2 K per atom above the exact state's
    Fp_bad, VF_bad = Fp.copy(), VF.copy()
    Fp_bad[0, 0, 0], VF_bad[1] = np.nan, np.nan                                         # start 0: no model state; start 1: no potential energy
    m = {"numbers": z4["numbers"], "split": z4["split"], "molecule": z4["molecule"], "q0": q0, "p0": p0, "q_8": Fq, "p_8": Fp, "q_16": Fq, "p_16": Fp_bad}
    e = {"q_8": Gq, "p_8": Gp, "potential_eV_8": VG, "model_potential_eV_8": VF, "q_16": Gq, "p_16": Gp, "potential_eV_16": VG, "model_potential_eV_16": VF_bad}
    pub = published_models(m, e, np.random.default_rng(0))
    ref = out["one_step_from_a_true_state"]["sets"]["all starts"]["all atoms"]
    w8, en8 = pub["8 fs"]["sets"]["all starts"]["all atoms"], pub["8 fs"]["energy_of_the_models_state_minus_the_exact_states_K"]["all starts"]
    check("other models: the same numbers as part 1 from the same states; potential +2 K; total = kinetic + potential",
          list(pub) == ["8 fs", "16 fs"] and all(abs(w8[k][0] - ref[k][0]) < 1e-9 * max(1.0, abs(ref[k][0])) for k in ref if isinstance(ref[k], list))
          and abs(en8["potential"][0] - 2.0) < 1e-9 and abs(en8["total"][0] - en8["kinetic"][0] - 2.0) < 1e-9
          and abs(en8["kinetic"][0] - w8["kinetic_energy_minus_exact_K"][0]) < 1e-9 and en8["starts"] == S)
    w16 = pub["16 fs"]
    check("other models: a start without a model state is left out of everything, one without a potential energy only of the energies",
          w16["starts_left_out_because_the_model_returned_no_number"] == [0] and w16["starts_without_a_potential_energy"] == [1]
          and w16["sets"]["all starts"]["all atoms"]["starts"] == S - 1 and w16["energy_of_the_models_state_minus_the_exact_states_K"]["all starts"]["starts"] == S - 2)
    own = own_models({"numbers": z4["numbers"], "split": z4["split"], "molecule": z4["molecule"], "q0": q0, "p0": p0, "q_exact": Gq, "p_exact": Gp,
                      "potential_eV_exact": VG, "labels": np.array(["full", "tenth_s0"]), "q_full": Fq, "p_full": Fp, "potential_eV_full": VF,
                      "q_tenth_s0": Gq, "p_tenth_s0": 0.9 * np.where(present[:, :, None], Gp, 0.0), "potential_eV_tenth_s0": VG}, np.random.default_rng(0))
    check("our own models: read by label; a model that answers 0.9 of the true momentum reads 90",
          list(own) == ["full", "tenth_s0"] and abs(own["tenth_s0"]["sets"]["all starts"]["hydrogens"]["speed_answered_for_a_true_100"][0] - 90) < 1e-9
          and abs(own["full"]["sets"]["all starts"]["all atoms"]["lean"][0] - ref["lean"][0]) < 1e-9)
    print("ALL PASS" if ok else "A TEST FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r04")
    ap.add_argument("--r09")
    ap.add_argument("--out")
    ap.add_argument("--one_step_published", nargs=2, metavar=("MODEL_STATES", "EXACT_STATES"))
    ap.add_argument("--one_step_own", metavar="FILE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    modes = [bool(args.r04 or args.r09), bool(args.one_step_published), bool(args.one_step_own)]
    if sum(modes) != 1 or not args.out or (modes[0] and not (args.r04 and args.r09)):
        ap.error("give --out and exactly one of: --r04 with --r09, --one_step_published, --one_step_own")
    if os.path.exists(args.out):
        sys.exit(f"{args.out} exists; nothing is overwritten")
    if not modes[0]:
        rng = np.random.default_rng(args.seed)
        if args.one_step_published:
            with np.load(args.one_step_published[0], allow_pickle=False) as f:
                m = {k: f[k] for k in f.files}
            with np.load(args.one_step_published[1], allow_pickle=False) as f:
                e = {k: f[k] for k in f.files}
            out = {"models": published_models(m, e, rng), "sources": [os.path.abspath(p) for p in args.one_step_published]}
        else:
            with np.load(args.one_step_own, allow_pickle=False) as f:
                out = {"models": own_models({k: f[k] for k in f.files}, rng), "sources": [os.path.abspath(args.one_step_own)]}
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        write_json(out, args.out)
        for name, one in out["models"].items():
            print_one_step(name, one)
        print("wrote", args.out)
        return
    with np.load(args.r04, allow_pickle=False) as f:
        z4 = {k: f[k] for k in R04_KEYS}
    with np.load(args.r09, allow_pickle=False) as f:
        z9 = {k: f[k] for k in R09_KEYS}
    out = analyse(z4, z9, args.seed)
    out["sources"] = {"r04": os.path.abspath(args.r04), "r09": os.path.abspath(args.r09)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_json(out, args.out)
    for k, v in out["checks"].items():
        if isinstance(v, bool):
            print(f"check: {k.replace('_', ' ')}  {'PASS' if v else 'FAIL'}")
    print_one_step("one step", out["one_step_from_a_true_state"])
    for sname, v in out["energy_per_step"]["sets"].items():
        print(f"energy per step, {sname}: " + "; ".join(f"{k} {w['total'][0]:+.3f} K" for k, w in v["windows"].items() if w["total"][0] is not None))
    cl = out["runaways"]["start_of_the_climb"]
    print(f"runaways: {out['runaways']['runaways']} of {out['runaways']['rollouts']}; the climb starts at {cl['starts_at_fs']['median']:.0f} fs (median), "
          f"{cl['starts_at_fs']['earliest']:.0f} to {cl['starts_at_fs']['latest']:.0f} fs; time between limits {cl['time_between_limits_fs']}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
