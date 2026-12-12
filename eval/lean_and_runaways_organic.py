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
                                    In every case: kinetic energy of F - kinetic energy of G = mistake energy x (1 - 2 lean),
                                    and speed answered = 100 x (1 - lean x mistake energy / true kinetic energy).
  What a lean of 1 does NOT show. The values above say what each kind of answer gives; the reverse does not hold.
    - A fit that minimises the squared mistake has lean exactly 1, whatever it has learned, when four things hold:
      its answer can be rescaled freely (a model that predicts the momentum itself, with a linear last layer; for a
      model that predicts the CHANGE of momentum the same holds for the change, not for the momentum); training has
      reached the minimum of the plain squared mistake (stopping early or weight decay move it); the sum is over all
      the fitted atoms (not one kind, one half or some of the starts); and the data are the fitted data. The models
      are trained on the squared mistake of momentum / sqrt(mass), which is the weighting used here. So on seen
      molecules a lean near 1 is what the training alone leads one to expect (R04's seen starts are new states of
      seen molecules, so not exactly). A clear departure from 1 would be the news there. The information is in the
      unseen molecules, in the size of the mistake energy, and in the two halves below.
    - A fixed share of the truth plus an unrelated mistake gives any lean between 0 and 1 / (1 - a).
    - The lean of a pool of atoms is the mean of its parts' leans weighted by their mistake energy.
  Sets of starts: all; seen and unseen molecules; the colder and the hotter half of the starts (temperature of the
  true start, a property of the input); and starts whose rollout runs away or not. The last two sets are chosen by
  what the model did later, which can shift the lean by itself: read them with that in mind.
  Uncertainty: molecules are drawn again with replacement (their starts stay together); the spread of the
  result over the draws is given as "+-" (one standard deviation: a value two spreads away is still unremarkable).
  Easy and hard atoms of one kind: an atom is ranked by its squared momentum mistake / mass averaged over the
  OTHER starts of its molecule (never the start that is measured), and is "hard" if that is above the median of
  the atoms of its kind in the same molecule ("easy" otherwise, so every molecule gives both halves the same
  number of atoms, or one more easy atom). The measures above are then taken separately for the two halves, on
  the starts that were left out of the ranking. The ranking is by the absolute mistake: whether the hard half
  answers a lower speed also depends on its true kinetic energy, which is given. What the halves can show:
  whether, inside a molecule, the atoms of one kind with the larger mistakes on other starts differ in lean or in
  speed answered. They cannot compare hard and easy molecules (both halves hold the same molecules; the sets do
  that). A ranking from one or two other starts is rough: "the two halves read the same" means little unless
  their mistake energies clearly differ. An atom's half is decided per start; atoms with equal rank, and a kind
  with a single atom, go to "easy"; "heavier atoms" pools carbon, nitrogen and oxygen.

Part 2. The energy one step adds (R09: the total energy of the model's state is saved at every step, and exact
dynamics keeps it, so the change from one state to the next is the mistake of that one step in energy). Per
set of rollouts and per window of steps, in kelvin per atom and step: total, kinetic and potential. Only the
total is the model's mistake: kinetic and potential are changes along the model's path and include the natural
exchange between the two. The first step starts from a true state; there the kinetic change is also given against
the exact step (R04), and the rest of the total change is the potential part (it includes whatever the exact step
itself does not keep; eval/one_step_own_organic.py's check 2 measures that).

Part 3. Runaways (total energy more than 500 K per atom above the start at the last followed step, as in
eval/direct_measures_organic.py).
  a. the molecules: formula, atoms, seen or unseen, how many of the starts run away;
  b. is a runaway molecule (a molecule of which at least one start runs away) different before anything has
     gone wrong (its size, its elements, the temperature of its starts, the model's one-step mistake from the
     true start)? Per measure: the median over the runaway molecules, over the others, and of 100 pairs (one
     runaway molecule, one other) in how many the runaway's value is the larger (50 = no difference; with a
     dozen runaway molecules, values between about 30 and 70 are what chance gives);
  c. the start of the climb. Many rollouts lose energy first, so the climb is counted from the rollout's own
     lowest energy, not from its start: the start of the climb is the first saved state from which the energy
     stays more than 50 K per atom above that lowest value. Then the time from 50 to 100, 100 to 200 and 200 to
     400 K above the lowest value (equal times: the energy doubles at a fixed rate; times that double: it rises
     at a fixed rate). An energy that doubles at a fixed rate has no sharp start: "before the climb" means
     "before 50 K", and the lined-up curves of d show whether the rise was under way earlier. A single low
     state followed by a long level stretch more than 50 K above it puts the start at that low state, and the
     lowest of several hundred noisy values lies below the typical level, which mostly moves the first interval:
     every runaway's own times are written next to the medians. Counted as well: the other rollouts that end
     more than 500 K above their own lowest energy (they are not runaways by the rule above, which counts from
     the start);
  d. everything R09 saved, lined up on the start of the climb (48 steps before to 48 after): energy, kinetic and
     potential change per step, the longest and shortest bond against the range the true trajectory of the same
     start shows in 192 fs, the closest pair of atoms, the speed and displacement answered for a true 100 from
     the model's own state (as R09 saved them: for the heavier atoms without the masses, unlike part 1), the
     size of the mistake and how alike it is to the mistake one step before. A measure of a STEP is placed at
     the state the step ends in: offset 0 is the step that first took the energy over the limit, and "just
     before" (offsets -16 to -1) holds only steps that ended before the climb. Next to every runaway value: the
     mean over the rollouts that neither run away nor stop, at the same steps. The measures against an exact step
     exist at 2 of every 16 steps after the first 32, so at each offset a different few runaways are averaged:
     for those measures read the window means (long before, just before, just after), not the shape of the curve.

Checks. The two files must hold the same starts (otherwise the script stops and writes nothing). Printed with
PASS or FAIL, results written either way: the kinetic energy R09 saved at the start and after one step equals
the one computed here from R04.

One step of other models. Part 1, and the energy of the model's state against the exact state (total, kinetic,
potential; kelvin per atom, pooled as in part 2), can also be taken from files that hold one step of several
models from the same starts:
  --one_step_published MODEL_STATES EXACT_STATES   the two files of eval/one_step_published_organic.py (one step of
                                                   each published model, 1 to 64 fs, and the exact states)
  --one_step_own FILE                              the file of eval/one_step_own_organic.py (our own 8 fs models) or
                                                   of eval/one_step_own_water.py (our own water models)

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
ONSET_K = 50.0               # the climb starts at the first state from which the energy stays this far above the rollout's lowest energy (K per atom)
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
    [S, nmax, 3] with zeros where there is no atom; m [S, nmax] (1 where there is no atom; ASE's standard masses
    unless the arrays hold "masses"); use [S]: the model's step holds numbers for every atom of the start."""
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
    if "masses" in z4:                                       # a file that brings its own masses (water: i-PI's, which made its data)
        m = np.asarray(z4["masses"], float)
        assert m.shape == numbers.shape and (m[present] > 0).all(), "the masses of the file do not fit its atoms"
    else:
        m = masses_of(numbers)
    return {"q0": q0, "p0": p0, "Gq": Gq, "Gp": Gp, "Fq": Fq, "Fp": Fp, "m": np.where(present, m, 1.0), "use": use}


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
            "true_kinetic_energy_K": div(g["GG"], per_atom),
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
    out = {"atoms": int(mask[rows].sum()), "starts": int(len(rows)), "molecules": int((M[:, 0] > 0).sum())}
    if out["atoms"] == 0:
        return out
    value = measures(M.sum(0))
    spread = {k: np.nan for k in value}
    if len(M) > 1:
        drawn = measures(M[rng.integers(len(M), size=(draws, len(M)))].sum(1))
        spread = {k: (np.nanstd(v) if np.isfinite(v).sum() > 1 else np.nan) for k, v in drawn.items()}
    out.update({k: [float(value[k]), float(spread[k])] for k in value})
    return out


def hard_atoms(e2m, numbers, molecule, use):
    """e2m [S, nmax]: every atom's squared momentum mistake / mass; use [S]: the starts that have one. Returns
    rank [S, nmax]: the mean of e2m over the OTHER usable starts of the same molecule (NaN: no atom, or no other
    usable start, or the molecule's starts do not list the same atoms in the same order); hard, easy [S, nmax] bool:
    rank above / at or below the median over the atoms of the same kind (hydrogen, heavier) in the same start;
    and the number of usable starts without a rank."""
    S = len(numbers)
    assert S == len(molecule) == len(use)
    rank = np.full(e2m.shape, np.nan)
    for q in sorted(set(molecule.tolist())):
        rows = np.flatnonzero((molecule == q) & use)
        if len(rows) < 2 or not all(np.array_equal(numbers[rows[0]], numbers[r]) for r in rows):
            continue
        for r in rows:
            rank[r] = e2m[rows[rows != r]].mean(0)
    rank[numbers == 0] = np.nan
    hard, easy = np.zeros(e2m.shape, bool), np.zeros(e2m.shape, bool)
    for r in range(S):
        for kind in (numbers[r] == 1, numbers[r] > 1):
            got = kind & np.isfinite(rank[r])
            if got.any():
                med = np.median(rank[r][got])
                hard[r] |= got & (rank[r] > med)
                easy[r] |= got & (rank[r] <= med)
    return rank, hard, easy, int((use & ~np.isfinite(rank).any(1)).sum())


def part_one(z4, run, rng):
    """run [S] bool: the rollout from this start runs away (None: not known)."""
    numbers, split, molecule = z4["numbers"], z4["split"], z4["molecule"]
    a = one_step_arrays(z4)
    terms = atom_terms(a)
    use = a["use"]
    kinds = {"hydrogens": numbers == 1, "heavier atoms": numbers > 1, "all atoms": numbers > 0}
    sets = {"all starts": use, "seen molecules": use & (split == "train"), "unseen molecules": use & (split == "test")}
    present = numbers > 0
    T0 = (np.where(present, (a["p0"] ** 2).sum(-1) / a["m"], 0.0)).sum(1) / (3 * KB * present.sum(1))      # temperature of the true start (K)
    if use.sum() > 1:
        mid = np.median(T0[use])
        sets.update({"colder half of the starts": use & (T0 <= mid), "hotter half of the starts": use & (T0 > mid)})
    if run is not None:
        sets.update({"starts whose rollout runs away": use & run, "starts whose rollout does not run away": use & ~run})
    out = {"starts_left_out_because_the_model_returned_no_number": [int(s) for s in np.flatnonzero(~use)],
           "temperature_of_the_starts_K": {"median": float(np.median(T0[use])) if use.any() else None, "lowest": float(T0[use].min()) if use.any() else None,
                                           "highest": float(T0[use].max()) if use.any() else None}, "sets": {}}
    for sname, rows in sets.items():
        rows = np.flatnonzero(rows)
        if len(rows):
            out["sets"][sname] = {kname: report(terms, kmask, molecule, rows, rng) for kname, kmask in kinds.items()}
    e2m = terms[:, :, TERMS.index("ee")]
    rank, hard, easy, left_out = hard_atoms(e2m, numbers, molecule, use)
    rows = np.flatnonzero(use)
    out["easy_and_hard_atoms"] = {"usable_starts_without_a_ranking": int(left_out), "halves": {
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
    assert np.isfinite(dE[alive]).all(), "a followed state has no energy"
    assert all(alive[:last[s] + 1, s].all() for s in range(S)), "a rollout is followed again after it stopped"
    fin = dE[last, np.arange(S)]
    run = fin > RUNAWAY_K
    stopped = z9["broke_step"] >= 0
    lowest = np.array([np.nanmin(dE[:last[s] + 1, s]) for s in range(S)])               # at most 0: the start itself counts
    return {"done": done, "unit": unit, "alive": alive, "K": K, "P": P, "dE": dE, "last": last, "run": run, "stopped": stopped,
            "lowest": lowest, "rise": dE - lowest[None],
            "neither": ~run & ~stopped, "stride": float(z9["stride_fs"]), "N": N}


def climb_starts(r, limit):
    """Per rollout: the first saved state from which the energy stays more than `limit` above the rollout's own
    lowest energy; -1 for a rollout that is not a runaway."""
    return np.where(r["run"], onset_steps(r["rise"], r["last"], limit), -1)


def onset_steps(dE, last, limit):
    """dE [T, S]: energy above a reference (K per atom); last [S]: the last followed step. Per start: the first step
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
    climbed = (r["dE"][r["last"], np.arange(S)] - r["lowest"]) > RUNAWAY_K
    out = {"limit_K": RUNAWAY_K, "rollouts": int(S), "runaways": int(run.sum()), "stopped_without_running_away": int((~run & r["stopped"]).sum()),
           "neither": int(r["neither"].sum()),
           "not_runaways_that_end_more_than_the_limit_above_their_own_lowest_energy": [int(s) for s in np.flatnonzero(~run & climbed)]}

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
    if len(rows) == 0:
        out["start_of_the_climb"], out["lined_up_on_the_start_of_the_climb"] = None, None
        return out
    on = onset[rows]
    assert (on >= 1).all(), "a runaway without a start of its climb"
    low = r["lowest"][rows]
    cl = {"limit_K_above_the_rollouts_lowest_energy": ONSET_K,
          "lowest_energy_before_the_climb_K": {"median": float(np.median(low)), "lowest": float(low.min()), "each": [float(v) for v in low]},
          "starts_at_fs": {"earliest": float(on.min() * stride), "median": float(np.median(on) * stride), "latest": float(on.max() * stride),
                           "each": [float(v * stride) for v in on]},
          "with_other_limits_median_fs": {str(v): float(np.median(climb_starts(r, v)[rows]) * stride) for v in ONSET_OTHER}}
    cross = np.array([climb_starts(r, v) for v in CLIMB_K])[:, rows]                                        # [limits, runaways]
    full = (cross >= 0).all(0)
    cl["time_between_limits_fs"] = {f"{int(CLIMB_K[i])} to {int(CLIMB_K[i + 1])} K": float(np.median((cross[i + 1] - cross[i])[full]) * stride) if full.any() else None
                                    for i in range(len(CLIMB_K) - 1)}
    cl["runaways_that_pass_every_limit"] = int(full.sum())
    cl["each_runaway"] = [{"start": int(s), "molecule": str(molecule[s]), "lowest_energy_K": float(r["lowest"][s]),
                           "first_state_that_stays_above_fs": {str(int(v)): (float(cross[i, j] * stride) if cross[i, j] >= 0 else None) for i, v in enumerate(CLIMB_K)}}
                          for j, s in enumerate(rows)]
    out["start_of_the_climb"] = cl

    # d. lined up on the start of the climb
    def pad(x):                                            # a measure of the step from state k to k + 1, [done, S] -> [done + 1, S], placed at state k + 1
        return np.concatenate([np.full((1, S), np.nan), x], axis=0)
    hi, lo = truth_bond_range(z4)
    mH = masses_of(np.array([[1]]))[0, 0]
    Q = {"energy_above_the_start_K": r["dE"], "energy_above_its_lowest_K": r["rise"],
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
        assert X_.shape == (done + 1, S)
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
    assert all(np.shape(z4[k]) == np.shape(z9[k]) and np.array_equal(z4[k], z9[k]) for k in ("numbers", "molecule", "split")), \
        "the two files do not hold the same starts"
    r = rollout_arrays(z9)
    onset = climb_starts(r, ONSET_K)
    one, a, terms = part_one(z4, r["run"], rng)
    checks = file_checks(z4, z9, a, terms)
    return {"checks": checks, "one_step_from_a_true_state": one, "energy_per_step": part_two(z9, r, onset, a, terms, rng),
            "runaways": part_three(z4, z9, r, onset, a, terms, rng)}


def one_step_report(numbers, split, molecule, q0, p0, Gq, Gp, Fq, Fp, VG, VF, rng, masses=None):
    """Part 1 for one model, and the energy of its state against the exact state. q0, p0: the true starts; Gq, Gp:
    the exact states after the model's step length; Fq, Fp: the model's states (a start whose state is not a number
    is left out); VG, VF [S]: potential energy (eV) of the exact and of the model's state."""
    present = numbers > 0
    zero = np.where(present[:, :, None], 0.0, np.nan) * np.ones((1, 1, 3))
    z = {"numbers": numbers, "split": split, "molecule": molecule, "truth_q": np.stack([q0, Gq]), "truth_p": np.stack([p0, Gp]),
         "model_dq": np.stack([zero, np.asarray(Fq, float) - np.asarray(Gq, float)]), "model_dp": np.stack([zero, np.asarray(Fp, float) - np.asarray(Gp, float)])}
    if masses is not None:
        z["masses"] = masses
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
    present = m["numbers"] > 0
    for step in steps:                                      # the file of exact states names no starts: it must at least fit these
        assert e[f"q_{step}"].shape == m["q0"].shape and np.isfinite(e[f"q_{step}"][present]).all(), f"the exact states at {step} fs do not fit the starts"
    moved = np.linalg.norm(np.asarray(e[f"q_{steps[0]}"], float) - np.asarray(m["q0"], float), axis=-1)[present].max()
    assert moved < 0.25 * steps[0], (f"an atom of the exact state at {steps[0]} fs is {moved:.2f} A from its start (more than 250 A per ps): "
                                     "the two files do not hold the same starts in the same order")
    return {f"{step} fs": one_step_report(m["numbers"], m["split"], m["molecule"], m["q0"], m["p0"], e[f"q_{step}"], e[f"p_{step}"], m[f"q_{step}"], m[f"p_{step}"],
                                          e[f"potential_eV_{step}"], e[f"model_potential_eV_{step}"], rng) for step in steps}


def own_models(f, rng):
    """f: the arrays of the file of eval/one_step_own_organic.py (one exact state for all models: q_exact, ...) or of
    eval/one_step_own_water.py (models of several step lengths: step_fs per label and q_exact_<step>, ...; its own
    masses) -> {label: one_step_report}."""
    out = {}
    for i, lab in enumerate(f["labels"].tolist()):
        x = "exact" if "step_fs" not in f else "exact_%d" % int(f["step_fs"][i])
        assert "step_fs" not in f or float(f["step_fs"][i]) == int(f["step_fs"][i]), "a step length that is not a whole number of fs"
        out[str(lab)] = one_step_report(f["numbers"], f["split"], f["molecule"], f["q0"], f["p0"], f[f"q_{x}"], f[f"p_{x}"], f[f"q_{lab}"], f[f"p_{lab}"],
                                        f[f"potential_eV_{x}"], f[f"potential_eV_{lab}"], rng, masses=f["masses"] if "masses" in f else None)
    return out


def print_one_step(name, one):
    for sname, kinds in one["sets"].items():
        for kname, w in kinds.items():
            if "lean" not in w:
                continue
            print(f"{name}, {sname}, {kname}: for a true speed of 100 the model answers {w['speed_answered_for_a_true_100'][0]:.2f} +- "
                  f"{w['speed_answered_for_a_true_100'][1]:.2f}; lean {w['lean'][0]:.2f} +- {w['lean'][1]:.2f}; mistake energy {w['mistake_energy_K'][0]:.2f} K; "
                  f"kinetic energy against the exact step {w['kinetic_energy_minus_exact_K'][0]:+.2f} K")
    for kname, h in one["easy_and_hard_atoms"]["halves"].items():
        for x in ("easy", "hard"):
            w = h[x]
            if "lean" in w:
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
    """Made-up files in the layouts of R04 and R09. Every molecule has 3 starts and is a chain of atoms 1 A apart.
    kind: how the model's step is made ("noise": truth + a random mistake; "centre": the truth is the answer + a
    random part; "share": 0.9 x truth). Unseen molecules have twice the mistake of seen ones; every second atom
    has three times the mistake of its neighbours. The true trajectory has four frames: the start, the exact step,
    every bond 5% longer, every bond 10% shorter."""
    S, nmax = 3 * n_mol, 12
    numbers = np.zeros((S, nmax), np.int32)
    molecule = np.array([f"mol{i:02d}" for i in range(n_mol) for _ in range(3)])
    split = np.array(["train" if i < n_mol // 2 else "test" for i in range(n_mol) for _ in range(3)])
    for i in range(n_mol):
        n = int(rng.integers(8, nmax + 1))
        row = np.array([6, 8, 7][: 1 + i % 3] + [6] * 2 + [1] * (n - 3 - i % 3))
        numbers[3 * i:3 * i + 3, :n] = row
    present = numbers > 0
    m = np.where(present, masses_of(numbers), 1.0)
    hard = (np.arange(nmax)[None] % 2 == 0) & present
    q = np.full((4, S, nmax, 3), np.nan)
    p = np.full((4, S, nmax, 3), np.nan)
    chain = np.zeros((S, nmax, 3))
    chain[:, :, 0] = np.arange(nmax)[None]
    centre = rng.uniform(-5, 5, size=(S, 1, 3))
    q0 = chain + 0.02 * rng.normal(size=chain.shape)
    p0 = rng.normal(size=chain.shape) * np.sqrt(m * 0.03)[:, :, None]
    size = (np.sqrt(m * 0.03) * np.where(hard, 0.45, 0.15) * np.where(split == "test", 2.0, 1.0)[:, None])[:, :, None]
    if kind == "centre":
        Fp = p0 * 0.8 + rng.normal(size=p0.shape) * np.sqrt(m * 0.01)[:, :, None]
        Gp = Fp + rng.normal(size=p0.shape) * size
    else:
        Gp = p0 * 0.8 + rng.normal(size=p0.shape) * np.sqrt(m * 0.01)[:, :, None]
        Fp = 0.9 * Gp if kind == "share" else Gp + rng.normal(size=p0.shape) * size
    Gq = q0 + 0.005 * rng.normal(size=q0.shape)
    Fq = Gq + 0.01 * rng.normal(size=q0.shape)
    for k, (a, b) in enumerate(((q0, p0), (Gq, Gp), (1.05 * q0, p0), (0.9 * q0, p0))):
        q[k][present], p[k][present] = (a + centre)[present], b[present]
    dq, dp = np.full(q.shape, np.nan, np.float32), np.full(q.shape, np.nan, np.float32)
    dq[0][present], dp[0][present] = 0, 0
    dq[1][present], dp[1][present] = (Fq - Gq)[present], (Fp - Gp)[present]
    z4 = {"numbers": numbers, "split": split, "molecule": molecule, "stride_fs": np.array(8.0), "truth_q": q, "truth_p": p, "model_dq": dq, "model_dp": dp}

    N = present.sum(1)
    unit = 1.5 * KB * N
    Fp32 = np.where(present[:, :, None], np.nan_to_num(p[1]) + np.nan_to_num(dp[1].astype(float)), 0.0)
    K = np.zeros((steps + 1, S))
    K[0] = (np.where(present, (p0 ** 2).sum(-1) / m, 0.0)).sum(1) / 2
    K[1:] = ((Fp32 ** 2).sum(-1) / m * present).sum(1) / 2
    run = np.zeros(S, bool)
    run[3 * (n_mol - 4):] = True                                                        # the last four molecules: every start runs away
    run[3 * (n_mol - 5)] = True                                                         # one more molecule: one start of three
    onset = np.where(run, 33 + 8 * (np.arange(S) % 5), -1)
    cooled = np.where(run & (np.arange(S) % 2 == 0), 125.0, 0.0)                        # every second runaway loses 125 K per atom before it climbs
    k = np.arange(steps + 1)[:, None]
    rel = np.where(k < onset[None], -cooled[None] * k / np.maximum(onset[None] - 1, 1), -cooled[None] + 60.0 * 2.0 ** ((k - onset[None]) / 10.0))
    rel = np.where(run[None], rel, 0.2 * k)                                             # the others: +0.2 K per atom and step
    alive = np.ones((steps + 1, S), bool)
    broke = np.full(S, -1)
    s_stop = 3 * (n_mol - 1)                                                            # one runaway is stopped at step 150
    alive[151:, s_stop], broke[s_stop] = False, 150
    s_dip = 3 * (n_mol - 2) + 1                                                         # one runaway is above the limit early, then below again
    rel[5:9, s_dip] += 80.0
    s_quiet = 0                                                                         # one rollout stops at step 100 without running away (+3 K per step)
    rel[:, s_quiet] = 3.0 * k[:, 0]
    alive[101:, s_quiet], broke[s_quiet] = False, 100
    E = (K[0])[None] + rel * unit[None]
    P, Kf = E - K, K.copy()
    P[~alive], Kf[~alive] = np.nan, np.nan
    step = np.arange(steps)[:, None]
    meas = ((step < 32) | ((step % 16) < 2)) & alive[:-1] & alive[1:]
    climbing = run[None] & (step >= onset[None] - 1)                                    # the step from state onset - 1 is the first that adds energy

    def two(h, x):                                                                      # [steps, S, 2]: hydrogens, heavier atoms; NaN where not measured
        return np.where(meas[:, :, None], np.stack([h, x], axis=-1), np.nan)
    share = two(np.where(climbing, 1.20, np.where(run[None], 0.97, 0.98)), np.where(climbing, 1.19, np.where(run[None], 0.96, 0.97)))
    one = np.ones((steps, S))
    lags = np.array([0.5, 0.3, 0.1])[None, None, :, None]
    alike = np.where(meas[:, :, None, None], lags + np.array([0.0, 0.05])[None, None, None, :], np.nan)
    bond = np.where(run[None], 1.05 * (1.0 + 0.001 * np.clip(k - onset[None], 0, None)), 1.0)
    z9 = {"steps_done": np.array(steps), "stride_fs": np.array(8.0), "numbers": numbers, "split": split, "molecule": molecule, "alive_at": alive,
          "broke_step": broke, "state_potential_eV": P, "state_kinetic_eV": Kf, "state_bond_ratio_longest": np.where(alive, bond, np.nan),
          "state_bond_ratio_shortest": np.where(alive, 0.45, np.nan), "state_closest_pair_A": np.where(alive, 1.0, np.nan),
          "mistake_position_A": two(0.01 * one, 0.004 * one), "mistake_momentum": two(0.02 * one, 0.05 * one),
          "share_of_true_momentum": share, "share_of_true_displacement": share - 0.5,
          "alike_position": alike + 0.2, "alike_momentum": alike}
    return z4, z9, {"run": run, "onset": onset, "hard": hard, "s_stop": s_stop, "s_dip": s_dip, "s_quiet": s_quiet, "unit": unit, "cooled": cooled, "rel": rel,
                    "alive": alive, "meas": meas}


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
    check("one atom by hand: speed 66.67, change 50, displacement 50, lean 1.5, mistake energy, true kinetic energy and kinetic change",
          abs(v["speed_answered_for_a_true_100"] - 200 / 3) < 1e-9 and abs(v["change_of_momentum_answered_for_a_true_100"] - 50) < 1e-9
          and abs(v["displacement_answered_for_a_true_100"] - 50) < 1e-9 and abs(v["lean"] - 1.5) < 1e-12
          and abs(v["mistake_energy_K"] - 1.0 / per) < 1e-9 and abs(v["kinetic_energy_minus_exact_K"] - (-2.0 / per)) < 1e-9
          and abs(v["true_kinetic_energy_K"] - 4.5 / per) < 1e-9 and abs(v["true_velocity_A_per_ps"] - 1.5 * VEL) < 1e-9 and abs(v["true_displacement_A"] - 0.2) < 1e-12
          and abs(v["mistake_velocity_A_per_ps"] - np.sqrt(2) / 2 * VEL) < 1e-9 and abs(v["mistake_position_A"] - np.sqrt(0.02)) < 1e-12)

    res = {}
    for kind in ("noise", "centre", "share"):
        z4, z9, known = made_up(np.random.default_rng(2), kind=kind)
        res[kind] = (analyse(z4, z9), z4, z9, known)
    for kind, (out, z4, z9, known) in res.items():
        one = out["one_step_from_a_true_state"]
        allv = one["sets"]["all starts"]
        every = [w for sets in one["sets"].values() for w in sets.values()] + [h[x] for h in one["easy_and_hard_atoms"]["halves"].values() for x in h]
        check(f"{kind}: kinetic change = mistake energy x (1 - 2 lean), and speed = 100 x (1 - lean x mistake energy / true kinetic energy), everywhere",
              all(abs(w["kinetic_energy_minus_exact_K"][0] - w["mistake_energy_K"][0] * (1 - 2 * w["lean"][0])) < 1e-6 * abs(w["mistake_energy_K"][0])
                  and abs(w["speed_answered_for_a_true_100"][0] - 100 * (1 - w["lean"][0] * w["mistake_energy_K"][0] / w["true_kinetic_energy_K"][0])) < 1e-6
                  for w in every) and len(every) == 7 * 3 + 4)
        check(f"{kind}: the checks between the two files pass", out["checks"]["kinetic_energy_at_the_start_agrees"] and out["checks"]["kinetic_energy_after_one_step_agrees"])
        lean, sp = allv["all atoms"]["lean"], allv["hydrogens"]["speed_answered_for_a_true_100"]
        h = one["easy_and_hard_atoms"]["halves"]["hydrogens"]
        if kind == "noise":
            check("noise: lean 0 within 4 spreads, spread below 0.1; speed answered 100 within 4 spreads", abs(lean[0]) < 4 * lean[1] and lean[1] < 0.1 and abs(sp[0] - 100) < 4 * sp[1])
            se, un = one["sets"]["seen molecules"]["all atoms"], one["sets"]["unseen molecules"]["all atoms"]
            check("noise: unseen molecules (made with twice the mistake) have about four times the mistake energy of seen ones; 20 molecules each",
                  3 < un["mistake_energy_K"][0] / se["mistake_energy_K"][0] < 5 and se["molecules"] == 20 and un["molecules"] == 20 and se["starts"] == 60)
            co, ho = one["sets"]["colder half of the starts"]["all atoms"], one["sets"]["hotter half of the starts"]["all atoms"]
            check("noise: the colder and hotter halves split the starts in two, and the hotter half has the larger true kinetic energy",
                  co["starts"] + ho["starts"] == 120 and abs(co["starts"] - ho["starts"]) <= 1 and ho["true_kinetic_energy_K"][0] > co["true_kinetic_energy_K"][0])
        if kind == "centre":
            check("centre: lean 1 within 4 spreads, spread below 0.1; speed answered below 100", abs(lean[0] - 1) < 4 * lean[1] and lean[1] < 0.1 and sp[0] < 100 - 4 * sp[1])
            check("centre: the ranking finds the atoms with the larger mistake (hard half: mistake energy more than 3 times the easy half's)",
                  h["hard"]["mistake_energy_K"][0] > 3 * h["easy"]["mistake_energy_K"][0])
            check("centre: lean 1 in both halves, and the hard half answers a lower speed",
                  all(abs(h[x]["lean"][0] - 1) < 4 * h[x]["lean"][1] + 0.02 for x in ("easy", "hard"))
                  and h["hard"]["speed_answered_for_a_true_100"][0] < h["easy"]["speed_answered_for_a_true_100"][0] - 1)
        if kind == "share":
            check("share: speed answered 90 and lean 10 exactly", abs(sp[0] - 90) < 1e-4 and abs(lean[0] - 10) < 1e-3)
            check("share: the two halves answer the same speed", abs(h["hard"]["speed_answered_for_a_true_100"][0] - h["easy"]["speed_answered_for_a_true_100"][0]) < 1e-4)

    out, z4, z9, known = res["noise"]
    # the ranking: only other usable starts, and the median inside the start, per kind of atom
    e2m = np.array([[1.0, 5.0, 10.0, 20.0], [2.0, 7.0, 30.0, 12.0], [4.0, 100.0, 50.0, 70.0], [9.0, 9.0, 9.0, 9.0], [3.0, 1.0, 1.0, 1.0]])
    nums = np.array([[1, 1, 6, 8]] * 5)
    mol = np.array(["a", "a", "a", "b", "a"])
    rank, hard, easy, left = hard_atoms(e2m, nums, mol, np.array([True, True, True, True, False]))
    check("ranking by hand: mean of the other usable starts; hard = above the median of its kind inside the start; one start alone has no rank",
          np.allclose(rank[:3], [[3.0, 53.5, 40.0, 41.0], [2.5, 52.5, 30.0, 45.0], [1.5, 6.0, 20.0, 16.0]]) and np.isnan(rank[3:]).all() and left == 1
          and np.array_equal(hard[:3], [[False, True, False, True], [False, True, False, True], [False, True, True, False]])
          and np.array_equal(easy[:3], ~hard[:3]) and not hard[3:].any() and not easy[3:].any())
    _, hard_t, easy_t, _ = hard_atoms(np.array([[1.0, 5.0, 3.0], [4.0, 4.0, 9.0], [4.0, 4.0, 2.0]]), np.array([[1, 1, 1]] * 3), np.array(["a"] * 3), np.ones(3, bool))
    check("ranking: atoms with the same rank as the median are easy (start 0: ranks 4, 4, 5.5)", np.array_equal(hard_t[0], [False, False, True]) and np.array_equal(easy_t[0], [True, True, False]))
    rank2, _, _, left2 = hard_atoms(e2m[:3], np.array([[1, 1, 6, 8], [1, 6, 6, 8], [1, 1, 6, 8]]), np.array(["a", "a", "a"]), np.ones(3, bool))
    check("ranking: a molecule whose starts list different atoms is left out", np.isnan(rank2).all() and left2 == 3)
    big = e2m.copy()
    big[0] *= 1e6
    rank3, hard3, _, _ = hard_atoms(big, nums, mol, np.array([True, True, True, True, False]))
    check("ranking: the measured start's own mistake changes neither its rank nor its halves", np.array_equal(rank3[0], rank[0]) and np.array_equal(hard3[0], hard[0]))

    r = rollout_arrays(z9)
    onset = climb_starts(r, ONSET_K)
    run = known["run"]
    check("runaways and the start of the climb are found: after cooling first, after an early rise that came back, for a stopped rollout; none for the others",
          np.array_equal(r["run"], run) and np.array_equal(onset[run], known["onset"][run]) and (onset[~run] == -1).all()
          and r["last"][known["s_stop"]] == 150 and r["stopped"][known["s_stop"]] and not r["neither"][known["s_stop"]]
          and not r["neither"][known["s_quiet"]] and not r["run"][known["s_quiet"]] and np.allclose(r["lowest"][run], -known["cooled"][run])
          and r["neither"].sum() == len(run) - run.sum() - 1)
    check("onset by hand (the last time the energy is not above the limit, not the first time it is above)",
          np.array_equal(onset_steps(np.array([[0.0, 0, 0], [60, 60, 10], [10, 70, 70], [70, np.nan, 20], [80, 90, 51]]).reshape(5, 3), np.array([4, 4, 4]), 50.0), [3, 4, 4]))
    cl = out["runaways"]["start_of_the_climb"]
    check("time between limits for an energy that doubles every 10 steps, counted from each rollout's lowest energy: 64, 80, 80 fs",
          cl["time_between_limits_fs"] == {"50 to 100 K": 64.0, "100 to 200 K": 80.0, "200 to 400 K": 80.0} and cl["runaways_that_pass_every_limit"] == int(run.sum())
          and np.allclose(cl["lowest_energy_before_the_climb_K"]["each"], -known["cooled"][run]) and np.allclose(cl["starts_at_fs"]["each"], 8.0 * known["onset"][run])
          and cl["with_other_limits_median_fs"] == {"25.0": 8.0 * np.median(known["onset"][run]), "100.0": 8.0 * np.median(known["onset"][run]) + 64.0}
          and [c_["first_state_that_stays_above_fs"] for c_ in cl["each_runaway"]] == [{"50": 8.0 * o, "100": 8.0 * o + 64, "200": 8.0 * o + 144, "400": 8.0 * o + 224}
                                                                                    for o in known["onset"][run]]
          and [c_["start"] for c_ in cl["each_runaway"]] == list(np.flatnonzero(run)))
    rr = out["runaways"]
    check("the three sets of rollouts are counted, and a rollout that is no runaway but ends far above its own lowest energy would be named (none here)",
          rr["runaways"] == int(run.sum()) and rr["stopped_without_running_away"] == 1 and rr["neither"] == len(run) - int(run.sum()) - 1
          and rr["not_runaways_that_end_more_than_the_limit_above_their_own_lowest_energy"] == [])
    li = out["runaways"]["lined_up_on_the_start_of_the_climb"]
    M = li["measures"]
    t0 = SPAN
    rows, others = np.flatnonzero(run), np.flatnonzero(r["neither"])
    e, eh = M["energy_above_the_start_K"], M["energy_above_its_lowest_K"]
    check("lined up, energy above the lowest: 0 one step before the climb, 60 at its start, 120 ten steps later; above the start: lower by the cooling",
          abs(eh["runaways"][t0 - 1]) < 1e-6 and abs(eh["runaways"][t0] - 60) < 1e-6 and abs(eh["runaways"][t0 + 10] - 120) < 1e-6
          and abs(e["runaways"][t0] - (60 - known["cooled"][rows].mean())) < 1e-6 and e["runaways_with_a_value"][t0] == len(rows))
    check("lined up: the others are the rollouts that neither run away nor stop, at the same steps (+0.2 K per step)",
          abs(e["others_at_the_same_steps"][t0] - 0.2 * known["onset"][rows].mean()) < 1e-6 and li["others"] == len(others) and li["runaways"] == len(rows))
    tc = M["total_change_K_per_step"]
    want_before = np.mean([-known["cooled"][s] / (known["onset"][s] - 1) for s in rows])
    check("lined up, a measure of a step sits at the state the step ends in: the step that takes the energy over the limit is at offset 0 (+60 K), "
          "and 'just before' holds only the cooling steps",
          abs(tc["runaways"][t0] - 60) < 1e-6 and abs(tc["runaways"][t0 - 1] - want_before) < 1e-6 and abs(tc["just_before"][0] - want_before) < 1e-6
          and tc["runaways"][t0 - SPAN] is not None and abs(tc["others_at_the_same_steps"][t0] - 0.2) < 1e-6)
    sh, sx = M["speed_answered_for_a_true_100_hydrogens"], M["speed_answered_for_a_true_100_heavier_atoms"]
    n_meas = int(sum(known["meas"][known["onset"][s] - 1, s] for s in rows))
    check("lined up, a measure saved only at some steps: counted where it exists; hydrogens 97 before and 120 from the step that starts the climb, "
          "heavier atoms 96 and 119, the others 98 and 97",
          0 < n_meas < len(rows) and sh["runaways_with_a_value"][t0] == n_meas and abs(sh["runaways"][t0] - 120) < 1e-9
          and abs(sh["just_before"][0] - 97) < 1e-9 and abs(sh["just_after"][0] - 120) < 1e-9 and abs(sh["long_before"][0] - 97) < 1e-9
          and abs(sx["just_before"][0] - 96) < 1e-9 and abs(sx["just_after"][0] - 119) < 1e-9 and abs(sh["just_after"][1] - 98) < 1e-9 and abs(sx["just_after"][1] - 97) < 1e-9
          and abs(M["displacement_answered_for_a_true_100_hydrogens"]["just_after"][0] - 70) < 1e-9)
    mH = masses_of(np.array([[1]]))[0, 0]
    check("lined up: mistake sizes by kind of atom, the hydrogen velocity (momentum / mass), and 'like the one before' is the lag of one step",
          abs(M["position_mistake_A_hydrogens"]["just_before"][0] - 0.01) < 1e-12 and abs(M["position_mistake_A_heavier_atoms"]["just_before"][0] - 0.004) < 1e-12
          and abs(M["velocity_mistake_A_per_ps_hydrogens"]["just_before"][0] - 0.02 / mH * VEL) < 1e-9
          and abs(M["momentum_mistake_like_the_one_before_hydrogens"]["just_before"][0] - 0.5) < 1e-12
          and abs(M["momentum_mistake_like_the_one_before_heavier_atoms"]["just_before"][0] - 0.55) < 1e-12
          and abs(M["position_mistake_like_the_one_before_hydrogens"]["just_before"][0] - 0.7) < 1e-12)
    hi, lo = truth_bond_range(z4)
    lb, sb = M["longest_bond_against_the_longest_in_the_true_trajectory"], M["shortest_bond_against_the_shortest_in_the_true_trajectory"]
    check("bonds: the true trajectory's range is 1.05 and 0.9 for every start; the rollout's longest bond is read against 1.05, its shortest against 0.9",
          np.allclose(hi, 1.05) and np.allclose(lo, 0.9) and abs(lb["runaways"][t0 + 10] - 1.01) < 1e-9 and abs(lb["runaways"][t0 - 1] - 1.0) < 1e-9
          and abs(lb["others_at_the_same_steps"][t0] - 1 / 1.05) < 1e-9 and abs(sb["runaways"][t0] - 0.5) < 1e-9)
    a_, n_, c_ = lined_up(np.array([[1.0, 10], [2, 20], [3, 30], [np.nan, 40]]), np.array([2, -1]), [0], [1], span=2)
    check("lined up by hand", a_ == [1.0, 2.0, 3.0, None, None] and n_ == [1, 1, 1, 0, 0] and c_ == [10.0, 20.0, 30.0, None, None]
          and window_mean(a_, n_, c_, 2, -2, 0) == [1.5, 15.0, 2] and window_mean(a_, n_, c_, 2, 1, 3) == [None, None, 0])

    def by_hand(rows_, lo_, hi_, before_climb):                                         # plain loops over the made-up energies (K per atom)
        num = den = 0.0
        for s in rows_:
            for k in range(lo_, hi_):
                if known["alive"][k, s] and known["alive"][k + 1, s] and (not before_climb or k + 1 < known["onset"][s]):
                    num += (known["rel"][k + 1, s] - known["rel"][k, s]) * known["unit"][s]
                    den += known["unit"][s]
        return num / den if den else None
    sets = out["energy_per_step"]["sets"]
    w = sets["rollouts that neither run away nor stop"]["windows"]
    check("energy per step: +0.2 K per atom and step for the others in every window",
          all(abs(w[k]["total"][0] - 0.2) < 1e-9 for k in w) and list(w) == ["steps 0 to 0", "steps 1 to 23", "steps 24 to 124", "steps 125 to 199"])
    wr, wa = sets["runaways, before the climb starts"]["windows"], sets["all rollouts"]["windows"]
    spans = {"steps 0 to 0": (0, 1), "steps 1 to 23": (1, 24), "steps 24 to 124": (24, 125), "steps 125 to 199": (125, 200)}
    check("energy per step against plain loops: the runaways before their climb (the last step before it is left out), and all rollouts with the stopped ones",
          all((wr[k]["total"][0] is None and by_hand(rows, *spans[k], True) is None) or abs(wr[k]["total"][0] - by_hand(rows, *spans[k], True)) < 1e-9 for k in wr)
          and wr["steps 125 to 199"]["total"] == [None, None, 0] and wr["steps 1 to 23"]["total"][2] > 0 and wr["steps 1 to 23"]["total"][0] < 0
          and all(abs(wa[k]["total"][0] - by_hand(range(len(run)), *spans[k], False)) < 1e-6 * abs(wa[k]["total"][0]) for k in wa))
    f = out["energy_per_step"]["first_step_against_the_exact_step"]["all rollouts"]
    all_ = out["one_step_from_a_true_state"]["sets"]["all starts"]["all atoms"]
    check("first step: the kinetic part against the exact step is part 1's number for the same starts, and total = kinetic + potential",
          abs(f["total"][0] - f["kinetic_against_the_exact_step"][0] - f["potential_against_the_exact_step"][0]) < 1e-9
          and abs(f["kinetic_against_the_exact_step"][0] - all_["kinetic_energy_minus_exact_K"][0]) < 1e-9 and abs(all_["kinetic_energy_minus_exact_K"][0]) > 1.0
          and abs(f["total"][0] - by_hand(range(len(run)), 0, 1, False)) < 1e-9)
    check("pooled per step by hand: (1 + 3 + 5) eV over 1.5 kB x (2 x 2 + 1 x 4) atoms",
          abs(pooled_per_step(np.array([[1.0, 5.0], [3.0, np.nan]]), 1.5 * KB * np.array([2, 4]), np.array(["a", "b"]), np.array([0, 1]), rng)[0] - 9 / (1.5 * KB * 8)) < 1e-9)
    b = out["runaways"]["before_anything_goes_wrong"]["all molecules"]
    mols = out["runaways"]["molecules"]
    check("molecules: 5 runaway molecules of 40, one of them with one start of three; the climb is named only for runaways; pairs in 100 by hand",
          b["runaway_molecules"] == 5 and b["other_molecules"] == 35 and len(out["runaways"]["molecules_with_some_starts_running_away"]) == 1
          and sum(m_["starts_that_run_away"] for m_ in mols) == int(run.sum())
          and all((t is not None) == bool(run[3 * i + j]) for i, m_ in enumerate(mols) for j, t in enumerate(m_["climb_starts_at_fs"]))
          and mols[0]["group"] == "seen" and mols[-1]["group"] == "unseen"
          and pairs_in_100([1, 2, 3], [2, 0]) == 100 * 4.5 / 6 and pairs_in_100([np.nan], [1]) is None)
    bm = b["measures"]
    # part 3 b for one molecule, written out again: the last molecule (its three starts all run away)
    mrows = np.flatnonzero(z4["molecule"] == z4["molecule"][-1])
    pres = z4["numbers"][mrows] > 0
    mm = np.where(pres, masses_of(z4["numbers"][mrows]), 1.0)
    p0_, G_, F_ = (np.where(pres[:, :, None], x, 0.0) for x in (z4["truth_p"][0][mrows], z4["truth_p"][1][mrows], z4["truth_p"][1][mrows] + z4["model_dp"][1][mrows].astype(float)))
    T_by_hand = np.mean([(p0_[i] ** 2).sum(-1)[pres[i]].__truediv__(mm[i][pres[i]]).sum() / (3 * KB * pres[i].sum()) for i in range(3)])
    vmax = (np.sqrt(((F_ - G_) ** 2).sum(-1)) / mm)[pres].max() * VEL
    e_first = np.mean([known["rel"][1, s] - known["rel"][0, s] for s in mrows])
    feats = [m_ for m_ in mols if m_["molecule"] == str(z4["molecule"][-1])][0]
    only_last = analyse({k_: (v_[:, mrows] if k_.startswith(("truth", "model")) else (v_[mrows] if np.ndim(v_) else v_)) for k_, v_ in z4.items()},
                        {k_: (v_[mrows] if (np.ndim(v_) == 1 and len(v_) == len(run)) or k_ == "numbers" else (v_[:, mrows] if np.ndim(v_) >= 2 else v_)) for k_, v_ in z9.items()})
    one_mol = only_last["one_step_from_a_true_state"]
    check("one molecule by hand: the temperature of its starts (the middle one is the median), and the same file cut to that molecule still runs",
          feats["starts_that_run_away"] == 3 and abs(one_mol["temperature_of_the_starts_K"]["median"] - np.median(
              [(p0_[i] ** 2).sum(-1)[pres[i]].__truediv__(mm[i][pres[i]]).sum() / (3 * KB * pres[i].sum()) for i in range(3)])) < 1e-9
          and only_last["runaways"]["runaways"] == 3 and only_last["runaways"]["neither"] == 0)
    three = only_last["runaways"]["molecules_with_some_starts_running_away"] == [] and only_last["runaways"]["before_anything_goes_wrong"]["all molecules"]["runaway_molecules"] == 1
    bl = only_last["runaways"]["before_anything_goes_wrong"]["all molecules"]["measures"]
    check("one molecule by hand: temperature, largest velocity mistake of one atom and energy change of the first step in part 3 b",
          three and abs(bl["temperature_of_the_starts_K"]["median_runaway_molecules"] - T_by_hand) < 1e-9
          and abs(bl["largest_velocity_mistake_of_one_atom_A_per_ps"]["median_runaway_molecules"] - vmax) < 1e-6 * vmax
          and abs(bl["energy_change_of_the_first_step_K"]["median_runaway_molecules"] - e_first) < 1e-9)
    check("before anything goes wrong: the runaway molecules (all unseen here, made with twice the mistake) have the larger one-step mistake against every "
          "seen molecule (20 of the 35 others: about 79 of 100 pairs); inside the unseen molecules alone the difference is gone",
          65 < bm["mistake_energy_K"]["of_100_pairs_runaway_larger"] < 92 and bm["atoms"]["median_other_molecules"] >= 8
          and 20 < out["runaways"]["before_anything_goes_wrong"]["unseen molecules only"]["measures"]["mistake_energy_K"]["of_100_pairs_runaway_larger"] < 80)
    bad = dict(z9)
    bad["state_kinetic_eV"] = z9["state_kinetic_eV"] * 1.01
    check("a file whose kinetic energy does not match is reported", not file_checks(z4, bad, one_step_arrays(z4), atom_terms(one_step_arrays(z4)))["kinetic_energy_at_the_start_agrees"])
    other = dict(z9)
    other["molecule"] = np.roll(z9["molecule"], 3)
    short = {k_: (v_[:-3] if np.ndim(v_) == 1 and len(v_) == len(run) else v_) for k_, v_ in z9.items()}
    refused = 0
    for zz in (other, short):
        try:
            analyse(z4, zz)
        except AssertionError as err:
            refused += "do not hold the same starts" in str(err)
    check("files with other starts, or another number of starts, stop the script with a clear message", refused == 2)
    calm = {k_: (np.where(np.isfinite(v_), np.minimum(v_, z9["state_potential_eV"][0][None]), np.nan) if k_ == "state_potential_eV" else v_) for k_, v_ in z9.items()}
    quiet = analyse(z4, calm)
    check("a file without a runaway gives parts 1 and 2 and says there is no climb", quiet["runaways"]["runaways"] == 0 and quiet["runaways"]["start_of_the_climb"] is None
          and "starts whose rollout runs away" not in quiet["one_step_from_a_true_state"]["sets"])

    # one step of other models, from the files of the two one-step scripts
    present = z4["numbers"] > 0
    q0, p0, Gq, Gp = z4["truth_q"][0], z4["truth_p"][0], z4["truth_q"][1], z4["truth_p"][1]
    Fq, Fp = Gq + z4["model_dq"][1], Gp + z4["model_dp"][1]
    S = len(present)
    VG = np.linspace(-3.0, -1.0, S)
    VF = VG + 2.0 * known["unit"]                                                       # the model's state: potential 2 K per atom above the exact state's
    Fp_bad, VF_bad = Fp.copy(), VF.copy()
    Fp_bad[0, 0, 0], VF_bad[1] = np.nan, np.nan                                         # start 0: no model state; start 1: no potential energy
    G16q = Gq + 0.5                                                                     # another exact state for the second step length
    m = {"numbers": z4["numbers"], "split": z4["split"], "molecule": z4["molecule"], "q0": q0, "p0": p0, "q_8": Fq, "p_8": Fp, "q_16": G16q + 0.002, "p_16": Fp_bad}
    e = {"q_8": Gq, "p_8": Gp, "potential_eV_8": VG, "model_potential_eV_8": VF, "q_16": G16q, "p_16": Gp, "potential_eV_16": VG, "model_potential_eV_16": VF_bad}
    pub = published_models(m, e, np.random.default_rng(0))
    ref = out["one_step_from_a_true_state"]["sets"]["all starts"]["all atoms"]
    w8, en8 = pub["8 fs"]["sets"]["all starts"]["all atoms"], pub["8 fs"]["energy_of_the_models_state_minus_the_exact_states_K"]["all starts"]
    check("other models: the same numbers as part 1 from the same states; potential +2 K; total = kinetic + potential",
          list(pub) == ["8 fs", "16 fs"] and all(abs(w8[k][0] - ref[k][0]) < 1e-9 * max(1.0, abs(ref[k][0])) for k in ref if isinstance(ref[k], list))
          and abs(en8["potential"][0] - 2.0) < 1e-9 and abs(en8["total"][0] - en8["kinetic"][0] - 2.0) < 1e-9
          and abs(en8["kinetic"][0] - w8["kinetic_energy_minus_exact_K"][0]) < 1e-9 and en8["starts"] == S)
    w16 = pub["16 fs"]
    check("other models: every step length is read against its own exact state (position mistake 0.002 x sqrt(3) A at 16 fs)",
          abs(w16["sets"]["all starts"]["all atoms"]["mistake_position_A"][0] - 0.002 * np.sqrt(3)) < 1e-9)
    check("other models: a start without a model state is left out of everything, one without a potential energy only of the energies",
          w16["starts_left_out_because_the_model_returned_no_number"] == [0] and w16["starts_without_a_potential_energy"] == [1]
          and w16["sets"]["all starts"]["all atoms"]["starts"] == S - 1 and w16["energy_of_the_models_state_minus_the_exact_states_K"]["all starts"]["starts"] == S - 2)
    m1 = {"numbers": z4["numbers"], "split": z4["split"], "molecule": z4["molecule"], "q0": q0, "p0": p0, "q_1": Fq, "p_1": Fp}
    e1 = {"q_1": np.roll(Gq, 3, axis=0), "p_1": np.roll(Gp, 3, axis=0), "potential_eV_1": VG, "model_potential_eV_1": VF}
    try:
        published_models(m1, e1, np.random.default_rng(0))
        check("other models: exact states that belong to other starts are refused", False)
    except AssertionError as err:
        check("other models: exact states that belong to other starts are refused", "same starts" in str(err) or "do not fit" in str(err))
    own = own_models({"numbers": z4["numbers"], "split": z4["split"], "molecule": z4["molecule"], "q0": q0, "p0": p0, "q_exact": Gq, "p_exact": Gp,
                      "potential_eV_exact": VG, "labels": np.array(["full", "tenth_s0"]), "q_full": Fq, "p_full": Fp, "potential_eV_full": VF,
                      "q_tenth_s0": Gq, "p_tenth_s0": 0.9 * np.where(present[:, :, None], Gp, 0.0), "potential_eV_tenth_s0": VG}, np.random.default_rng(0))
    en_own = {k_: own[k_]["energy_of_the_models_state_minus_the_exact_states_K"]["all starts"] for k_ in own}
    check("our own models: read by label; a model that answers 0.9 of the true momentum reads 90; each model with its own potential energy (+2 K and 0)",
          list(own) == ["full", "tenth_s0"] and abs(own["tenth_s0"]["sets"]["all starts"]["hydrogens"]["speed_answered_for_a_true_100"][0] - 90) < 1e-9
          and abs(own["full"]["sets"]["all starts"]["all atoms"]["lean"][0] - ref["lean"][0]) < 1e-9
          and abs(en_own["full"]["potential"][0] - 2.0) < 1e-9 and abs(en_own["tenth_s0"]["potential"][0]) < 1e-12)
    no_h = np.where(z4["numbers"] == 1, 6, z4["numbers"])
    only = one_step_report(no_h, z4["split"], z4["molecule"], q0, p0, Gq, Gp, Fq, Fp, VG, VF, np.random.default_rng(0))
    try:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            print_one_step("no hydrogens", only)
        check("a file without hydrogens is reported and printed without an error", only["sets"]["all starts"]["hydrogens"]["atoms"] == 0)
    except Exception:  # noqa: BLE001
        check("a file without hydrogens is reported and printed without an error", False)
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
    print(f"runaways: {out['runaways']['runaways']} of {out['runaways']['rollouts']}" + ("" if cl is None else
          f"; lowest energy before the climb {cl['lowest_energy_before_the_climb_K']['median']:.0f} K (median); the climb starts at "
          f"{cl['starts_at_fs']['median']:.0f} fs (median), {cl['starts_at_fs']['earliest']:.0f} to {cl['starts_at_fs']['latest']:.0f} fs; "
          f"time between limits {cl['time_between_limits_fs']}"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
