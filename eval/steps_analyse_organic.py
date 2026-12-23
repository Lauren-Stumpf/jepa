"""
R15: the numbers that answer "does a model's error add up when its step is as long as one swing of a bond?".
See experiments/R15/card.md (the four predictions are written there, before any result).

Reads the true paths of R14 (eval/vib_run_organic.py truth) and one file per trained model written by
eval/steps_run_organic.py, and writes one JSON file. No model and no graphics card are needed here.

What is measured. For every bond of every start, from the true path alone (eval/vib_cycle_times.measure, the code
of R14): its kind (C-H, N-H, O-H, or a bond between heavier atoms), its cycle time, whether that cycle time is
well defined ("usable"), and for each model's step the number of steps the bond stays "in line" (lands within a
quarter of a cycle of the same place of its swing). Then, for every model:

  error of a bond's length   the bond's length in the model's rollout minus its true length at the same time.
  intact                     a rollout is used up to the last step at which every bond of the molecule is within
                             0.5 A of its true length (and is a number). After that the molecule has come apart in
                             the model and its errors would swamp every average; how many rollouts are still intact
                             at each step is reported beside every curve.
  typical error              the root mean square over bonds, start times and starts. How well it is known comes
                             from drawing the molecules again with replacement (the three states of one molecule
                             and its bonds are not independent of each other; different molecules are).

  prediction 1 (C-H, 12 fs) and 2 (N-H, 11 fs)
      near: usable bonds of the kind whose own cycle time is within 0.2 fs of the model's step;
      far:  those 0.5 fs or more away. After 10 steps of a model: D = typical error of near minus typical error
      of far, and the ratio near / far. The prediction is that D of the model in line is larger than D of the
      9 fs model and of the 15 fs model, with the SAME two groups of bonds in all three models.
      Statistic of the difference: D(in line) - the larger of D(9), D(15). Statistic of the ratio: the ratio of
      the model in line divided by the larger ratio of the two comparison models (added 22 Dec 2026, before any
      result: a model with a longer step has a larger error everywhere, which a difference inherits and a ratio
      does not). Each is read as held if above "no difference" by more than twice its uncertainty, failed if
      below by more than twice, undecided otherwise. The prediction's reading is the common reading of the two;
      if they differ it is undecided.
      No reading is given if, in one of the three models, fewer than 8 molecules have values of the near bonds
      or of the far bonds after the 10 steps (the uncertainty comes from drawing molecules again and is far too
      small with a handful of them), or if fewer than 9 in 10 of the rollouts that hold near bonds, or of those
      that hold far bonds, are still intact.
  prediction 3 (the error of one step grows smoothly with the step, no jump at 11 or 12 fs)
      typical error of C-H bond lengths after ONE step from true states, for the models that predict the momentum
      itself. On logarithmic axes a smooth curve (a parabola) is drawn through the 4, 8, 9, 15, 16 and 32 fs
      models. The 11 or 12 fs model is off the curve if it lies above OR below it by more than a factor of 1.15
      and by more than three times the largest distance of those six models from their own curve. (Below counts
      too: after one whole cycle a bond is back at its length, which could make a step of one cycle easier.)
      N-H bonds and the positions of the hydrogens are given beside it and are not the reading.
  prediction 4 (over 200 fs the 12 fs model is not worse in C-H bond length than the 15 fs model)
      the two models at the times both reach (60, 120, 180 fs), the same bonds, start times and starts, only
      where both rollouts are intact. Failed if the 12 fs model's typical error at 180 fs is larger by more than
      twice the uncertainty of the difference; held otherwise. If fewer than 9 in 10 of the rollouts that hold
      C-H bonds are intact at 180 fs in either model, the prediction has no verdict and the two shares are
      reported as they are (a model that comes apart more often is worse, and its survivors alone would hide it).
  by the starting place (Lauren, 10 Dec: start rollouts at different places of the swing)
      the error of a bond's length after k steps against the place of its swing at which the rollout started;
      "once" is the size of the part that goes up and down once per cycle of the starting place. This is a
      description and NOT evidence by itself: a model whose bonds all swing a little too slowly or too fast
      gives a "once" that grows with k too, with nothing adding up in line (checks/test_steps_measure.py shows
      it). Whether errors add up in line is read from the sizes of the errors: predictions 1 and 2, and the
      curves of the same bonds in the model in line and in the 9 and 15 fs models.
  curves   typical error against the number of steps, for each kind of bond as a whole; for the bonds in line
           with the model's own step for 8 steps or more and for 2 steps or fewer; and, the SAME bonds in every
           model, for the C-H bonds in line with a 12 fs step and the N-H bonds in line with an 11 fs step for 8
           steps or more. With each curve: how many of the rollouts that hold such bonds are still intact.

  the look at the fast C-H bonds (added 23 Dec 2026, AFTER the result; a question, not a prediction)
      In the 11 fs model the C-H bonds in line with its step for 8 steps or more (23 bonds) had a much larger
      error after 10 steps than the C-H bonds out of line with it. The look follows the same two groups of bonds
      (in line with an 11 fs step for 8 steps or more; for 2 steps or fewer) in the 9 and 15 fs models, with the
      statistic and the reading rules of predictions 1 and 2: the 11 fs model's gap minus the larger gap of the
      two comparison models, and the same as a ratio. The reading is after 10 steps; after 1, 5 and 20 steps the
      same numbers are given as a description, without a verdict. Because the group was picked for standing out
      in the 11 fs model, "held" here is a reason to test on new molecules and not a finding; and "undecided"
      does not close the question: the size of extra that would have shown (the statistic plus twice its
      uncertainty) is printed with the reading, and the card says how small it has to be.

Which reading counts: the one over all 42 molecules. The numbers for the 21 molecules never seen in training are
given beside it; they have half the molecules and are a check, not a second reading.

The 1 fs model that predicts the change of momentum is compared with the 1 fs model that predicts the momentum
itself and with nothing else (Lauren, 8 Dec). It is left out of predictions 1 to 4.

Tested on: R04's 126 starts (63 states of 21 molecules the models were trained on, 63 states of 21 molecules they
never saw). Every number is given for all 42 molecules and again for the 21 never seen.

  python eval/steps_analyse_organic.py --truth results/eval/r14/organic_truth.npz \
      --runs results/eval/r15/steps_*.npz --out results/eval/r15/steps.json --workers 16
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval import vibrations as vb  # noqa: E402
from eval import vib_cycle_times as ct  # noqa: E402

BROKEN_A = 0.5                    # a rollout is used while every bond is within this of its true length
NEAR_FS, FAR_FS = 0.2, 0.5        # predictions 1 and 2: cycle time within / at least this far from the step
STEP_CHECKED = 10                 # predictions 1 and 2: after this many steps
IN_LINE, OUT_OF_LINE = 8, 2       # curves and the starting-place table: steps in line "8 or more" / "2 or fewer"
JUMP = 1.15                       # prediction 3
CURVE_THROUGH = (4.0, 8.0, 9.0, 15.0, 16.0, 32.0)
MIN_MOLECULES = 8                 # predictions 1 and 2: molecules that hold the near bonds, and the far bonds
INTACT_SHARE = 0.9                # predictions 1, 2 and 4: share of rollouts that have to be intact where they are read
WAVE_STEPS = 20
LOOK = ("C-H", 11.0)                # the look of 23 Dec 2026: C-H bonds in line with an 11 fs step, in the 11 fs model against 9 and 15 fs
LOOK_ALSO_AFTER = (1, 5, 20)        # the look is read after STEP_CHECKED steps; these are given beside it as a description
HEAVY = "bond between heavier atoms"


def kind_of(name):
    """'C4-H1' -> 'C-H'; 'O1-C3' -> the bonds between heavier atoms (names of eval/vib_cycle_times.py)."""
    a, b = name.split("-")
    return f"{a[0]}-H" if b[0] == "H" else HEAVY


def clean(o):
    """Plain Python for JSON; values that are not numbers become null."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    return o


# ---------------------------------------------------------------- the bonds, from the true paths alone
def prepare_truth(z, steps_fs, start_times_fs, workers=1, log=print):
    """z: the arrays of the true-path file. steps_fs: the models' steps. Returns a dict with, per start, its bonds
    and true bond lengths, and one flat table of all bonds (a bond of start s has the rows T['rows'][s])."""
    times, numbers = np.asarray(z["times_fs"], float), z["numbers"]
    S = numbers.shape[0]
    dt = float(times[1] - times[0])
    i0 = int(np.argmin(np.abs(times)))
    assert abs(times[i0]) < 1e-9 and abs(dt - 1.0) < 1e-9
    jobs = []
    for s in range(S):
        n = int((numbers[s] > 0).sum())
        q, p = z["q"][:, s, :n], z["p"][:, s, :n]
        assert np.isfinite(q).all() and np.isfinite(p).all(), f"start {s}: the true path has values that are not numbers"
        jobs.append((s, times, q, p, numbers[s, :n], list(steps_fs)))
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            results = pool.map(ct._one, jobs)
    else:
        results = [ct._one(j) for j in jobs]
    molecules = [str(m) for m in z["molecule"]] if "molecule" in z else [str(s) for s in range(S)]
    split_of = [str(v) for v in z["split"]] if "split" in z else ["test"] * S
    mol_names = sorted(set(molecules))
    mol_index = {m: i for i, m in enumerate(mol_names)}
    T = {"S": S, "i0": i0, "times": times, "n": [], "bonds": [], "X": [], "rows": [], "molecules": mol_names,
         "molecule_never_seen": np.array([all(split_of[s] == "test" for s in range(S) if molecules[s] == m) for m in mol_names])}
    cols = {k: [] for k in ("start", "mol", "kind", "name", "cycle", "usable")}
    sil, place = [], []
    at = i0 + np.round(np.asarray(start_times_fs, float)).astype(int)
    first = 0
    for (s, rows), job in zip(results, jobs):
        _, _, q, p, zn, _ = job
        bonds = vb.find_bonds(q, zn)
        B = len(bonds)
        rows = [r for r in rows if r["is_bond"]]
        assert len(rows) == B and ct.names_with_neighbours(zn, bonds, np.zeros((0, 3), int)) == [r["name"] for r in rows], f"start {s}: the bonds are not those of the cycle-time code"
        T["n"].append(len(zn)); T["bonds"].append(bonds); T["rows"].append(slice(first, first + B))
        first += B
        if B == 0:
            T["X"].append(np.zeros((len(times), 0)))
            continue
        m = np.array([ct.MASS[int(v)] for v in zn])
        X = vb.values(q, bonds, []); V = vb.rates(q, p, m, bonds, [])
        T["X"].append(X)
        for b, r in enumerate(rows):
            per = r.get("cycle_time_fs")
            cols["start"].append(s); cols["mol"].append(mol_index[molecules[s]]); cols["kind"].append(kind_of(r["name"])); cols["name"].append(r["name"])
            cols["cycle"].append(per if per is not None else np.nan); cols["usable"].append(bool(r.get("usable", False)))
            sil.append([np.nan if v is None else v for v in r.get("steps_in_line", [None] * len(steps_fs))])
            if per is None or not np.isfinite(per):
                place.append([np.nan] * len(at)); continue
            L = vb.local_mean(X[:, [b]], dt, min(ct.WINDOW_CYCLES * per, ct.MAX_WINDOW_FS))[:, 0]
            place.append(list(vb.cycle_position(X[at, b], V[at, b], L[at], per)))
    T["start_mol"] = np.array([mol_index[molecules[s]] if len(T["bonds"][s]) else -1 for s in range(S)], int)     # -1: a start without a bond is in no molecule's count
    T.update({"start": np.array(cols["start"], int), "mol": np.array(cols["mol"], int), "kind": np.array(cols["kind"]), "name": np.array(cols["name"]),
              "cycle": np.array(cols["cycle"], float), "usable": np.array(cols["usable"], bool),
              "steps_in_line": np.array(sil, float).reshape(first, len(steps_fs)), "steps_fs": [float(v) for v in steps_fs],
              "place_at_start": np.array(place, float).reshape(first, len(at)).T, "start_times_fs": [float(v) for v in start_times_fs]})
    log(f"{S} starts, {len(mol_names)} molecules ({int(T['molecule_never_seen'].sum())} never seen in training), {first} bonds")
    return T


# ---------------------------------------------------------------- one model against the truth
def load_run(path):
    with np.load(path, allow_pickle=False) as f:
        r = {k: f[k] for k in f.files}
    r["checks"] = json.loads(str(r["checks"])); r["model"] = json.loads(str(r["model"])); r["step_fs"] = float(r["step_fs"]); r["path"] = path
    return r


def bond_errors(run, z, T):
    """Returns err [A, K + 1, bonds] (not a number once the rollout is no longer intact), intact [A, K + 1, S],
    one [single-step times, bonds] (error of each bond's length after one step from a true state) and the squared
    position errors after one step summed per molecule: {'hydrogens': (sum, count), 'heavier atoms': (sum, count)}."""
    RQ = run["roll_q0"][:, None] + run["roll_dq"].astype(np.float64)
    A, K1, S = RQ.shape[:3]
    assert S == T["S"], "the run does not hold all the starts of the true-path file"
    per = int(round(run["step_fs"])); i0 = T["i0"]
    numbers = z["numbers"]
    err = np.full((A, K1, len(T["kind"])), np.nan); intact = np.zeros((A, K1, S), bool)
    one = np.full((len(run["one_times_fs"]), len(T["kind"])), np.nan)
    M = len(T["molecules"])
    pos = {"hydrogens": [np.zeros(M), np.zeros(M)], "heavier atoms": [np.zeros(M), np.zeros(M)]}
    idx1 = i0 + np.round(run["one_times_fs"]).astype(int) + per
    mol_of_start = {}
    for s in range(S):
        rows, bonds, n = T["rows"][s], T["bonds"][s], T["n"][s]
        if len(bonds) == 0:
            continue
        mol_of_start[s] = int(T["mol"][rows][0])
        for a, ts in enumerate(run["start_times_fs"]):
            q = RQ[a, :, s, :n]
            idx = i0 + int(round(float(ts))) + per * np.arange(K1)
            e = vb.values(np.nan_to_num(q, nan=0.0), bonds, []) - T["X"][s][idx]
            ok = np.isfinite(q).all((1, 2)) & (np.abs(e) <= BROKEN_A).all(1)
            ok = np.logical_and.accumulate(ok)
            intact[a, :, s] = ok
            e[~ok] = np.nan
            err[a, :, rows] = e
        q1 = run["one_q"][:, s, :n]
        good = np.isfinite(q1).all((1, 2))
        e1 = vb.values(np.nan_to_num(q1, nan=0.0), bonds, []) - T["X"][s][idx1]
        e1[~good] = np.nan
        one[:, rows] = e1
        d2 = ((q1 - z["q"][idx1, s, :n]) ** 2).sum(-1)                         # [times, n]
        for name, sel in (("hydrogens", numbers[s, :n] == 1), ("heavier atoms", numbers[s, :n] > 1)):
            v = d2[good][:, sel]
            pos[name][0][mol_of_start[s]] += v.sum(); pos[name][1][mol_of_start[s]] += v.size
    return err, intact, one, pos


# ---------------------------------------------------------------- typical errors and how well they are known
def mol_sums(y, mask, mol, M):
    """y [..., bonds]; mask [bonds]. Per molecule: the sum of the squares of the values that are numbers and
    belong to the mask, and how many there are."""
    y = np.asarray(y, float)
    ok = np.isfinite(y) & mask
    lead = tuple(range(y.ndim - 1))
    ss = np.bincount(mol, weights=(np.where(ok, y, 0.0) ** 2).sum(lead), minlength=M)
    cnt = np.bincount(mol, weights=ok.sum(lead).astype(float), minlength=M)
    return ss, cnt


def typical(ss, cnt, D):
    """Root mean square from per-molecule sums over the molecules D['mols'], and its value in each drawing of
    D['draws'] (molecule indices [n_draws, m], each row one drawing of those molecules with replacement).
    Returns (value, values in the drawings, number of values, number of molecules that have a value)."""
    use, draws = D["mols"], D["draws"]
    total = cnt[use].sum()
    value = float(np.sqrt(ss[use].sum() / total)) if total > 0 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.sqrt(ss[draws].sum(1) / cnt[draws].sum(1))
    return value, d, int(total), int((cnt[use] > 0).sum())


def spread(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(d.std(ddof=1)) if len(d) > 10 else np.nan


def near_far(err_k, near, far, mol, M, D):
    """err_k [A, bonds] at one step. Typical error of near minus that of far, their ratio, and in every drawing
    the difference and the logarithm of the ratio."""
    vn, dn, cn, mn = typical(*mol_sums(err_k, near, mol, M), D)
    vf, df, cf, mf = typical(*mol_sums(err_k, far, mol, M), D)
    with np.errstate(divide="ignore", invalid="ignore"):
        ln_d = np.log(dn / df)
    ratio = vn / vf if np.isfinite(vn) and np.isfinite(vf) and vf > 0 else np.nan
    return {"near_A": vn, "far_A": vf, "near_values": cn, "far_values": cf, "near_molecules": mn, "far_molecules": mf,
            "difference_A": vn - vf, "difference_uncertainty_A": spread(dn - df),
            "ratio": ratio, "ratio_uncertainty_of_its_logarithm": spread(ln_d)}, dn - df, ln_d


def reading(stat, unc):
    """Above zero by more than twice the uncertainty: held; below by more than twice: failed; else undecided."""
    if not (np.isfinite(stat) and np.isfinite(unc)):
        return "no reading"
    return "held" if stat > 2 * unc else "failed" if stat < -2 * unc else "undecided"


def intact_share(intact, k, T, mols, bonds=None):
    """The share of rollouts still intact at step k, over the starts of the molecules `mols`; with `bonds` (a mask
    over the bonds), only over the starts that hold at least one such bond. intact [A, K + 1, S]."""
    use = np.isin(T["start_mol"], mols)
    if bonds is not None:
        has = np.zeros(T["S"], bool); has[np.unique(T["start"][bonds])] = True
        use &= has
    starts = np.flatnonzero(use)
    return float(intact[:, k, starts].mean()) if len(starts) and k < intact.shape[1] else np.nan


def prediction_in_line(E, I, T, kind, target_fs, controls, Dr, k=STEP_CHECKED):
    """Predictions 1 and 2. E: {step: err array}, I: {step: intact array} for the models that predict the momentum.
    near: usable bonds of the kind with a cycle time within NEAR_FS of the step; far: FAR_FS or more away."""
    sel = (T["kind"] == kind) & T["usable"]
    near = sel & (np.abs(T["cycle"] - target_fs) <= NEAR_FS)
    far = sel & (np.abs(T["cycle"] - target_fs) >= FAR_FS)
    return two_groups(E, I, T, kind, sel, near, far, target_fs, controls, Dr, k)


def look_in_line(E, I, T, kind, target_fs, controls, Dr, k=STEP_CHECKED):
    """A look decided AFTER the result of 23 Dec 2026 (experiments/R15/card.md, "The look at the fast C-H bonds").
    The same statistic and reading as predictions 1 and 2, but the two groups are the groups of the curves:
    "near" = usable bonds of the kind that stay in line with a step of target_fs for IN_LINE steps or more,
    "far" = those in line with it for OUT_OF_LINE steps or fewer. The same bonds in every model."""
    sel = (T["kind"] == kind) & T["usable"]
    sil = T["steps_in_line"][:, T["steps_fs"].index(float(target_fs))]
    near = sel & (sil >= IN_LINE)
    far = sel & (sil <= OUT_OF_LINE)
    out = two_groups(E, I, T, kind, sel, near, far, target_fs, controls, Dr, k)
    out["near_is"] = f"usable {kind} bonds in line with a {target_fs:g} fs step for {IN_LINE} steps or more"
    out["far_is"] = f"usable {kind} bonds in line with a {target_fs:g} fs step for {OUT_OF_LINE} steps or fewer"
    return out


def without_verdict(p):
    """An output of two_groups given as a description: the numbers stay, the words held / failed / undecided go.
    (Four verdicts after four numbers of steps would invite picking one; the look is read after STEP_CHECKED steps.)"""
    p = dict(p)
    was = p.pop("reading", None)
    for key in ("difference", "ratio"):
        if key in p:
            p[key] = {k: v for k, v in p[key].items() if k != "reading"}
    p["verdict"] = "none: a description beside the reading" + (f" ({was})" if isinstance(was, str) and was.startswith("no reading: a model is missing") else "")
    return p


def two_groups(E, I, T, kind, sel, near, far, target_fs, controls, Dr, k=STEP_CHECKED):
    """Two groups of bonds (masks near, far; sel: the bonds they were chosen from) in the model of target_fs against
    the same two groups in the comparison models, after k steps: the numbers and the reading of predictions 1 and 2."""
    here = np.isin(T["mol"], Dr["mols"])                       # the bonds of the molecules that are looked at
    out = {"bonds": kind, "step_of_the_model_in_line_fs": target_fs, "comparison_models_fs": list(controls), "after_steps": k,
           "near_bonds": int((near & here).sum()), "far_bonds": int((far & here).sum()),
           "usable_bonds_of_the_kind": int((sel & here).sum()), "models": {}}
    D, R = {}, {}
    for step, err in sorted(E.items()):
        if err.shape[1] <= k:
            continue
        res, d, ln_d = near_far(err[:, k], near, far, T["mol"], len(T["molecules"]), Dr)
        res["share_of_rollouts_intact_near"] = intact_share(I[step], k, T, Dr["mols"], near)       # of the starts that hold near bonds
        res["share_of_rollouts_intact_far"] = intact_share(I[step], k, T, Dr["mols"], far)
        out["models"][f"{step:g}"] = res
        D[step] = (res["difference_A"], d)
        R[step] = (np.log(res["ratio"]) if np.isfinite(res["ratio"]) and res["ratio"] > 0 else np.nan, ln_d)
    need = [target_fs, *controls]
    if not all(m in D for m in need):
        out["reading"] = "no reading: a model is missing"
        return out
    sd = D[target_fs][0] - max(D[c][0] for c in controls)
    ud = spread(D[target_fs][1] - np.maximum.reduce([D[c][1] for c in controls]))
    sr = R[target_fs][0] - max(R[c][0] for c in controls)
    ur = spread(R[target_fs][1] - np.maximum.reduce([R[c][1] for c in controls]))
    rd, rr = reading(sd, ud), reading(sr, ur)
    out.update({"difference": {"statistic_A": sd, "uncertainty_A": ud, "larger_D_is_that_of_the_model_of_fs": max(controls, key=lambda c: D[c][0]), "reading": rd},
                "ratio": {"statistic_as_a_factor": float(np.exp(sr)) if np.isfinite(sr) else np.nan, "its_logarithm": sr, "uncertainty_of_the_logarithm": ur,
                          "larger_ratio_is_that_of_the_model_of_fs": max(controls, key=lambda c: R[c][0]), "reading": rr}})
    models = {m: out["models"][f"{m:g}"] for m in need}
    few = [m for m in need if min(models[m]["near_molecules"], models[m]["far_molecules"]) < MIN_MOLECULES]
    apart = [m for m in need if not min(models[m]["share_of_rollouts_intact_near"], models[m]["share_of_rollouts_intact_far"]) >= INTACT_SHARE]
    if few:
        out["reading"] = f"no reading: fewer than {MIN_MOLECULES} molecules have values of the near or of the far bonds after {k} steps (models of {few} fs)"
    elif apart:
        out["reading"] = f"no reading: fewer than {INTACT_SHARE:g} of the rollouts that hold the near bonds, or of those that hold the far bonds, are intact after {k} steps (models of {apart} fs)"
    elif "no reading" in (rd, rr):
        out["reading"] = "no reading"
    else:
        out["reading"] = rd if rd == rr else "undecided"
    return out


def one_step_table(ONE, POS, T, Dr):
    """Typical error after one step from true states, per model and kind of bond, and of the positions."""
    M = len(T["molecules"])
    out = {}
    for step, one in sorted(ONE.items()):
        row = {}
        for kind in ("C-H", "N-H", "O-H", HEAVY):
            v, d, c, m = typical(*mol_sums(one, T["kind"] == kind, T["mol"], M), Dr)
            row[kind] = {"error_A": v, "uncertainty_A": spread(d), "values": c, "molecules": m}
        for name in ("hydrogens", "heavier atoms"):
            v, d, c, m = typical(POS[step][name][0], POS[step][name][1], Dr)
            row[f"position of {name}"] = {"error_A": v, "uncertainty_A": spread(d), "values": c, "molecules": m}
        out[f"{step:g}"] = row
    return out


def smooth_check(steps, values, test=(11.0, 12.0), through=CURVE_THROUGH):
    """Prediction 3. steps, values: the models' steps and their one-step errors. A parabola on logarithmic axes
    through the models named in `through`; returns how far (as a factor) each model lies from it."""
    steps, values = np.asarray(steps, float), np.asarray(values, float)
    have = {float(s): float(v) for s, v in zip(steps, values) if np.isfinite(v) and v > 0}
    if not all(s in have for s in through) or not all(s in have for s in test):
        return {"reading": "no reading: a model is missing"}
    x = np.log(np.array(through)); y = np.log(np.array([have[s] for s in through]))
    coef = np.polyfit(x, y, 2)
    factor = {f"{s:g}": float(np.exp(np.log(have[s]) - np.polyval(coef, np.log(s)))) for s in sorted(have)}
    own = max(abs(np.log(factor[f"{s:g}"])) for s in through)
    limit = max(np.log(JUMP), 3.0 * own)
    off = [s for s in test if abs(np.log(factor[f"{s:g}"])) > limit]
    return {"curve_through_the_models_of_fs": list(through), "factor_from_the_curve": factor,
            "largest_factor_of_the_six_from_their_own_curve": float(np.exp(own)), "off_the_curve_is_a_factor_beyond": float(np.exp(limit)),
            "models_off_the_curve_fs": off, "reading": "failed" if off else "held"}


def compare_two(E, I, a_fs, b_fs, mask, T, Dr, last_fs=200.0):
    """Prediction 4: model a against model b at the times both reach, where both rollouts are intact."""
    if a_fs not in E or b_fs not in E:
        return {"reading": "no reading: a model is missing"}
    ea, eb = E[a_fs], E[b_fs]
    M = len(T["molecules"])
    common = int(round(np.lcm(int(round(a_fs)), int(round(b_fs)))))
    out = {"models_fs": [a_fs, b_fs], "times": []}
    for t in np.arange(common, last_fs + 1e-9, common):
        ka, kb = int(round(t / a_fs)), int(round(t / b_fs))
        if ka >= ea.shape[1] or kb >= eb.shape[1]:
            break
        ya, yb = ea[:, ka], eb[:, kb]
        both = np.isfinite(ya) & np.isfinite(yb)
        va, da, c, m = typical(*mol_sums(np.where(both, ya, np.nan), mask, T["mol"], M), Dr)
        vb_, db, _, _ = typical(*mol_sums(np.where(both, yb, np.nan), mask, T["mol"], M), Dr)
        out["times"].append({"time_fs": float(t), f"error_{a_fs:g}fs_A": va, f"error_{b_fs:g}fs_A": vb_, "difference_A": va - vb_,
                             "difference_uncertainty_A": spread(da - db), "values": c, "molecules": m,
                             f"share_of_rollouts_intact_{a_fs:g}fs": intact_share(I[a_fs], ka, T, Dr["mols"], mask),      # of the starts that hold such bonds
                             f"share_of_rollouts_intact_{b_fs:g}fs": intact_share(I[b_fs], kb, T, Dr["mols"], mask)})
    if not out["times"]:
        out["reading"] = "no reading: the two rollouts share no time"
        return out
    last = out["times"][-1]
    unc = last["difference_uncertainty_A"]
    shares = (last[f"share_of_rollouts_intact_{a_fs:g}fs"], last[f"share_of_rollouts_intact_{b_fs:g}fs"])
    out["read_at_fs"] = last["time_fs"]
    if not min(shares) >= INTACT_SHARE:
        out["reading"] = f"no reading: fewer than {INTACT_SHARE:g} of the rollouts of one of the two models are intact at {last['time_fs']:g} fs; the prediction has no verdict and the two shares are reported as they are"
    else:
        out["reading"] = "no reading" if not np.isfinite(unc) else "failed" if last["difference_A"] > 2 * unc else "held"
    return out


def curves(err, intact, groups, T, Dr):
    """Typical error against the number of steps for each group of bonds, with its uncertainty and the number of
    values; and how many rollouts are still intact at each step."""
    M = len(T["molecules"])
    use, draws = Dr["mols"], Dr["draws"]
    starts = np.flatnonzero(np.isin(T["start_mol"], use))
    out = {"rollouts_intact": intact[:, :, starts].sum((0, 2)).tolist(), "rollouts": int(intact.shape[0] * len(starts)), "groups": {}}
    for name, mask in groups.items():
        ok = np.isfinite(err) & mask
        y2 = np.where(ok, err, 0.0) ** 2                                         # [A, K + 1, bonds]
        K1 = err.shape[1]
        ss = np.stack([np.bincount(T["mol"], weights=y2[:, k].sum(0), minlength=M) for k in range(K1)])      # [K + 1, M]
        cnt = np.stack([np.bincount(T["mol"], weights=ok[:, k].sum(0).astype(float), minlength=M) for k in range(K1)])
        with np.errstate(divide="ignore", invalid="ignore"):
            value = np.sqrt(ss[:, use].sum(1) / cnt[:, use].sum(1))
            d = np.sqrt(ss[:, draws].sum(2) / cnt[:, draws].sum(2))               # [K + 1, n_draws]
        unc = np.array([spread(row) for row in d])
        out["groups"][name] = {"bonds": int((mask & np.isin(T["mol"], use)).sum()), "error_A": value, "uncertainty_A": unc, "values": cnt[:, use].sum(1).astype(int),
                               "share_of_rollouts_intact": [intact_share(intact, k, T, use, mask) for k in range(K1)]}
    return out


def by_starting_place(err, groups, T, molecules_used, steps=WAVE_STEPS):
    """The error after k steps against the place of the swing at which the rollout started. A description, not
    evidence by itself (see the top)."""
    place = T["place_at_start"]                                                  # [A, bonds]
    in_use = np.isin(T["mol"], molecules_used)
    out = {}
    for name, mask in groups.items():
        m = mask & in_use
        rows = []
        for k in range(1, min(steps, err.shape[1] - 1) + 1):
            y = err[:, k][:, m]; x = place[:, m]; g = np.broadcast_to(T["mol"][m][None], y.shape)
            w = vb.waves_by_group(x.ravel(), y.ravel(), g.ravel())
            rows.append({"steps": k, "once_A": w["once"], "once_uncertainty_A": w["once_uncertainty"], "average_A": w["average"],
                         "average_uncertainty_A": w["average_uncertainty"], "molecules": w["groups"]})
        out[name] = {"bonds": int(m.sum()), "by_steps": rows}
    return out


def groups_for(T, step_index):
    """The groups of bonds drawn for one model. By kind; by how long they stay in line with THIS model's step; and,
    the same bonds in every model, by how long they stay in line with a 12 fs step (C-H) and an 11 fs step (N-H):
    these last are the curves that are compared between the model in line and the 9 and 15 fs models.
    Added 23 Dec 2026 for the look at the fast C-H bonds: the C-H bonds in line with an 11 fs step for IN_LINE
    steps or more, and those in line with it for OUT_OF_LINE steps or fewer (the same bonds in every model)."""
    sil = T["steps_in_line"][:, step_index]
    g = {}
    for kind, fixed_steps in (("C-H", (12.0, 11.0)), ("N-H", (11.0,)), ("O-H", ())):
        sel = T["kind"] == kind
        g[f"{kind}, all"] = sel
        g[f"{kind}, in line with this step for {IN_LINE} steps or more"] = sel & T["usable"] & (sil >= IN_LINE)
        g[f"{kind}, in line for {OUT_OF_LINE} steps or fewer"] = sel & T["usable"] & (sil <= OUT_OF_LINE)
        for fixed in fixed_steps:
            fixed_sil = T["steps_in_line"][:, T["steps_fs"].index(fixed)]
            g[f"{kind}, in line with a {fixed:g} fs step for {IN_LINE} steps or more (the same bonds in every model)"] = sel & T["usable"] & (fixed_sil >= IN_LINE)
            if (kind, fixed) == LOOK:                           # the counterpart of the look of 23 Dec; the groups of 22 Dec are left as they were
                g[f"{kind}, in line with a {fixed:g} fs step for {OUT_OF_LINE} steps or fewer (the same bonds in every model)"] = sel & T["usable"] & (fixed_sil <= OUT_OF_LINE)
    g["bonds between heavier atoms, all"] = T["kind"] == HEAVY
    return g


def analyse(z, runs, workers=1, n_draws=1000, seed=0, log=print):
    """runs: list of loaded run files (load_run). Returns the dict that is written as JSON."""
    first = runs[0]
    for r in runs:
        assert list(r["start_times_fs"]) == list(first["start_times_fs"]) and list(r["one_times_fs"]) == list(first["one_times_fs"]) and int(r["starts"]) == int(first["starts"]), \
            f"{r['path']} was not made with the start times, single-step times and starts of {first['path']}"
    momentum = {r["step_fs"]: r for r in runs if not r["model"].get("predicts_the_change_of_momentum")}
    change = {r["step_fs"]: r for r in runs if r["model"].get("predicts_the_change_of_momentum")}
    assert len(momentum) + len(change) == len(runs), "two runs of the same kind have the same step"
    steps = sorted(set(momentum) | set(change) | {11.0, 12.0})          # 11 and 12 fs always: the groups "the same bonds in every model" are defined by them
    T = prepare_truth(z, steps, first["start_times_fs"], workers, log)
    M = len(T["molecules"])
    rng = np.random.default_rng(seed)
    subsets = {"all molecules": np.arange(M), "molecules never seen in training": np.flatnonzero(T["molecule_never_seen"])}
    draws = {name: {"mols": mols, "draws": mols[rng.integers(0, len(mols), size=(n_draws, len(mols)))] if len(mols) else np.zeros((n_draws, 0), int)} for name, mols in subsets.items()}
    E, I, ONE, POS = {}, {}, {}, {}
    for key, r in [((s, False), momentum[s]) for s in sorted(momentum)] + [((s, True), change[s]) for s in sorted(change)]:
        E[key], I[key], ONE[key], POS[key] = bond_errors(r, z, T)
        log(f"{r['path']}: step {r['step_fs']:g} fs{', predicts the change of momentum' if key[1] else ''}; {int(I[key][:, -1].sum())} of {I[key].shape[0] * I[key].shape[2]} rollouts intact at the end")
    Em = {s: E[(s, False)] for s in momentum}; Im = {s: I[(s, False)] for s in momentum}
    cyc = lambda kind: T["cycle"][(T["kind"] == kind) & T["usable"]]            # noqa: E731
    out = {"tested_on": "R04's 126 starts: 63 states of 21 molecules the models were trained on and 63 states of 21 molecules they never saw; true paths from exact PET-MAD dynamics; "
                        f"rollouts from the true states at {list(first['start_times_fs'])} fs after each start",
           "models_that_predict_the_momentum_fs": sorted(momentum), "models_that_predict_the_change_of_momentum_fs": sorted(change),
           "run_checks": {os.path.basename(r["path"]): r["checks"].get("passed") for r in runs},
           "bonds": {kind: {"bonds": int((T["kind"] == kind).sum()), "usable": int(((T["kind"] == kind) & T["usable"]).sum()),
                            "cycle_time_fs_10_25_50_75_90": np.percentile(cyc(kind), [10, 25, 50, 75, 90]) if len(cyc(kind)) else None}
                     for kind in ("C-H", "N-H", "O-H", HEAVY)},
           "limits": {"intact_A": BROKEN_A, "near_fs": NEAR_FS, "far_fs": FAR_FS, "after_steps": STEP_CHECKED, "in_line_steps": IN_LINE, "out_of_line_steps": OUT_OF_LINE, "jump_factor": JUMP,
                      "least_molecules_in_a_group": MIN_MOLECULES, "least_share_of_rollouts_intact": INTACT_SHARE},
           "which_reading_counts": "the one over all molecules; the molecules never seen in training are a check beside it. Prediction 3 is read on C-H bonds.",
           "by_starting_place_is": "a description, not evidence by itself: a plain timing error also gives a pattern that grows with the steps",
           "position_errors": "per atom: the distance between the model's and the true position (the runner's own check uses the root mean square over the three components, which is smaller by the square root of 3)",
           "molecules": M, "molecules_never_seen_in_training": int(T["molecule_never_seen"].sum()),
           "by_molecules": {}}
    for name, mols in subsets.items():
        if len(mols) < 3:
            out["by_molecules"][name] = {"note": "fewer than three such molecules; nothing computed"}
            continue
        d = draws[name]
        table = one_step_table({s: ONE[(s, False)] for s in momentum}, {s: POS[(s, False)] for s in momentum}, T, d)
        res = {"molecules": int(len(mols)), "of_which_never_seen_in_training": int(T["molecule_never_seen"][mols].sum()),
               "prediction_1": prediction_in_line(Em, Im, T, "C-H", 12.0, (9.0, 15.0), d),
               "prediction_2": prediction_in_line(Em, Im, T, "N-H", 11.0, (9.0, 15.0), d),
               "one_step": table,
               "prediction_3": {kind: smooth_check(sorted(momentum), [table[f"{s:g}"][kind]["error_A"] for s in sorted(momentum)]) for kind in ("C-H", "N-H", "position of hydrogens")},
               "prediction_4": compare_two(Em, Im, 12.0, 15.0, T["kind"] == "C-H", T, d),
               "look_fast_c_h": {"what": "decided after the result of 23 Dec 2026, so not a prediction: the C-H bonds in line with an 11 fs step, in the 11 fs model against the same bonds in the 9 and 15 fs models",
                                 "read_after_steps": STEP_CHECKED,
                                 "reading_after_10_steps": look_in_line(Em, Im, T, LOOK[0], LOOK[1], (9.0, 15.0), d),
                                 "description_after_other_steps": {str(k): without_verdict(look_in_line(Em, Im, T, LOOK[0], LOOK[1], (9.0, 15.0), d, k=k)) for k in LOOK_ALSO_AFTER}},
               "models": {}}
        for (s, is_change), err in E.items():
            g = groups_for(T, T["steps_fs"].index(s))
            label = f"{s:g} fs" + (", predicts the change of momentum" if is_change else "")
            res["models"][label] = {"step_fs": s, "curves": curves(err, I[(s, is_change)], g, T, d),
                                    "by_starting_place": by_starting_place(err, {k: v for k, v in g.items() if k.startswith(("C-H", "N-H"))}, T, mols)}
        if change:
            ch = one_step_table({s: ONE[(s, True)] for s in change}, {s: POS[(s, True)] for s in change}, T, d)
            res["one_step_of_the_models_that_predict_the_change"] = ch
        out["by_molecules"][name] = res
    return clean(out)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--truth", default="results/eval/r14/organic_truth.npz")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--ignore_checks", action="store_true")
    args = ap.parse_args()
    if os.path.exists(args.out):
        print(f"{args.out} exists; nothing is overwritten"); return 1
    with np.load(args.truth, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    tc = json.loads(str(z["checks"])) if "checks" in z else {}
    if not tc.get("agrees_with_r04"):
        print(f"the true-path file {args.truth} does not say that it agrees with R04's true path; not used"); return 1
    runs = [load_run(p) for p in args.runs]
    bad = [r["path"] for r in runs if not r["checks"].get("passed")]
    if bad and not args.ignore_checks:
        print(f"these runs did not pass their own checks and are not analysed (--ignore_checks to go on): {bad}"); return 1
    out = analyse(z, runs, args.workers, args.draws, log=lambda text: print(text, flush=True))
    out["truth"] = args.truth; out["runs"] = list(args.runs)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, allow_nan=False)
    os.replace(tmp, args.out)
    print("wrote", args.out)
    try:
        for line in summary(out):
            print(line)
    except Exception as e:  # noqa: BLE001  the file is written; a fault in the printing must not look like a failed analysis
        print(f"the summary could not be printed ({type(e).__name__}: {e}); the numbers are in {args.out}")
    return 0


def num(v, fmt=".4f"):
    return "no value" if v is None else format(v, fmt)


def summary(out):
    """The lines printed after the analysis: the four predictions for each set of molecules."""
    lines = [f"{out['molecules']} molecules, {out['molecules_never_seen_in_training']} never seen in training. {out['which_reading_counts']}"]
    for name, res in out["by_molecules"].items():
        if "prediction_1" not in res:
            lines.append(f"--- {name}: {res.get('note', 'nothing computed')}"); continue
        lines.append(f"--- {name} ({res['molecules']})")
        for key in ("prediction_1", "prediction_2"):
            p = res[key]
            lines.append(f"{key} ({p['bonds']}, {p['near_bonds']} near and {p['far_bonds']} far bonds, after {p['after_steps']} steps): {p['reading']}")
            for s_, m in p["models"].items():
                if float(s_) in (p["step_of_the_model_in_line_fs"], *p["comparison_models_fs"]):
                    lines.append(f"    {s_} fs model: near {num(m['near_A'])} A ({m['near_values']} values, {m['near_molecules']} molecules), far {num(m['far_A'])} A ({m['far_values']} values, {m['far_molecules']} molecules), "
                                 f"D {num(m['difference_A'], '+.4f')} A, ratio {num(m['ratio'], '.2f')}; rollouts intact: {num(m['share_of_rollouts_intact_near'], '.2f')} of those with near bonds, {num(m['share_of_rollouts_intact_far'], '.2f')} of those with far bonds")
            if "difference" in p:
                d, r = p["difference"], p["ratio"]
                lines.append(f"    difference: D(in line) - larger D (that of the {d['larger_D_is_that_of_the_model_of_fs']:g} fs model) = {num(d['statistic_A'], '+.4f')} +- {num(d['uncertainty_A'])} A: {d['reading']}; "
                             f"ratio: {num(r['statistic_as_a_factor'], '.2f')} times the larger ratio (logarithm {num(r['its_logarithm'], '+.3f')} +- {num(r['uncertainty_of_the_logarithm'], '.3f')}): {r['reading']}")
        for kind, p in res["prediction_3"].items():
            f = p.get("factor_from_the_curve")
            lines.append(f"prediction_3 ({kind}{'' if kind == 'C-H' else ', beside it'}): " + ("no curve" if f is None else "one-step error as a factor of the curve through 4, 8, 9, 15, 16 and 32 fs: "
                         + ", ".join(f"{k} fs {num(v, '.2f')}" for k, v in f.items() if 4.0 <= float(k) <= 32.0) + f"; off the curve is beyond {num(p['off_the_curve_is_a_factor_beyond'], '.2f')}") + f": {p['reading']}")
        look = res.get("look_fast_c_h")
        if look:
            rows = [(look["read_after_steps"], look["reading_after_10_steps"], True)] + [(int(k), q, False) for k, q in look["description_after_other_steps"].items()]
            for k, p, is_reading in rows:
                role = ("the reading" if name == "all molecules" else "the check beside the reading") if is_reading else "description, no verdict"
                line = f"look at the fast C-H bonds, after {k} step{'' if k == 1 else 's'} ({role}): {p['near_bonds']} bonds in line with an 11 fs step, {p['far_bonds']} out of line"
                has_reading = is_reading and not str(p["reading"]).startswith("no reading")
                if is_reading:
                    line += f": {p['reading']}"
                for s_, m in p["models"].items():
                    if float(s_) in (9.0, 11.0, 12.0, 15.0):
                        line += f" | {s_} fs model: in line {num(m['near_A'])} A ({m['near_molecules']} molecules), out of line {num(m['far_A'])} A ({m['far_molecules']} molecules), gap {num(m['difference_A'], '+.4f')} +- {num(m['difference_uncertainty_A'])} A, ratio {num(m['ratio'], '.2f')}"
                if "difference" in p:
                    d, r = p["difference"], p["ratio"]
                    line += (f" | gap(11) - larger gap (that of the {d['larger_D_is_that_of_the_model_of_fs']:g} fs model) = {num(d['statistic_A'], '+.4f')} +- {num(d['uncertainty_A'])} A" + (f": {d['reading']}" if has_reading else "") + "; "
                             f"ratio: {num(r['statistic_as_a_factor'], '.2f')} times the larger ratio (logarithm {num(r['its_logarithm'], '+.3f')} +- {num(r['uncertainty_of_the_logarithm'], '.3f')})" + (f": {r['reading']}" if has_reading else ""))
                    if has_reading and d["statistic_A"] is not None and d["uncertainty_A"] is not None:
                        line += f" | an extra that would have shown: {num(d['statistic_A'] + 2 * d['uncertainty_A'], '.4f')} A (the statistic plus twice its uncertainty)"
                lines.append(line)
        p = res["prediction_4"]
        lines.append("prediction_4: " + "; ".join(f"{t['time_fs']:g} fs: 12 fs model {num(t['error_12fs_A'])} A ({num(t['share_of_rollouts_intact_12fs'], '.2f')} intact), "
                                                  f"15 fs model {num(t['error_15fs_A'])} A ({num(t['share_of_rollouts_intact_15fs'], '.2f')} intact), difference {num(t['difference_A'], '+.4f')} +- {num(t['difference_uncertainty_A'])} A, "
                                                  f"{t['values']} values in {t['molecules']} molecules"
                                                  for t in p.get("times", [])) + f": {p['reading']}")
    return lines


if __name__ == "__main__":
    sys.exit(main())
