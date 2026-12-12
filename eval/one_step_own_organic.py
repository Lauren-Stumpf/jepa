"""
One step of each of our own organic 8 fs models from R04's 126 true starts, with the potential energy of every
state. This is the part of the experiment "lean and runaways" that needs graphics cards; the numbers are then
taken from its file by eval/lean_and_runaways_organic.py --one_step_own. See experiments/lean_and_runaways/card.md.

What is done, for every model named on the command line (a label, the exported model file and its training config):
  one step F(x) from each true start x of R04's file (eval/rollout_error_organic.make_F, the function of R04 and
  R09: no corrections), and the potential energy of that state (PET-MAD 1.0.0, the worker processes of
  eval/petmad_worker.py, a call with no step of dynamics).
The exact state 8 fs after each start is the one saved in R04's file (frame 1); its potential energy and the
potential energy of the start are computed here in the same way.

Written to <out> (one file, .npz): numbers, split, molecule, frame, q0, p0 (the starts), q_exact, p_exact (8 fs
later), potential_eV_start, potential_eV_exact, labels, and for every label q_<label>, p_<label>,
potential_eV_<label>. A model state that is not a number is kept as it is and has no potential energy.
Next to it <out>.json: the model files with their checksums, and the checks.

Checks, printed with PASS or FAIL (the file is written either way):
  1. the model named with --reference (the model R04's file was made with) gives R04's saved first step: largest
     distance of an atom below 1e-4 A, largest momentum difference below 1e-4 of the largest momentum of the start;
  2. the exact step keeps the total energy: for every start, the total energy of the saved exact state differs from
     that of the start by less than 1 K per atom (energy / 1.5 kB).
Exit code: 0 = written, both checks passed, every model state a number; 3 = written, a check failed or was not
made; 2 = written, checks passed, but a model state is not a number or has no potential energy (the log names the
starts); anything else = an error or a refusal, nothing written (the message says why). Nothing is overwritten.

Our own models load in the training environment (source env_train.sh); the workers run in the FlashMD environment
(--worker_python). scripts/run_lean_one_step.sh sets both up and checks that the graphics cards are free.

  MAIN_GPU=2 WORKER_GPUS=3,4,5 bash scripts/run_lean_one_step.sh organic        (the usual way), or by hand:
  python eval/one_step_own_organic.py --out results/eval/lean_and_runaways/one_step_own.npz --worker_gpus 3,4,5 \
      --reference full \
      --models full=results/runs/flashmd_organic8_scratch/model.pt=configs/flashmd_organic8_scratch.yaml \
               tenth_s0=results/runs/flashmd_organic8_scratch_10pct_s0/model.pt=configs/flashmd_organic8_scratch_10pct_s0.yaml
  python eval/one_step_own_organic.py --selftest
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_organic import MASS  # noqa: E402
from breakdown_water import KB  # noqa: E402

STRIDE_FS = 8.0
LIMIT_Q, LIMIT_P = 1e-4, 1e-4          # check 1
LIMIT_ENERGY_K = 1.0                   # check 2, kelvin per atom
LABEL = re.compile(r"^[A-Za-z0-9_]+$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def kinetic(p, numbers):
    """p [S, nmax, 3], numbers [S, nmax] -> kinetic energy per start (eV) with ASE's standard masses; NaN if a
    momentum of an atom of the start is not a number."""
    present = numbers > 0
    m = np.ones(numbers.shape)
    for z, mm in MASS.items():
        m[numbers == z] = mm
    assert (np.isin(numbers[present], list(MASS))).all(), "an element without a mass"
    k = np.where(present, (np.where(present[:, :, None], p, 0.0) ** 2).sum(-1) / (2 * m), 0.0).sum(1)
    bad = np.array([not np.isfinite(p[s][present[s]]).all() for s in range(len(numbers))])
    return np.where(bad, np.nan, k)


def potentials(exact, starts, q, p, n_atoms):
    """The potential energy (eV) of every padded state (q, p) [S, nmax, 3]; NaN for a state that is not a number
    (it is not sent to the workers). exact(states, 0) must give the states back unchanged."""
    S = len(n_atoms)
    ok = [s for s in range(S) if np.isfinite(q[s, :n_atoms[s]]).all() and np.isfinite(p[s, :n_atoms[s]]).all()]
    v = np.full(S, np.nan)
    if ok:
        Q, _ = exact([(starts[s], np.asarray(q[s, :n_atoms[s]], float), np.asarray(p[s, :n_atoms[s]], float)) for s in ok], 0)
        got = np.array(exact.last_energies, float)
        assert got.shape == (len(ok),), "the workers returned a different number of energies than states sent"
        assert all(np.array_equal(Q[i], np.asarray(q[s, :n_atoms[s]], float)) for i, s in enumerate(ok)), "a state came back changed after no step"
        v[ok] = got
    return v


def build(z, n_atoms, cells, Fs, exact, reference, log=print):
    """z: R04's arrays (numbers, split, molecule, frame, truth_q, truth_p, model_dq, model_dp). Fs: {label: F} with
    F(states) -> (list of q, list of p), states = [(start dict, q, p), ...]. Returns (arrays for the file, checks)."""
    numbers = z["numbers"]
    S, nmax = numbers.shape
    present = numbers > 0
    starts = [{"numbers": numbers[s, :n_atoms[s]], "masses": np.full(n_atoms[s], np.nan), "cell": np.asarray(cells[s], float)} for s in range(S)]
    q0, p0 = np.asarray(z["truth_q"][0], float), np.asarray(z["truth_p"][0], float)
    q1, p1 = np.asarray(z["truth_q"][1], float), np.asarray(z["truth_p"][1], float)
    assert np.isfinite(q0[present]).all() and np.isfinite(p0[present]).all() and np.isfinite(q1[present]).all() and np.isfinite(p1[present]).all(), \
        "a saved true state holds a value that is not a number"
    out = {"numbers": numbers, "split": z["split"], "molecule": z["molecule"], "frame": z["frame"], "stride_fs": np.array(STRIDE_FS),
           "q0": q0, "p0": p0, "q_exact": q1, "p_exact": p1, "labels": np.array(list(Fs))}
    for label, F in Fs.items():
        Fq, Fp = F([(starts[s], q0[s, :n_atoms[s]].copy(), p0[s, :n_atoms[s]].copy()) for s in range(S)])
        assert len(Fq) == S and len(Fp) == S, f"{label}: the model returned a different number of states than starts"
        q, p = np.full((S, nmax, 3), np.nan), np.full((S, nmax, 3), np.nan)
        for s in range(S):
            assert np.shape(Fq[s]) == (n_atoms[s], 3) and np.shape(Fp[s]) == (n_atoms[s], 3), f"{label}, start {s}: a state of the wrong shape"
            q[s, :n_atoms[s]], p[s, :n_atoms[s]] = Fq[s], Fp[s]
        bad = [s for s in range(S) if not (np.isfinite(q[s, :n_atoms[s]]).all() and np.isfinite(p[s, :n_atoms[s]]).all())]
        log(f"{label}: one model step from {S} starts" + (f"; starts with a value that is not a number: {bad}" if bad else ""), flush=True)
        out[f"q_{label}"], out[f"p_{label}"] = q, p
    out["potential_eV_start"] = potentials(exact, starts, q0, p0, n_atoms)
    out["potential_eV_exact"] = potentials(exact, starts, q1, p1, n_atoms)
    assert np.isfinite(out["potential_eV_start"]).all() and np.isfinite(out["potential_eV_exact"]).all(), "a true state has no potential energy"
    for label in Fs:
        out[f"potential_eV_{label}"] = potentials(exact, starts, out[f"q_{label}"], out[f"p_{label}"], n_atoms)
        log(f"{label}: potential energy for {int(np.isfinite(out[f'potential_eV_{label}']).sum())} of {S} states", flush=True)

    checks = {}
    if reference is None or "model_dq" not in z or "model_dp" not in z:
        checks["1_reference_model_gives_R04s_first_step"] = {"passed": False, "reason": "not made: no reference model named, or R04's file holds no model step"}
        log("check 1: NOT MADE (no reference model named, or R04's file holds no model step): counted as not passed", flush=True)
    else:
        rq, rp = q1 + np.asarray(z["model_dq"][1], float), p1 + np.asarray(z["model_dp"][1], float)
        dq = np.linalg.norm(out[f"q_{reference}"] - rq, axis=-1)[present]
        dp = np.linalg.norm(out[f"p_{reference}"] - rp, axis=-1)
        scale = np.array([np.linalg.norm(p0[s, :n_atoms[s]], axis=-1).max() for s in range(S)])
        dp = (dp / scale[:, None])[present]
        good = bool(np.isfinite(dq).all() and np.isfinite(dp).all() and dq.max() < LIMIT_Q and dp.max() < LIMIT_P)
        checks["1_reference_model_gives_R04s_first_step"] = {"model": reference, "largest_distance_A": float(np.nanmax(dq)) if np.isfinite(dq).any() else None,
                                                             "largest_momentum_difference_relative": float(np.nanmax(dp)) if np.isfinite(dp).any() else None,
                                                             "atoms_without_a_number_on_either_side": int((~np.isfinite(dq) | ~np.isfinite(dp)).sum()), "passed": good}
        log(f"check 1: {reference} against R04's saved first step: largest distance {checks['1_reference_model_gives_R04s_first_step']['largest_distance_A']} A, "
            f"largest momentum difference {checks['1_reference_model_gives_R04s_first_step']['largest_momentum_difference_relative']} of the largest momentum  "
            f"{'PASS' if good else 'FAIL'}", flush=True)
    unit = 1.5 * KB * np.asarray(n_atoms)
    drift = ((kinetic(p1, numbers) + out["potential_eV_exact"]) - (kinetic(p0, numbers) + out["potential_eV_start"])) / unit
    good = bool(np.isfinite(drift).all() and np.abs(drift).max() < LIMIT_ENERGY_K)
    checks["2_exact_step_keeps_the_total_energy"] = {"largest_change_K_per_atom": float(np.abs(drift).max()), "mean_change_K_per_atom": float(drift.mean()), "passed": good}
    log(f"check 2: total energy of the exact state against the start: largest change {np.abs(drift).max():.3g} K per atom, mean {drift.mean():+.3g}  "
        f"{'PASS' if good else 'FAIL'}", flush=True)
    return out, checks


def parse_models(items):
    """["label=model file=config", ...] -> [(label, model file, config)], refusing a bad or repeated label."""
    out = []
    for item in items:
        parts = item.split("=")
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"'{item}': write a model as label=model file=config")
        if not LABEL.match(parts[0]) or parts[0].startswith(("exact", "start")):
            raise ValueError(f"'{parts[0]}': a label is made of letters, digits and _ and does not begin with 'exact' or 'start' (names the file uses itself)")
        if parts[0] in [o[0] for o in out]:
            raise ValueError(f"the label '{parts[0]}' is given twice")
        out.append(tuple(parts))
    if not out:
        raise ValueError("no model given")
    return out


def exit_code(out, checks):
    """0: every check passed, every model state is a number and has a potential energy; 3: a check failed or was not
    made; 2: checks passed, a model state is not a number or has no potential energy. checks: nested dicts whose
    leaves hold "passed"."""
    def walk(c):
        return [bool(c["passed"])] if "passed" in c else [x for v in c.values() for x in walk(v)]
    groups = [walk(c) for c in checks.values()]
    if not groups or not all(g and all(g) for g in groups):
        return 3
    present = out["numbers"] > 0
    for lab in out["labels"].tolist():
        if not all(np.isfinite(out[f"{x}_{lab}"][present]).all() for x in ("q", "p")) or not np.isfinite(out[f"potential_eV_{lab}"]).all():
            return 2
    return 0


def _plain(o):
    """For strict JSON: numbers that do not exist become None, numpy values become plain ones."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def write(out, checks, info, path):
    """The arrays and, next to them, <path>.json. Each is written under a temporary name of its own and then given
    its final name by a hard link, which fails if that name exists: a file is never replaced, also when two programs
    write at the same moment."""
    for final in (path, path + ".json"):
        if os.path.exists(final):
            raise FileExistsError(f"{final} exists; nothing is overwritten")
    folder = os.path.dirname(os.path.abspath(path))
    made = []
    for final, mode, dump in ((path, "wb", lambda f: np.savez(f, **out)),
                              (path + ".json", "w", lambda f: json.dump(_plain({"models": info, "checks": checks}), f, indent=1, allow_nan=False))):
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=os.path.basename(final) + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, mode) as f:
                dump(f)
            os.link(tmp, final)                                                         # FileExistsError if someone else wrote it meanwhile
            made.append(final)
        except FileExistsError:
            raise FileExistsError(f"{final} appeared while this program ran; nothing is overwritten" + (f" ({made[0]} was written by this program)" if made else ""))
        finally:
            os.unlink(tmp)


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    rng = np.random.default_rng(0)
    S, nmax = 6, 5
    n_atoms = np.array([5, 3, 4, 5, 2, 3])
    numbers = np.zeros((S, nmax), np.int32)
    for s in range(S):
        numbers[s, :n_atoms[s]] = ([6, 1, 1, 8, 7])[:n_atoms[s]]
    present = numbers > 0
    tq, tp = np.full((3, S, nmax, 3), np.nan), np.full((3, S, nmax, 3), np.nan)
    for k in range(3):
        tq[k][present], tp[k][present] = rng.normal(size=(present.sum(), 3)), rng.normal(size=(present.sum(), 3))

    cells = [np.eye(3) * (30 + s) for s in range(S)]

    def pot(start, q_):                                                                 # stand-in potential: depends on the atoms and on the box it is given
        return float((np.asarray(start["numbers"], float) * (q_ ** 2).sum(-1)).sum() * 0.01 + start["cell"][0, 0] * 0.001)

    def model(shift):                                                                   # stand-in model: also depends on the atoms and on the box
        def F(states):
            for st, q_, _ in states:
                assert len(st["numbers"]) == len(q_)
            return ([q_ + shift * (1 + 0.01 * st["cell"][0, 0]) + 1e-4 * np.asarray(st["numbers"], float)[:, None] for st, q_, _ in states],
                    [p_ * (1 - shift) for _, _, p_ in states])
        return F

    def by_hand(shift, s):                                                              # what model(shift) gives for start s, written out again
        n = n_atoms[s]
        return tq[0, s, :n] + shift * (1 + 0.01 * (30 + s)) + 1e-4 * numbers[s, :n, None], tp[0, s, :n] * (1 - shift)

    class Workers:
        def __init__(self):
            self.calls, self.last_energies = 0, None

        def __call__(self, states, n_raw):
            assert n_raw == 0
            self.calls += 1
            self.last_energies = [pot(st, q_) for st, q_, _ in states]
            return [q_ for _, q_, _ in states], [p_ for _, _, p_ in states]
    start_of = [{"numbers": numbers[s, :n_atoms[s]], "cell": cells[s]} for s in range(S)]
    # make the exact step keep the total energy: scale the momenta of frame 1
    v0 = np.array([pot(start_of[s], tq[0, s, :n_atoms[s]]) for s in range(S)])
    v1 = np.array([pot(start_of[s], tq[1, s, :n_atoms[s]]) for s in range(S)])
    e0 = kinetic(tp[0], numbers) + v0
    assert (e0 - v1 > 0).all()
    tp[1] *= np.sqrt((e0 - v1) / kinetic(tp[1], numbers))[:, None, None]
    F_ref = model(0.01)
    dq, dp = np.full((3, S, nmax, 3), np.nan, np.float32), np.full((3, S, nmax, 3), np.nan, np.float32)
    for s in range(S):
        rq, rp = by_hand(0.01, s)
        dq[1, s, :n_atoms[s]], dp[1, s, :n_atoms[s]] = rq - tq[1, s, :n_atoms[s]], rp - tp[1, s, :n_atoms[s]]
    z = {"numbers": numbers, "split": np.array(["train"] * 3 + ["test"] * 3), "molecule": np.array(list("aabbcc")), "frame": np.arange(S),
         "truth_q": tq, "truth_p": tp, "model_dq": dq, "model_dp": dp}

    def broken(states):                                                                 # a model whose state for the second start is not a number
        q, p = model(0.02)(states)
        q[1] = q[1] * np.nan
        return q, p
    w = Workers()
    lines = []
    out, checks = build(z, n_atoms, cells, {"full": F_ref, "other": model(0.02), "broken": broken}, w, "full", log=lambda *a, **k: lines.append(a[0]))
    check("layout: the starts, the exact states, one state per label; every start is given to the model with its own atoms and box; padding stays not a number",
          list(out["labels"]) == ["full", "other", "broken"] and np.array_equal(out["q0"][present], tq[0][present]) and np.array_equal(out["q_exact"][present], tq[1][present])
          and np.isnan(out["q_full"][~present]).all()
          and all(np.allclose(out["q_other"][s, :n_atoms[s]], by_hand(0.02, s)[0], atol=1e-12) and np.allclose(out["p_other"][s, :n_atoms[s]], by_hand(0.02, s)[1])
                  for s in range(S)))
    wrong_box = [pot({"numbers": start_of[s]["numbers"], "cell": cells[(s + 1) % S]}, tq[0, s, :n_atoms[s]]) for s in range(S)]
    check("potential energies: of the starts, of the exact states and of every model state, each with its own atoms and box",
          np.allclose(out["potential_eV_start"], v0, atol=1e-12) and np.allclose(out["potential_eV_exact"], v1, atol=1e-12)
          and np.allclose(out["potential_eV_other"], [pot(start_of[s], by_hand(0.02, s)[0]) for s in range(S)], atol=1e-12)
          and not np.allclose(out["potential_eV_start"], wrong_box, atol=1e-6))
    check("a model state that is not a number is kept, named in the log, and has no potential energy; the other starts have one",
          np.isnan(out["q_broken"][1, :3]).all() and np.isnan(out["potential_eV_broken"][1]) and np.isfinite(np.delete(out["potential_eV_broken"], 1)).all()
          and any("broken" in ln and "[1]" in ln for ln in lines))
    check("check 1 passes for the model the file was made with, check 2 for an exact step that keeps the energy",
          checks["1_reference_model_gives_R04s_first_step"]["passed"] and checks["1_reference_model_gives_R04s_first_step"]["largest_distance_A"] < 1e-6
          and checks["2_exact_step_keeps_the_total_energy"]["passed"])
    check("exit code 2 when the checks pass and a model state is not a number", exit_code(out, checks) == 2)
    out_ok, c_ok = build(z, n_atoms, cells, {"full": F_ref, "other": model(0.02)}, Workers(), "full", log=lambda *a, **k: None)
    check("exit code 0 when the checks pass and every state is a number", exit_code(out_ok, c_ok) == 0)
    _, c2 = build(z, n_atoms, cells, {"full": model(0.02)}, Workers(), "full", log=lambda *a, **k: None)
    check("check 1 fails for another model (exit code 3)", not c2["1_reference_model_gives_R04s_first_step"]["passed"] and c2["2_exact_step_keeps_the_total_energy"]["passed"]
          and exit_code(out_ok, c2) == 3)

    def momenta_only(states):                                                           # the reference model's positions with other momenta
        q, p = F_ref(states)
        return q, [x * 1.001 for x in p]
    _, c2b = build(z, n_atoms, cells, {"full": momenta_only}, Workers(), "full", log=lambda *a, **k: None)
    check("check 1 fails when only the momenta differ", not c2b["1_reference_model_gives_R04s_first_step"]["passed"]
          and c2b["1_reference_model_gives_R04s_first_step"]["largest_distance_A"] < 1e-6)
    _, c3 = build(z, n_atoms, cells, {"full": F_ref}, Workers(), None, log=lambda *a, **k: None)
    check("check 1 without a reference model counts as not passed (exit code 3)", not c3["1_reference_model_gives_R04s_first_step"]["passed"] and exit_code(out_ok, c3) == 3)
    _, c3b = build(z, n_atoms, cells, {"full": broken}, Workers(), "full", log=lambda *a, **k: None)
    check("check 1 fails when the reference model's state is not a number", not c3b["1_reference_model_gives_R04s_first_step"]["passed"])
    z_bad = dict(z)
    z_bad["truth_p"] = tp * np.array([1.0, 1.05, 1.0])[:, None, None, None]
    _, c4 = build(z_bad, n_atoms, cells, {"full": F_ref}, Workers(), "full", log=lambda *a, **k: None)
    check("check 2 fails when the saved exact state has another total energy", not c4["2_exact_step_keeps_the_total_energy"]["passed"])

    class Changing(Workers):
        def __call__(self, states, n_raw):
            q, p = super().__call__(states, n_raw)
            return [x + 1e-9 for x in q], p
    try:
        build(z, n_atoms, cells, {"full": F_ref}, Changing(), "full", log=lambda *a, **k: None)
        check("workers that change a state on a call with no step are refused", False)
    except AssertionError as e:
        check("workers that change a state on a call with no step are refused", "came back changed" in str(e))
    check("kinetic energy by hand: one hydrogen with momentum (1, 2, 2): 9 / (2 x 1.008)",
          abs(kinetic(np.array([[[1.0, 2, 2], [np.nan] * 3]]), np.array([[1, 0]]))[0] - 9 / (2 * 1.008)) < 1e-12
          and np.isnan(kinetic(np.array([[[np.nan, 2, 2]]]), np.array([[1]]))[0]))
    good = parse_models(["full=a/model.pt=c.yaml", "tenth_s0=b.pt=d.yaml"]) == [("full", "a/model.pt", "c.yaml"), ("tenth_s0", "b.pt", "d.yaml")]
    refused = 0
    for items in (["full=a.pt"], ["full=a.pt=c.yaml", "full=b.pt=c.yaml"], ["a-b=a.pt=c.yaml"], ["exact=a.pt=c.yaml"], [], ["x==c.yaml"],
                  ["exact_16=a.pt=c.yaml"], ["start=a.pt=c.yaml"]):
        try:
            parse_models(items)
        except ValueError:
            refused += 1
    check("the list of models is read; a bad, repeated or reserved label, a missing part and an empty list are refused", good and refused == 8)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "one.npz")
        write(out, checks, {"full": {"model": "m", "sha256": "x"}}, path)
        with np.load(path, allow_pickle=False) as f:
            back = {k: f[k] for k in f.files}
        from lean_and_runaways_organic import own_models
        res = own_models(back, np.random.default_rng(0))
        info = json.load(open(path + ".json"))
        check("the file is read back without pickle, and eval/lean_and_runaways_organic.py reads it (the starts without a state or an energy are left out)",
              set(back) == set(out) and list(res) == ["full", "other", "broken"] and res["broken"]["starts_left_out_because_the_model_returned_no_number"] == [1]
              and res["other"]["sets"]["all starts"]["all atoms"]["starts"] == S and abs(res["other"]["sets"]["all starts"]["hydrogens"]["mistake_position_A"][0]) > 0
              and info["checks"]["2_exact_step_keeps_the_total_energy"]["passed"] and not os.path.exists(path + ".tmp"))
        before = open(path, "rb").read()
        try:
            write(out_ok, c_ok, {}, path)
            check("a file that exists is not replaced", False)
        except FileExistsError:
            check("a file that exists is not replaced, and no temporary file is left", open(path, "rb").read() == before and sorted(os.listdir(tmp)) == ["one.npz", "one.npz.json"])
        os.unlink(path)                                                                 # the .json of another program is still there
        try:
            write(out_ok, c_ok, {}, path)
            check("a .json that exists stops the writing before anything is written", False)
        except FileExistsError:
            check("a .json that exists stops the writing before anything is written", sorted(os.listdir(tmp)) == ["one.npz.json"])
        path2 = os.path.join(tmp, "two.npz")
        write(out_ok, {"c": {"passed": True, "value": float("inf"), "n": np.int64(3)}}, {}, path2)
        check("a check value that is not a number does not stop the .json (it becomes null)", json.load(open(path2 + ".json"))["checks"]["c"] == {"passed": True, "value": None, "n": 3})
        no_energy = dict(out_ok)
        no_energy["potential_eV_other"] = np.where(np.arange(S) == 2, np.nan, out_ok["potential_eV_other"])
        check("exit code 2 when a model state has no potential energy", exit_code(no_energy, c_ok) == 2)
    print("ALL PASS" if ok else "A TEST FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="results/eval/r04/trajectories.npz")
    ap.add_argument("--train_xyz", default="data/organic8/train.xyz")
    ap.add_argument("--test_xyz", default="data/organic8/test.xyz")
    ap.add_argument("--models", nargs="*", default=[], help="label=model file=config, one per model (all with a step of 8 fs)")
    ap.add_argument("--reference", help="the label of the model R04's file was made with (check 1)")
    ap.add_argument("--out")
    ap.add_argument("--worker_python", default="/storage3/lauren/code/flashmd/.venv/bin/python")
    ap.add_argument("--worker_gpus", default="", help="the graphics cards for the workers, for example 0,1,2,3 (no default: other people use the nodes)")
    ap.add_argument("--workers_per_gpu", type=int, default=3)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.out or not args.out.endswith(".npz"):
        ap.error("give --out, a file name that ends in .npz")
    try:
        models = parse_models(args.models)
    except ValueError as e:
        ap.error(str(e))
    if args.reference is not None and args.reference not in [m[0] for m in models]:
        ap.error(f"--reference {args.reference} is not one of the labels")
    if not args.worker_gpus:
        sys.exit("name the graphics cards for the workers with --worker_gpus (for example 0,1,2,3)")
    for path in (args.out, args.out + ".json"):
        if os.path.exists(path):
            sys.exit(f"{path} exists; nothing is overwritten")
    for _, model, config in models:
        for path in (model, config):
            if not os.path.isfile(path):
                sys.exit(f"{path} does not exist")
    from energy_saved_organic import read_cells
    from eval.rollout_error_organic import Exact, make_F
    with np.load(args.traj, allow_pickle=False) as f:
        z = {k: f[k] for k in ("numbers", "split", "molecule", "frame", "stride_fs", "truth_q", "truth_p", "model_dq", "model_dp")}
    assert float(z["stride_fs"]) == STRIDE_FS, "R04's file is expected to be saved every 8 fs"
    present = z["numbers"] > 0
    n_atoms = present.sum(1)
    assert all(present[s, :n_atoms[s]].all() for s in range(len(n_atoms))), "a molecule's atoms are not the first entries of its row"
    cells = read_cells(z, args.train_xyz, args.test_xyz)
    print(f"boxes read for {len(cells)} starts", flush=True)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Fs, info = {}, {}
    for label, model, config in models:
        Fs[label] = make_F(model, config, device)[0]                                    # refuses a model whose own step is not 8 fs
        info[label] = {"model": os.path.abspath(model), "config": os.path.abspath(config), "sha256": sha256(model)}
        print(f"{label}: {info[label]}", flush=True)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    logs = os.path.join(out_dir, f"workers_one_step_own_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(logs)
    exact = Exact(args.worker_python, [int(g) for g in args.worker_gpus.split(",")], args.workers_per_gpu, logs)
    try:
        out, checks = build(z, n_atoms, cells, Fs, exact, args.reference)
    finally:
        exact.close()
    write(out, checks, info, args.out)
    print("wrote", args.out, flush=True)
    sys.exit(exit_code(out, checks))


if __name__ == "__main__":
    main()
