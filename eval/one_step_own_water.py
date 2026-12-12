"""
One step of each of our own water models from stored states of the test runs, with the exact state after the same
time and the potential energy of every state. The water half of the experiment "lean and runaways"; the numbers are
then taken from its file by eval/lean_and_runaways_organic.py --one_step_own (the measures do not depend on the
system). See experiments/lean_and_runaways/card.md.

Starts: stored frames of the test runs (q-TIP4P/f liquid water, stored every 0.25 fs), at the start times of R01
(0, 500, 1000 and 1500 fs of every run). For every model named on the command line (a label, the exported model
file and its training config; the step length and whether the model predicts the momentum or its change are read
from the config):
  one step F(x) from every start (eval/eval_onestep._metatrain_one_step, no corrections of any kind);
  the exact state G(x) after the model's step length, computed from the same start (eval/exact_pool_water.py,
  velocity Verlet, 0.25 fs steps), once per step length;
  the potential energy of the start, of every exact state and of every model state (the same force field).
Models with different step lengths are in one file but are measured against different exact states: a row of one
step length is not better or worse than a row of another by its position mistake alone.

Written to <out> (.npz): numbers, masses, split (always "water"), molecule (the run a start comes from; draws for
the spread are made by run), frame (the start's index in its run), q0, p0, potential_eV_start, labels, step_fs (one
per label), for every step length T (fs, a whole number) q_exact_<T>, p_exact_<T>, potential_eV_exact_<T>, and for
every label q_<label>, p_<label>, potential_eV_<label>. Next to it <out>.json: the model files and the checks.

Checks, printed with PASS or FAIL (the file is written either way):
  1. the exact state after each step length equals the frame stored in the run at that time (R01's limits: position
     difference within 2 rounding steps of the stored file, momentum difference within 1e-2 of the momentum spread);
  2. the exact step keeps the total energy: change below 1 K per atom (energy / 1.5 kB) for every start and step length;
  3. for the model named with --reference (a 16 fs model): the step computed here equals the batched step of the
     water rollouts (eval/rollout_water.batched_step), with the limits of that script's own comparison
     (check_onestep): largest coordinate difference below 1e-5 of the coordinate (or 1e-5 A below 1 A: the models
     compute in single precision and the positions are not wrapped into the box), largest momentum difference below
     1e-5 of the momentum spread.
Exit code: 0 = written, every check passed, every model state a number; 3 = written, a check failed or was not
made; 2 = written, checks passed, but a model state is not a number or has no potential energy; anything else = an
error or a refusal, nothing written. Nothing is overwritten.

  MAIN_GPU=2 bash scripts/run_lean_one_step.sh water                            (the usual way), or by hand:
  source env_train.sh
  python eval/one_step_own_water.py --out results/eval/lean_and_runaways/one_step_own_water.npz --reference full16 \
      --models full16=results/runs/flashmd_water16_scratch/model.pt=configs/flashmd_water16_scratch.yaml \
               full4=results/runs/flashmd_water4_scratch/model.pt=configs/flashmd_water4_scratch.yaml
  python eval/one_step_own_water.py --selftest
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakdown_water import KB  # noqa: E402
from one_step_own_organic import exit_code, parse_models, sha256, write  # noqa: E402

RAW_FS = 0.25
LIMIT_ENERGY_K = 1.0
LIMIT_STEP_Q, LIMIT_STEP_P = 1e-5, 1e-5


def stored_quantum(x):
    """i-PI writes xyz values with 6 significant figures: the rounding step of each value (as eval/qtip4pf_ase.py)."""
    return 10.0 ** (np.floor(np.log10(np.maximum(np.abs(x), 1e-12))) - 5)


def raw_steps(step_fs):
    n = int(round(step_fs / RAW_FS))
    assert abs(n * RAW_FS - step_fs) < 1e-9 and n >= 1, f"{step_fs} fs is not a whole number of {RAW_FS} fs steps"
    return n


def kinetic(P, masses):
    """P [S, N, 3], masses [N] -> kinetic energy per start (eV)."""
    return ((P ** 2).sum(-1) / (2 * masses[None])).sum(1)


def build(numbers, cell, masses, run_of, frame_of, X0q, X0p, stored, models, exact, reference=None, log=print):
    """numbers [N], cell (box lengths), masses [N]; run_of, frame_of [S]; X0q, X0p [S, N, 3] the starts; stored
    {raw steps: (q, p)} the frames stored in the runs that many raw steps after each start; models [(label, step in
    fs, F)] with F(q, p) -> (q1, p1) for one system; exact: .step(Q, P, raw steps) -> (Q1, P1, ok) and .energy(Q).
    reference: None or (label, Fb) with Fb(Q, P) -> (Q1, P1) the batched step. Returns (arrays for the file, checks)."""
    S, N = X0q.shape[:2]
    unit = 1.5 * KB * N
    assert np.isfinite(X0q).all() and np.isfinite(X0p).all(), "a start holds a value that is not a number"
    out = {"numbers": np.tile(np.asarray(numbers, np.int32), (S, 1)), "masses": np.tile(np.asarray(masses, float), (S, 1)),
           "split": np.array(["water"] * S), "molecule": np.asarray(run_of), "frame": np.asarray(frame_of), "q0": X0q, "p0": X0p,
           "labels": np.array([m[0] for m in models]), "step_fs": np.array([float(m[1]) for m in models])}
    out["potential_eV_start"] = np.asarray(exact.energy(X0q), float)
    assert np.isfinite(out["potential_eV_start"]).all(), "a start has no potential energy"
    e0 = kinetic(X0p, masses) + out["potential_eV_start"]
    checks = {"1_exact_state_equals_the_stored_frame": {}, "2_exact_step_keeps_the_total_energy": {}}
    rms = lambda d: float(np.sqrt((d ** 2).mean()))  # noqa: E731
    for T in sorted(set(float(m[1]) for m in models)):
        assert T == int(T), "a step length that is not a whole number of fs has no name in the file"
        n_raw = raw_steps(T)
        Gq, Gp, ok = exact.step(X0q, X0p, n_raw)
        assert np.all(ok) and np.isfinite(Gq).all() and np.isfinite(Gp).all(), f"the exact dynamics failed for a start at {T:g} fs"
        assert np.abs(Gq - X0q).max() < 0.5 * float(np.min(cell)), f"{T:g} fs: an atom of the exact state is more than half a box from its start (wrapped?)"
        v = np.asarray(exact.energy(Gq), float)
        assert np.isfinite(v).all(), f"an exact state at {T:g} fs has no potential energy"
        out[f"q_exact_{int(T)}"], out[f"p_exact_{int(T)}"], out[f"potential_eV_exact_{int(T)}"] = Gq, Gp, v
        if n_raw in stored:
            sq, sp = stored[n_raw]
            w_q = max(rms(Gq[i] - sq[i]) / (2 * np.sqrt((stored_quantum(sq[i]) ** 2).mean())) for i in range(S))
            w_p = max(rms(Gp[i] - sp[i]) / rms(sp[i]) for i in range(S))
            good = bool(w_q <= 1.0 and w_p <= 1e-2)
            checks["1_exact_state_equals_the_stored_frame"][f"{T:g} fs"] = {"largest_position_difference_of_its_limit": float(w_q),
                                                                           "largest_momentum_difference_of_the_momentum_spread": float(w_p), "passed": good}
            log(f"check 1, {T:g} fs: exact state against the stored frame: position {w_q:.2f} of its limit, momentum {w_p:.2e} of the spread (limit 1e-2)  "
                f"{'PASS' if good else 'FAIL'}", flush=True)
        else:
            checks["1_exact_state_equals_the_stored_frame"][f"{T:g} fs"] = {"passed": False, "reason": "not made: no stored frame was given for this time"}
            log(f"check 1, {T:g} fs: NOT MADE (no stored frame for this time): counted as not passed", flush=True)
        drift = (kinetic(Gp, masses) + v - e0) / unit
        good = bool(np.abs(drift).max() < LIMIT_ENERGY_K)
        checks["2_exact_step_keeps_the_total_energy"][f"{T:g} fs"] = {"largest_change_K_per_atom": float(np.abs(drift).max()), "mean_change_K_per_atom": float(drift.mean()),
                                                                     "passed": good}
        log(f"check 2, {T:g} fs: total energy of the exact state against the start: largest change {np.abs(drift).max():.3g} K per atom  {'PASS' if good else 'FAIL'}", flush=True)
    for label, T, F in models:
        q, p = np.full(X0q.shape, np.nan), np.full(X0p.shape, np.nan)
        for s in range(S):
            q1, p1 = F(X0q[s].copy(), X0p[s].copy())
            assert np.shape(q1) == (N, 3) and np.shape(p1) == (N, 3), f"{label}, start {s}: a state of the wrong shape"
            q[s], p[s] = q1, p1
        fin = np.isfinite(q).all((1, 2)) & np.isfinite(p).all((1, 2))
        far = int((np.abs(q[fin] - X0q[fin]).max((1, 2)) >= 0.5 * float(np.min(cell))).sum()) if fin.any() else 0
        v = np.full(S, np.nan)
        if fin.any():
            v[fin] = np.asarray(exact.energy(q[fin]), float)
        out[f"q_{label}"], out[f"p_{label}"], out[f"potential_eV_{label}"] = q, p, v
        log(f"{label} ({T:g} fs): one model step from {S} starts; states that are not a number: {int((~fin).sum())}; states with an atom more than half a box "
            f"from its start: {far}; states with a potential energy: {int(np.isfinite(v).sum())}", flush=True)
    if reference is None:
        checks["3_step_equals_the_batched_step_of_the_rollouts"] = {"passed": False, "reason": "not made: no reference model named"}
        log("check 3: NOT MADE (no reference model named): counted as not passed", flush=True)
    else:
        label, Fb = reference
        bq, bp = Fb(X0q, X0p)
        dq = np.abs(out[f"q_{label}"] - bq) / np.maximum(np.abs(bq), 1.0)              # relative to the coordinate, as rollout_water.check_onestep
        dp = np.abs(out[f"p_{label}"] - bp) / rms(X0p)
        good = bool(np.isfinite(dq).all() and np.isfinite(dp).all() and dq.max() < LIMIT_STEP_Q and dp.max() < LIMIT_STEP_P)
        checks["3_step_equals_the_batched_step_of_the_rollouts"] = {"model": label, "largest_coordinate_difference_relative": float(np.nanmax(dq)) if np.isfinite(dq).any() else None,
                                                                    "largest_momentum_difference_of_the_momentum_spread": float(np.nanmax(dp)) if np.isfinite(dp).any() else None,
                                                                    "passed": good}
        log(f"check 3: {label} against the batched step of the rollouts: largest coordinate difference {checks['3_step_equals_the_batched_step_of_the_rollouts']['largest_coordinate_difference_relative']} "
            f"of the coordinate, largest momentum difference {checks['3_step_equals_the_batched_step_of_the_rollouts']['largest_momentum_difference_of_the_momentum_spread']} of the spread  "
            f"{'PASS' if good else 'FAIL'}", flush=True)
    return out, checks


def start_indices(starts_fs):
    """"0,500,1000" (fs within a run) -> indices of the stored frames (one every 0.25 fs). Refuses a negative or
    repeated time and a time between two stored frames."""
    out = []
    for t in (float(x) for x in starts_fs.split(",")):
        if t < 0:
            raise ValueError(f"a start time of {t:g} fs is before the run")
        i = 0 if t == 0 else raw_steps(t)
        if i in out:
            raise ValueError(f"the start time {t:g} fs is given twice")
        out.append(i)
    return out


def read_starts(run_names, runs_root, start_idx, need, read_run):
    """The stored frames of every run at the indices start_idx, and the frames `need` raw steps later (need: list of
    numbers of raw steps). read_run(folder) -> {"q", "p" [T, N, 3], "numbers" [N], "cell" (box lengths)}. Returns
    numbers, cell, X0q, X0p [S, N, 3], run_of [S] (the run's name), frame_of [S], stored {raw steps: (q, p)}, with
    S = runs x start times, in the order of run_names and, inside a run, of start_idx."""
    X0q, X0p, run_of, frame_of, stored = [], [], [], [], {n: ([], []) for n in need}
    numbers = cell = None
    for name in run_names:
        r = read_run(os.path.join(runs_root, name))
        if numbers is None:
            numbers, cell = np.asarray(r["numbers"]), np.asarray(r["cell"], float)
            assert len(numbers) % 3 == 0 and (numbers[0::3] == 8).all() and (numbers[1::3] == 1).all() and (numbers[2::3] == 1).all(), \
                "atoms are not in O H H order per molecule"
        assert np.array_equal(r["numbers"], numbers) and np.allclose(r["cell"], cell), f"{name}: other atoms or another box than the first run"
        for i in start_idx:
            assert i + max(need) < len(r["q"]), f"start {i} leaves no stored frame {max(need) * RAW_FS:g} fs later in {name}"
            X0q.append(r["q"][i].copy()); X0p.append(r["p"][i].copy()); run_of.append(name); frame_of.append(i)
            for n in need:
                stored[n][0].append(r["q"][i + n].copy()); stored[n][1].append(r["p"][i + n].copy())
        del r
    return numbers, cell, np.stack(X0q), np.stack(X0p), np.array(run_of), np.array(frame_of), {n: (np.stack(a), np.stack(b)) for n, (a, b) in stored.items()}


def make_F(model_path, config, device):
    """-> (F for one system, step length in fs, masses by atomic number). The step length and the kind of momentum
    target are read from the config; the model file is refused by the step function if its own step differs."""
    import ase
    import yaml
    from eval.eval_onestep import _metatrain_one_step, load_flashmd
    arch = yaml.safe_load(open(config))["architecture"]
    step_fs, diff = float(arch["training"]["timestep"]), bool(arch["model"]["predict_momenta_as_difference"])
    masses_z = {int(k): float(v) for k, v in arch["training"]["masses"].items()}
    model = load_flashmd(model_path, step_fs, device)

    def F(numbers, cell, q, p):
        a = ase.Atoms(numbers=numbers, positions=q, cell=np.asarray(cell, float), pbc=True)
        a.set_momenta(p, apply_constraint=False)
        q1, p1 = _metatrain_one_step(a, model, step_fs, device, True, diff, masses_z)
        return np.asarray(q1, float), np.asarray(p1, float)
    return F, step_fs, masses_z, diff, model


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    rng = np.random.default_rng(0)
    S, N = 5, 6
    numbers = np.array([8, 1, 1, 8, 1, 1])
    masses = np.array([15.9994, 1.00794, 1.00794] * 2)
    cell = np.array([12.0, 12.0, 12.0])
    X0q = rng.uniform(1, 11, size=(S, N, 3))
    X0p = rng.normal(size=(S, N, 3)) * np.sqrt(masses * 0.03)[None, :, None]
    k_spring = 0.5

    class Exact:                                                                        # stand-in: every atom on its own spring to the box centre, solved exactly
        def __init__(self, lose=0.0):
            self.lose = lose

        def step(self, Q, P, n_raw):
            t = n_raw * RAW_FS * 0.02
            w = np.sqrt(k_spring / masses)[None, :, None]
            x, v = Q - 6.0, P / masses[None, :, None]
            x1 = x * np.cos(w * t) + v / w * np.sin(w * t)
            v1 = (v * np.cos(w * t) - x * w * np.sin(w * t)) * (1 - self.lose)
            return x1 + 6.0, v1 * masses[None, :, None], np.ones(len(Q), bool)

        def energy(self, Q):
            return np.array([0.5 * k_spring * ((q - 6.0) ** 2).sum() if np.isfinite(q).all() else np.nan for q in Q])
    ex = Exact()
    G16, G4 = ex.step(X0q, X0p, 64), ex.step(X0q, X0p, 16)
    rounded = lambda a: np.round(a / stored_quantum(a)) * stored_quantum(a)  # noqa: E731
    stored = {64: (rounded(G16[0]), rounded(G16[1])), 16: (rounded(G4[0]), rounded(G4[1]))}

    def model(n_raw, shrink):
        def F(q, p):
            q1, p1, _ = ex.step(q[None], p[None], n_raw)
            return q1[0] + 0.001, p1[0] * shrink
        return F

    def broken(q, p):
        return q * np.nan, p
    lines = []
    models = [("full16", 16.0, model(64, 0.99)), ("tenth16", 16.0, model(64, 0.95)), ("full4", 4.0, model(16, 1.0)), ("broken", 4.0, broken)]
    batched = lambda Q, P: (ex.step(Q, P, 64)[0] + 0.001, ex.step(Q, P, 64)[1] * 0.99)  # noqa: E731
    out, checks = build(numbers, cell, masses, np.array(["r0", "r0", "r1", "r1", "r2"]), np.arange(S), X0q, X0p, stored, models, ex, ("full16", batched),
                        log=lambda *a, **k: lines.append(a[0]))
    check("layout: one exact state per step length, one model state per label, the right exact state for each",
          sorted(k for k in out if k.startswith("q_exact")) == ["q_exact_16", "q_exact_4"] and np.allclose(out["q_exact_16"], G16[0]) and np.allclose(out["p_exact_4"], G4[1])
          and np.allclose(out["p_tenth16"], G16[1] * 0.95) and np.allclose(out["q_full4"], G4[0] + 0.001) and list(out["step_fs"]) == [16.0, 16.0, 4.0, 4.0]
          and out["numbers"].shape == (S, N) and out["masses"].shape == (S, N) and (out["split"] == "water").all())
    check("potential energies of the starts, the exact states and the model states; a state that is not a number has none",
          np.allclose(out["potential_eV_start"], ex.energy(X0q)) and np.allclose(out["potential_eV_exact_4"], ex.energy(G4[0]))
          and np.allclose(out["potential_eV_full16"], ex.energy(G16[0] + 0.001)) and np.isnan(out["potential_eV_broken"]).all() and np.isnan(out["q_broken"]).all())
    fine = {**out, "labels": out["labels"][:3]}                                         # the same file without the model whose states are not numbers
    check("the three checks pass on a consistent case; exit code 2 because one model's states are not numbers, 0 without that model",
          len(checks["1_exact_state_equals_the_stored_frame"]) == 2 and exit_code(out, checks) == 2 and exit_code(fine, checks) == 0)
    _, c = build(numbers, cell, masses, np.array(["r0"] * S), np.arange(S), X0q, X0p, {64: stored[64]}, models[:3], ex, ("full16", batched), log=lambda *a, **k: None)
    check("a step length without a stored frame counts as not passed", exit_code(fine, c) == 3 and c["1_exact_state_equals_the_stored_frame"]["16 fs"]["passed"]
          and not c["1_exact_state_equals_the_stored_frame"]["4 fs"]["passed"])
    bad = {64: (stored[64][0] + 1e-3, stored[64][1]), 16: stored[16]}
    _, c = build(numbers, cell, masses, np.array(["r0"] * S), np.arange(S), X0q, X0p, bad, models[:3], ex, ("full16", batched), log=lambda *a, **k: None)
    check("check 1 fails when the stored frame is another state", not c["1_exact_state_equals_the_stored_frame"]["16 fs"]["passed"]
          and c["1_exact_state_equals_the_stored_frame"]["4 fs"]["passed"])
    _, c = build(numbers, cell, masses, np.array(["r0"] * S), np.arange(S), X0q, X0p, {}, [("full16", 16.0, model(64, 0.99))], Exact(lose=0.02), None, log=lambda *a, **k: None)
    check("check 2 fails for exact dynamics that loses energy; check 3 without a reference counts as not passed",
          not c["2_exact_step_keeps_the_total_energy"]["16 fs"]["passed"] and not c["3_step_equals_the_batched_step_of_the_rollouts"]["passed"])
    _, c = build(numbers, cell, masses, np.array(["r0"] * S), np.arange(S), X0q, X0p, stored, models[:3], ex, ("tenth16", batched), log=lambda *a, **k: None)
    check("check 3 fails when the two step functions differ in the momenta", not c["3_step_equals_the_batched_step_of_the_rollouts"]["passed"]
          and c["3_step_equals_the_batched_step_of_the_rollouts"]["largest_coordinate_difference_relative"] < 1e-9)
    shifted = lambda Q, P: (batched(Q, P)[0] + 2e-4, batched(Q, P)[1])  # noqa: E731
    _, c = build(numbers, cell, masses, np.array(["r0"] * S), np.arange(S), X0q, X0p, stored, models[:3], ex, ("full16", shifted), log=lambda *a, **k: None)
    check("check 3 fails when they differ in the positions only", not c["3_step_equals_the_batched_step_of_the_rollouts"]["passed"]
          and c["3_step_equals_the_batched_step_of_the_rollouts"]["largest_momentum_difference_of_the_momentum_spread"] < 1e-9)
    far = lambda Q, P: (batched(Q, P)[0] * (1 + 5e-6), batched(Q, P)[1])  # noqa: E731
    _, c = build(numbers, cell, masses, np.array(["r0"] * S), np.arange(S), X0q, X0p, stored, models[:3], ex, ("full16", far), log=lambda *a, **k: None)
    check("check 3 is relative to the coordinate: a difference of 5e-6 of a coordinate of 10 A passes", c["3_step_equals_the_batched_step_of_the_rollouts"]["passed"])
    bad_p = {64: (stored[64][0], stored[64][1] * 1.05), 16: stored[16]}
    _, c = build(numbers, cell, masses, np.array(["r0"] * S), np.arange(S), X0q, X0p, bad_p, models[:3], ex, ("full16", batched), log=lambda *a, **k: None)
    check("check 1 fails when only the stored momenta are another state's", not c["1_exact_state_equals_the_stored_frame"]["16 fs"]["passed"]
          and c["1_exact_state_equals_the_stored_frame"]["16 fs"]["largest_position_difference_of_its_limit"] <= 1.0)

    def fake_run(folder):                                                               # a stored run: frame t of run r holds the value 1000 r + t everywhere
        r_ = int(os.path.basename(folder)[3:])
        t_ = np.arange(9000.0)[:, None, None]
        return {"q": 1000 * r_ + t_ + np.zeros((9000, 6, 3)), "p": -(1000 * r_ + t_) + np.zeros((9000, 6, 3)), "numbers": numbers, "cell": cell}
    idx = start_indices("0,500,1500")
    nb, cl, Aq, Ap, r_of, f_of, st = read_starts(["run3", "run7"], "/somewhere", idx, [4, 64], fake_run)
    check("reading the starts: start times in fs become frame indices (500 fs = frame 2000); every start carries its own run's name; the stored frames are 4 and 64 frames later",
          idx == [0, 2000, 6000] and list(r_of) == ["run3"] * 3 + ["run7"] * 3 and list(f_of) == [0, 2000, 6000] * 2
          and np.array_equal(Aq[:, 0, 0], [3000, 5000, 9000, 7000, 9000, 13000]) and np.array_equal(Ap[:, 0, 0], -Aq[:, 0, 0])
          and np.array_equal(st[4][0][:, 0, 0], Aq[:, 0, 0] + 4) and np.array_equal(st[64][1][:, 0, 0], -(Aq[:, 0, 0] + 64)) and Aq.shape == (6, 6, 3))
    refused = 0
    for bad_s in ("0,-500", "0,500,500", "0,0.3"):
        try:
            start_indices(bad_s)
        except (ValueError, AssertionError):
            refused += 1
    check("a negative, repeated or off-grid start time is refused; a start too close to the end of a run too",
          refused == 3 and _raises(lambda: read_starts(["run3"], "/x", [8990], [64], fake_run)))
    check("exit code: an empty group of checks does not count as passed", exit_code(fine, {"a": {}, "b": {"passed": True}}) == 3
          and exit_code(fine, {"a": {"x": {"passed": True}}, "b": {"passed": True}}) == 0 and exit_code(fine, {}) == 3)
    check("raw steps: 16 fs = 64, 1 fs = 4; 0.3 fs is refused", raw_steps(16.0) == 64 and raw_steps(1.0) == 4 and _raises(lambda: raw_steps(0.3)))
    check("kinetic energy by hand", abs(kinetic(np.array([[[1.0, 2, 2], [0, 0, 3]]]), np.array([2.0, 9.0]))[0] - (9 / 4 + 9 / 18)) < 1e-12)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "w.npz")
        write(out, checks, {"full16": {"model": "m"}}, path)
        with np.load(path, allow_pickle=False) as f:
            back = {k: f[k] for k in f.files}
        from lean_and_runaways_organic import own_models
        res = own_models(back, np.random.default_rng(0))
        a16, a10, a4 = (res[k]["sets"]["all starts"]["all atoms"] for k in ("full16", "tenth16", "full4"))
        e4 = res["full4"]["energy_of_the_models_state_minus_the_exact_states_K"]["all starts"]
        check("eval/lean_and_runaways_organic.py reads the file: each model against the exact state of its own step length, with the file's masses",
              list(res) == ["full16", "tenth16", "full4", "broken"] and abs(a16["speed_answered_for_a_true_100"][0] - 99) < 1e-9 and abs(a10["speed_answered_for_a_true_100"][0] - 95) < 1e-9
              and abs(a4["speed_answered_for_a_true_100"][0] - 100) < 1e-9 and abs(a4["mistake_position_A"][0] - 0.001 * np.sqrt(3)) < 1e-9
              and abs(a16["lean"][0] - 100) < 1e-6 and abs(e4["kinetic"][0]) < 1e-9 and e4["starts"] == S
              and res["broken"]["starts_left_out_because_the_model_returned_no_number"] == list(range(S)) and list(res["full16"]["sets"]) == ["all starts", "colder half of the starts", "hotter half of the starts"])
        m_O = np.where(numbers == 8, 15.9994, 1.00794)
        per = 2 * 1.5 * KB * N * S
        want = (((G16[1] * 0.99) ** 2).sum(-1) / m_O[None] - (G16[1] ** 2).sum(-1) / m_O[None]).sum() / per
        check("the kinetic energy uses the masses of the file (i-PI's), not ASE's", abs(a16["kinetic_energy_minus_exact_K"][0] - want) < 1e-9 * abs(want))
    print("ALL PASS" if ok else "A TEST FAILED")
    return ok


def _raises(f):
    try:
        f()
    except AssertionError:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[], help="label=model file=config, one per model")
    ap.add_argument("--reference", help="the label of a 16 fs model for check 3")
    ap.add_argument("--runs_root", default="/storage3/lauren/data/water")
    ap.add_argument("--manifest", default="data/water/pairs/16fs/manifest.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--starts_fs", default="0,500,1000,1500", help="start times within each stored run (fs)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.out or not args.out.endswith(".npz"):
        ap.error("give --out, a file name that ends in .npz")
    try:
        named = parse_models(args.models)
    except ValueError as e:
        ap.error(str(e))
    if args.reference is not None and args.reference not in [m[0] for m in named]:
        ap.error(f"--reference {args.reference} is not one of the labels")
    for path in (args.out, args.out + ".json"):
        if os.path.exists(path):
            sys.exit(f"{path} exists; nothing is overwritten")
    for _, model, config in named:
        for path in (model, config):
            if not os.path.isfile(path):
                sys.exit(f"{path} does not exist")
    import shutil
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    from eval.qtip4pf_ase import read_run
    run_names = json.load(open(args.manifest))["split"]["runs"][args.split]
    try:
        start_idx = start_indices(args.starts_fs)
    except (ValueError, AssertionError) as e:
        ap.error(str(e))
    # the model configs are read before anything is loaded, to know which stored frames are needed
    import yaml
    steps = {label: float(yaml.safe_load(open(config))["architecture"]["training"]["timestep"]) for label, _, config in named}
    need = sorted(set(raw_steps(T) for T in steps.values()))
    masses_z = {int(k): float(v) for k, v in yaml.safe_load(open(named[0][2]))["architecture"]["training"]["masses"].items()}
    first = read_run(os.path.join(args.runs_root, run_names[0]))                        # only for the atoms and the box, which the pool needs
    numbers, cell = np.asarray(first["numbers"]), np.asarray(first["cell"], float)
    del first
    masses = np.array([masses_z[int(z)] for z in numbers])

    from eval.exact_pool_water import ExactWater
    assert "torch" not in sys.modules, "torch was imported before the worker processes were made"
    exact = ExactWater(args.workers, numbers, cell, masses)                             # before torch is imported: the workers never see the graphics card
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        models, info, reference = [], {}, None
        for label, model_path, config in named:                                         # the models first: the card is used right after it was checked
            F, T, mz, diff, model = make_F(model_path, config, device)
            assert mz == masses_z, f"{label}: its config has other masses than the first model's"
            assert T == steps[label]
            models.append((label, T, (lambda q, p, F=F: F(numbers, cell, q, p))))
            info[label] = {"model": os.path.abspath(model_path), "config": os.path.abspath(config), "sha256": sha256(model_path), "step_fs": T,
                           "predicts_the_change_of_momentum": diff}
            print(f"{label}: {info[label]}", flush=True)
            if label == args.reference:
                assert T == 16.0 and not diff, "the reference model for check 3 must be a 16 fs model that predicts the momentum itself"
                from eval.rollout_error_water import make_F as make_batched
                reference = (label, make_batched(model, numbers, cell, masses, device))
        numbers2, cell2, X0q, X0p, run_of, frame_of, stored = read_starts(run_names, args.runs_root, start_idx, need, read_run)
        assert np.array_equal(numbers2, numbers) and np.allclose(cell2, cell)
        print(f"{len(X0q)} starts from {len(run_names)} {args.split} runs", flush=True)
        out, checks = build(numbers, cell, masses, run_of, frame_of, X0q, X0p, stored, models, exact, reference)
    finally:
        exact.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write(out, checks, info, args.out)
    print("wrote", args.out, flush=True)
    sys.exit(exit_code(out, checks))


if __name__ == "__main__":
    main()
