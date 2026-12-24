"""
Pump times lifetime: can the long-run errors of a rolled-out water model be predicted from its
one-step mistakes and from how fast exact dynamics forgets a disturbance?
See experiments/pump_lifetime/card.md. CPU only; nothing here calls the model.

The rule being tested. Take any property f of a state (for example the temperature of the
hydrogens minus that of the oxygens). Write, for the exact dynamics,
    value(z) = sum over n = 0, 1, 2, ... of ( mean of f after n exact steps from z  -  long-run mean of f ),
the total future excess of f when starting from z. Then, for a rollout that has settled,
    (long-run mean of f in the rollout) - (long-run mean of f in exact dynamics)
        = mean over the rollout's own states z of [ value(model step from z) - value(exact step from z) ].
This is an identity for step rules that each settle into a long-run state (Schweitzer 1968, for
finite chains). Both sides are measured here separately and compared:

  left side   "measured bias": means over the settled part of the rollout minus means over exact
              dynamics from the same starts (same total energy, run by run).
  right side  two estimates, both from one-step comparisons at the rollout's own states:
              (a) direct: run exact dynamics from the model's next state and from the exact next
                  state, and add up the difference of f over the following steps ("kick response").
                  No approximation except that the sum stops after --kick_steps steps. The two
                  paths drift apart through chaos, so the noise grows with the number of steps.
              (b) from fluctuations: approximate value(z) by a linear function of a few properties
                  F(z) (below), fitted from exact dynamics alone:
                      value(z) ~ c . G . (F(z) - mean F),   G = sum_{n=0..N} C(n) C(0)^-1,
                  C(n) = covariance between F after n exact steps and F now. Then
                      predicted bias of every property = G . pump,
                      pump = mean of [ F(model's next state) - F(exact next state) ].
                  For one property with a single forgetting rate, G is its lifetime in steps and
                  this is "error = pump x lifetime".

Properties F of one box (64 molecules; atoms ordered O H H per molecule), all after removing the
motion of the box as a whole:
  trans_K, rot_K, vib_K   temperatures of whole-molecule movement, turning and vibration
                          (eval/breakdown_water.split_momenta, reviewed for R05)
  H_minus_O_K             temperature of the hydrogens minus temperature of the oxygens
  stretch_K, bend_K       energy stored in the two O-H bonds and in the H-O-H angle, per molecule,
                          divided by Boltzmann's constant: the intramolecular terms of q-TIP4P/f,
                          copied from the force driver's source (i-pi drivers/f90/pes/qtip4pf.f90,
                          subroutine intra_morse_harm; parameters in atomic units)
  near_O                  number of other oxygens between 2.65 and 2.90 A from an oxygen (the
                          first peak of the oxygen-oxygen distances), per oxygen
Two combinations are reported as well: all_atoms_K (temperature of all atoms) and intra_energy_K
(kinetic energy of vibration plus stretch plus bend, per molecule, in kelvin).

Modes
  --selftest                        numpy only, runs anywhere
  exact    exact dynamics from the starts of a rollout file, properties at every 16 fs step
  pump     for every pair of saved states (k, k+1) of a rollout: 16 fs of exact dynamics from
           state k, properties of that and of the rollout's state k+1; for some pairs also the
           kick response
  analyse  the comparison; writes a json file with every number and curve

  python eval/pump_lifetime_water.py --selftest
  python eval/pump_lifetime_water.py exact --like results/eval/e28/rollout_energy.npz --n_steps 12500 --save_states --out OUT/exact_features.npz --workers 28
  python eval/pump_lifetime_water.py pump --rollout results/eval/e28/exact_reference.npz --zero_control --kick_steps 31 --kick_from 0 --kick_every 1000 --out OUT/pump_control_exact.npz --workers 8
  python eval/pump_lifetime_water.py pump --rollout ROLLOUT.npz --out OUT/pump.npz --workers 56 --kick_steps 31 --kick_from 650 --kick_every 50
  python eval/pump_lifetime_water.py analyse --exact OUT/exact_features.npz --rollout ROLLOUT.npz --pump OUT/pump.npz --out OUT/result.json
(the card experiments/pump_lifetime/card.md has the commands as run)

Tested on: whatever the files hold. For the card: the 28 water test runs (the same liquid at
300 K as training; runs never seen in training), model flashmd_water16_scratch, rolled out with
the energy correction only (E28).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.breakdown_water import internal, kinetic, split_momenta  # noqa: E402

KB = 8.617333262e-5              # Boltzmann constant, eV per K
BOHR_A = 0.5291772108            # bohr in Angstrom, the value used in the driver source
HARTREE_EV = 27.211386245988
# q-TIP4P/f intramolecular terms (atomic units), from qtipfpf_setparameters / intra_morse_harm
DE_H, ALP, REOH, DEB_H, THETA_DEG = 0.185, 1.21, 1.78, 0.07, 107.4
NEAR_LO, NEAR_HI = 2.65, 2.90    # Angstrom
RAW_PER_STEP = 64                # 16 fs / 0.25 fs
NAMES = ["trans_K", "rot_K", "vib_K", "H_minus_O_K", "stretch_K", "bend_K", "near_O"]
MAIN = "H_minus_O_K"


def combos(n_mol):
    """Linear combinations of the properties that are reported as well: name -> weights over NAMES."""
    w_all = np.zeros(len(NAMES)); w_in = np.zeros(len(NAMES))
    w_all[0], w_all[1], w_all[2] = (3 * n_mol - 3), 3 * n_mol, 3 * n_mol
    w_all /= (9 * n_mol - 3)
    w_in[2], w_in[4], w_in[5] = 1.5, 1.0, 1.0
    return {"all_atoms_K": w_all, "intra_energy_K": w_in}


# ---------------------------------------------------------------- properties of a state

def _features_block(q, p, masses, m3, L):
    F, N, _ = q.shape
    n = N // 3
    x = q.reshape(F, n, 3, 3).copy()
    for a in (1, 2):                                   # each hydrogen next to its own oxygen (nearest periodic copy)
        d = x[:, :, a] - x[:, :, 0]
        x[:, :, a] = x[:, :, 0] + d - L * np.round(d / L)
    vbox = p.sum(1, keepdims=True) / masses.sum()      # velocity of the box as a whole
    pr = p - masses[None, :, None] * vbox
    pm = pr.reshape(F, n, 3, 3)
    vc, vr, vv = split_momenta(x, pm, m3)
    k_c, k_r, k_v = kinetic(vc, m3).sum(-1), kinetic(vr, m3).sum(-1), kinetic(vv, m3).sum(-1)
    t_trans = 2 * k_c / (KB * (3 * n - 3))
    t_rot = 2 * k_r / (KB * 3 * n)
    t_vib = 2 * k_v / (KB * 3 * n)
    ke = ((pr ** 2).sum(-1) / (2 * masses[None, :])).reshape(F, n, 3)       # eV per atom
    t_o = 2 * ke[:, :, 0].mean(-1) / (3 * KB)
    t_h = 2 * ke[:, :, 1:].mean((-1, -2)) / (3 * KB)
    bonds, ang = internal(x)                           # (F, n, 2) Angstrom, (F, n) degrees
    dr = bonds / BOHR_A - REOH
    u_s = DE_H * (ALP ** 2 * dr ** 2 - ALP ** 3 * dr ** 3 + (7.0 / 12.0) * ALP ** 4 * dr ** 4).sum(-1)   # hartree per molecule
    dang = np.radians(ang) - np.radians(THETA_DEG)
    u_b = DEB_H * dang ** 2
    to_K = HARTREE_EV / KB
    o = x[:, :, 0]
    d = o[:, :, None, :] - o[:, None, :, :]
    d = d - L * np.round(d / L)
    r = np.sqrt((d ** 2).sum(-1))
    iu = np.triu_indices(n, 1)
    rr = r[:, iu[0], iu[1]]
    near = 2.0 * ((rr >= NEAR_LO) & (rr < NEAR_HI)).sum(-1) / n
    return np.stack([t_trans, t_rot, t_vib, t_h - t_o, u_s.mean(-1) * to_K, u_b.mean(-1) * to_K, near], -1)


def features(q, p, masses, cell, chunk=256):
    """q, p [..., N, 3] (Angstrom, ASE momentum units), atoms ordered O H H per molecule; cell (3,) box
    lengths. Returns [..., len(NAMES)]. A state with a value that is not finite gives NaN."""
    q = np.asarray(q, float); p = np.asarray(p, float); masses = np.asarray(masses, float)
    lead, N = q.shape[:-2], q.shape[-2]
    assert q.shape == p.shape and N % 3 == 0 and masses.shape == (N,)
    n = N // 3
    m3 = masses[:3]
    assert np.allclose(masses.reshape(n, 3), m3[None]) and m3[0] > 10 * m3[1] and m3[1] == m3[2], "atoms are not O H H"
    L = np.asarray(cell, float)
    if L.shape == (3, 3):
        assert np.allclose(L, np.diag(np.diag(L))), "the box is not rectangular"
        L = np.diag(L)
    assert L.shape == (3,), "the box must be three lengths"
    qf, pf = q.reshape(-1, N, 3), p.reshape(-1, N, 3)
    out = np.full((qf.shape[0], len(NAMES)), np.nan)
    ok = np.isfinite(qf).all((1, 2)) & np.isfinite(pf).all((1, 2))
    idx = np.where(ok)[0]
    for s in range(0, len(idx), chunk):
        sel = idx[s:s + chunk]
        out[sel] = _features_block(qf[sel], pf[sel], masses, m3, L)
    return out.reshape(lead + (len(NAMES),))


# ---------------------------------------------------------------- the estimate from fluctuations

def centre_runs(X, energy=None):
    """X [runs, steps, d]: properties along exact dynamics. Subtracts from each run an estimate of its
    long-run mean, which the covariances below need.
    energy None: the run's own mean over its steps. The same data then fix the mean and the
      fluctuations around it, which makes every covariance too small by the variance of that mean.
      Summed over N lags, the sum for a property with a lifetime much shorter than N comes out low by
      about 2 N / steps of itself (20% for N = 625 and 6,250 steps).
    energy [runs]: every run has the same box and number of molecules, so its long-run means depend
      on the run only through its total energy. The means of the runs are replaced by a straight line
      in the energy, fitted through them: two fitted numbers per property instead of one per run,
      which makes the same error about runs / 2 times smaller."""
    m = X.mean(1)                                      # [runs, d]
    if energy is None:
        return X - m[:, None, :]
    e = np.asarray(energy, float)
    assert e.shape == (X.shape[0],) and np.ptp(e) > 0, "one total energy per run, not all equal"
    A = np.stack([np.ones_like(e), (e - e.mean()) / e.std()], 1)
    coef = np.linalg.lstsq(A, m, rcond=None)[0]
    return X - (A @ coef)[:, None, :]


def corr_runs(Xc, n_max):
    """Xc [runs, steps, d], already centred (centre_runs). Returns C [runs, n_max + 1, d, d] with
    C[b, n] = mean over t of x[t + n] x[t]^T."""
    B, T, d = Xc.shape
    assert n_max < T
    C = np.empty((B, n_max + 1, d, d))
    for b in range(B):
        x = Xc[b]
        for n in range(n_max + 1):
            C[b, n] = x[n:].T @ x[:T - n] / (T - n)
    return C


def gain(C, N):
    """C [n_max + 1, d, d] (mean over runs). G(N) = sum_{n=0..N} C[n] C[0]^-1: the best linear
    estimate, from the properties now, of their summed future excess over the next N steps."""
    S = C[:N + 1].sum(0)
    return np.linalg.solve(C[0].T, S.T).T              # S C0^-1


def closure(C, N):
    """G(N) times (1 minus the one-step map C[1] C[0]^-1). The identity if each step of exact dynamics
    were a fixed linear map of the properties plus fresh noise (so that they carry all the memory
    between them) and N covered the whole memory."""
    return gain(C, N) @ (np.eye(C.shape[-1]) - np.linalg.solve(C[0].T, C[1].T).T)


def bootstrap(values_fn, B, n_boot, seed):
    """values_fn(run indices) -> array. Returns (estimate on all runs, standard error, 2.5 and 97.5
    percentiles) from resampling the runs with replacement."""
    rng = np.random.default_rng(seed)
    est = values_fn(np.arange(B))
    draws = np.stack([values_fn(rng.integers(0, B, B)) for _ in range(n_boot)])
    return est, draws.std(0, ddof=1), np.percentile(draws, 2.5, 0), np.percentile(draws, 97.5, 0)


def mean_se(per_run):
    """per_run [runs, ...] -> mean and standard error over runs (NaN runs left out)."""
    n = np.isfinite(per_run).sum(0)
    return np.nanmean(per_run, 0), np.nanstd(per_run, 0, ddof=1) / np.sqrt(n)


# ---------------------------------------------------------------- exact dynamics (cluster only)

_calc = None


def _init():
    global _calc
    from multiprocessing.util import Finalize
    from eval.qtip4pf_ase import QTIP4PF
    _calc = QTIP4PF()
    Finalize(None, _calc.close, exitpriority=10)       # stop the driver and remove its socket when the worker exits


def _kin(p, masses):
    return float(0.5 * ((p ** 2).sum(-1) / masses).sum())


def _exact_run(job):
    from eval.qtip4pf_ase import exact_dynamics, potential_energy
    b, numbers, cell, masses, q0, p0, n_steps, keep = job
    t0 = time.time()
    e0 = potential_energy(_calc, numbers, q0, cell, masses) + _kin(p0, masses)
    _, _, rq, rp = exact_dynamics(_calc, numbers, q0, p0, cell, masses, n_steps * RAW_PER_STEP, record_every=RAW_PER_STEP)
    rq, rp = np.array(rq), np.array(rp)
    assert len(rq) == n_steps + 1, (len(rq), n_steps)
    e1 = potential_energy(_calc, numbers, rq[-1], cell, masses) + _kin(rp[-1], masses)
    return b, features(rq, rp, masses, cell), rq[1], rp[1], (rq, rp) if keep else None, e0, e1, time.time() - t0


def mode_exact(args):
    import shutil
    from multiprocessing import Pool
    from eval.qtip4pf_ase import stored_quantum
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    assert args.out and args.like, "exact needs --like and --out"
    assert not args.compare or os.path.exists(args.compare), f"no file {args.compare}"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    r = np.load(args.like, allow_pickle=True)
    numbers, cell, masses = r["numbers"], r["cell"], r["masses"]
    ref_q, ref_p = r["ref_q"], r["ref_p"]              # (runs, 126, atoms, 3): the stored true frames, every 16 fs
    assert float(r["stride_fs"]) == 16.0
    B, N = ref_q.shape[0], ref_q.shape[2]
    if args.runs:
        B = min(B, args.runs)
    n_steps = args.n_steps or int(r["saved_steps"].max())
    jobs = [(b, numbers, cell, masses, ref_q[b, 0], ref_p[b, 0], n_steps, args.save_states) for b in range(B)]
    feat = np.full((B, n_steps + 1, len(NAMES)), np.nan)
    q1 = np.empty((B, N, 3)); p1 = np.empty((B, N, 3))
    e0 = np.empty(B); e1 = np.empty(B)
    stem = args.out[:-4] if args.out.endswith(".npz") else args.out
    if args.save_states:                               # every state, for later one-step comparisons from true states: (runs, steps + 1, atoms, 3)
        sq = np.lib.format.open_memmap(stem + "_states_q.npy", mode="w+", dtype=np.float64, shape=(B, n_steps + 1, N, 3))
        sp = np.lib.format.open_memmap(stem + "_states_p.npy", mode="w+", dtype=np.float64, shape=(B, n_steps + 1, N, 3))
    t0 = time.time()
    with Pool(min(args.workers, B), initializer=_init) as pool:
        for b, f, a, c, states, x0, x1, secs in pool.imap_unordered(_exact_run, jobs):
            feat[b], q1[b], p1[b], e0[b], e1[b] = f, a, c, x0, x1
            if states is not None:
                sq[b], sp[b] = states
            print(f"run {b} ({r['runs'][b]}) done in {secs:.0f} s; {time.time() - t0:.0f} s since the start", flush=True)
        pool.close()
        pool.join()
    rms = lambda d: float(np.sqrt((d ** 2).mean()))  # noqa: E731
    worst_q = worst_p = 0.0
    ok1 = True
    for b in range(B):                                 # check 1: the stored frame at 16 fs is reproduced (limits of exact_reference_water.py)
        tol_q = 2 * np.sqrt((stored_quantum(ref_q[b, 1]) ** 2).mean())
        dq = rms(q1[b] - ref_q[b, 1]); dp = rms(p1[b] - ref_p[b, 1]) / rms(ref_p[b, 1])
        worst_q, worst_p = max(worst_q, dq / tol_q), max(worst_p, dp)
        ok1 = ok1 and dq <= tol_q and dp <= 1e-2
    print(f"check 1, stored frame at 16 fs: largest position difference {worst_q:.2f} of its limit, largest momentum "
          f"difference {worst_p:.2e} of the momentum spread (limit 1e-2): {'PASS' if ok1 else 'FAIL'}")
    drift = (e1 - e0) / (N // 3) * 1e3                 # check 2: total energy, meV per molecule
    limit = max(1.0, n_steps * 16 / 1e5)               # 1 meV per molecule per 100 ps (the limit of exact_reference_water.py at 100 ps)
    ok2 = bool(np.isfinite(drift).all() and np.abs(drift).max() <= limit)
    print(f"check 2, total energy after {n_steps * 16 / 1000:.1f} ps minus at the start: mean {drift.mean():+.4f}, largest size "
          f"{np.abs(drift).max():.4f} meV per molecule (limit {limit:.2f}): {'PASS' if ok2 else 'FAIL'}")
    ok3 = bool(np.isfinite(feat).all())
    print(f"check 3, every property is finite at every step: {'PASS' if ok3 else 'FAIL'}")
    if args.save_states:
        sq.flush(); sp.flush()
    np.savez_compressed(args.out, feat=feat, names=np.array(NAMES), runs=r["runs"][:B], like=args.like, stride_fs=16.0,
                        n_mol=N // 3, total_energy_eV=e0, energy_drift_meV_per_molecule=drift, check_reproduces_data=ok1,
                        check_conserves_energy=ok2, check_finite=ok3, states_saved=bool(args.save_states))
    print(f"written {args.out}: {B} runs of {n_steps} steps, {time.time() - t0:.0f} s")
    if args.compare:                                   # reported only, after the file is safe: an earlier exact reference from the same starts
        e = np.load(args.compare, allow_pickle=True)
        cs = np.array([int(k) for k in e["saved_steps"]])
        keep = cs <= n_steps
        fc = features(np.swapaxes(e["q"][keep][:, :B], 0, 1), np.swapaxes(e["p"][keep][:, :B], 0, 1), masses, cell)
        d = np.abs(fc - feat[:, cs[keep]])             # [runs, saved steps, properties]
        print(f"reported: largest difference of each property from {args.compare} (chaos makes any rounding difference grow)")
        for i, nm in enumerate(NAMES):
            print(f"   {nm:14s} first 1 ps {d[:, cs[keep] <= 62, i].max():.3e}   whole run {d[:, :, i].max():.3e}")
    return 0 if (ok1 and ok2 and ok3) else 1


def _pump_job(job):
    from eval.qtip4pf_ase import exact_dynamics
    i, numbers, cell, masses, q0, p0, q1, p1, kick = job
    if kick:
        _, _, rq, rp = exact_dynamics(_calc, numbers, q0, p0, cell, masses, (kick + 1) * RAW_PER_STEP, record_every=RAW_PER_STEP)
        fb = features(np.array(rq[1:]), np.array(rp[1:]), masses, cell)     # exact step from state k, then 0..kick further exact steps
        _, _, aq, ap = exact_dynamics(_calc, numbers, q1, p1, cell, masses, kick * RAW_PER_STEP, record_every=RAW_PER_STEP)
        fa = features(np.array(aq), np.array(ap), masses, cell)             # the rollout's state k+1, then 0..kick exact steps
        assert fa.shape == fb.shape == (kick + 1, len(NAMES))
        return i, fa[0], fb[0], fa, fb
    qe, pe = exact_dynamics(_calc, numbers, q0, p0, cell, masses, RAW_PER_STEP)
    return i, features(q1, p1, masses, cell), features(qe, pe, masses, cell), None, None


def mode_pump(args):
    import shutil
    from multiprocessing import Pool
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    assert args.out and args.rollout, "pump needs --rollout and --out"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    r = dict(np.load(args.rollout, allow_pickle=True))
    steps = [int(k) for k in r["saved_steps"]]
    pos = {k: i for i, k in enumerate(steps)}
    numbers, cell, masses = r["numbers"], r["cell"], r["masses"]
    q, p = r["q"], r["p"]
    B = q.shape[1] if not args.runs else min(q.shape[1], args.runs)
    assert float(r["stride_fs"]) == 16.0
    assert float(r["langevin_fs"]) == 0.0, "with a thermostat the next state is random: this comparison does not apply"
    alive = lambda k, b: bool(np.isfinite(q[pos[k], b]).all() and np.isfinite(p[pos[k], b]).all())  # noqa: E731
    pairs = [(k, b) for k in steps if k + 1 in pos and args.from_step <= k <= args.to_step
             for b in range(B) if alive(k, b) and alive(k + 1, b)]
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    is_kick = lambda k: args.kick_steps > 0 and k >= args.kick_from and (k - args.kick_from) % args.kick_every == 0  # noqa: E731
    jobs = [(i, numbers, cell, masses, q[pos[k], b], p[pos[k], b], q[pos[k + 1], b], p[pos[k + 1], b],
             args.kick_steps if is_kick(k) else 0) for i, (k, b) in enumerate(pairs)]
    P = len(pairs)
    n_kick = sum(1 for j in jobs if j[-1])
    print(f"{P} pairs of saved states (k, k+1) from {B} runs; kick response of {args.kick_steps} steps for {n_kick} of them", flush=True)
    model_next = np.full((P, len(NAMES)), np.nan); exact_next = np.full((P, len(NAMES)), np.nan)
    kick_pair = np.array([i for i, j in enumerate(jobs) if j[-1]], dtype=int)
    kpos = {int(i): j for j, i in enumerate(kick_pair)}
    kick_model = np.full((n_kick, args.kick_steps + 1, len(NAMES)), np.nan); kick_exact = np.full_like(kick_model, np.nan)
    t0 = time.time()
    done = 0
    jobs.sort(key=lambda j: -j[-1])                    # the long jobs first, so the pool does not end on a few of them
    with Pool(args.workers, initializer=_init) as pool:
        for i, fm, fe, fa, fb in pool.imap_unordered(_pump_job, jobs, chunksize=1 if n_kick else 8):
            model_next[i], exact_next[i] = fm, fe
            if fa is not None:
                kick_model[kpos[i]], kick_exact[kpos[i]] = fa, fb
            done += 1
            if done % 2000 == 0:
                print(f"{done} of {P} pairs, {time.time() - t0:.0f} s", flush=True)
        pool.close()
        pool.join()
    ok = bool(np.isfinite(model_next).all() and np.isfinite(exact_next).all() and np.isfinite(kick_model).all()
              and np.isfinite(kick_exact).all())
    print(f"check, every property of every pair is finite: {'PASS' if ok else 'FAIL'}")
    dd = model_next - exact_next
    print("state k+1 of the file minus 16 fs of exact dynamics from state k, over all pairs (the spread is between pairs):")
    for i, nm in enumerate(NAMES):
        print(f"   {nm:14s} mean {dd[:, i].mean():+.3e}   spread {dd[:, i].std(ddof=1):.3e}   largest size {np.abs(dd[:, i]).max():.3e}")
    if args.zero_control:                              # the file holds exact dynamics: every difference must vanish
        worst = max(float(np.abs(dd).max()), float(np.abs(kick_model - kick_exact).max()) if n_kick else 0.0)
        ok = ok and worst < 1e-6
        print(f"zero control, largest difference of any property at any pair and lag {worst:.3e} (limit 1e-6): {'PASS' if worst < 1e-6 else 'FAIL'}")
    np.savez_compressed(args.out, pair_step=np.array([k for k, _ in pairs]), pair_run=np.array([b for _, b in pairs]),
                        model_next=model_next, exact_next=exact_next, kick_pair=kick_pair, kick_model=kick_model,
                        kick_exact=kick_exact, kick_steps=args.kick_steps, names=np.array(NAMES), rollout=args.rollout,
                        runs=r["runs"][:B], n_mol=len(numbers) // 3, check_finite=ok)
    print(f"written {args.out}: {P} pairs, {time.time() - t0:.0f} s")
    return 0 if ok else 1


# ---------------------------------------------------------------- the comparison

def rollout_features(path):
    """Properties of the saved states of a rollout file, evenly spaced over the whole run: every step
    if every step is saved, otherwise the multiples of 10 (the layout of eval/rollout_water.py).
    Returns steps [T], feat [runs, T, d], run names, [runs, T] the share of the kinetic energy that is
    the box moving as a whole (zero in the data and in exact dynamics), and [runs, T] the hydrogen
    minus oxygen temperature with that motion left in (the definition of E28's table)."""
    r = np.load(path, allow_pickle=True)
    steps = np.array([int(k) for k in r["saved_steps"]])
    n_steps = int(steps.max())
    if len(steps) == n_steps + 1:
        idx = np.arange(len(steps))
    else:
        idx = np.where(steps % 10 == 0)[0]
        assert len(idx) == n_steps // 10 + 1, "the multiples of 10 are not all saved"
    assert (np.diff(steps[idx]) > 0).all()
    q, p = r["q"][idx], r["p"][idx]                    # (T, runs, atoms, 3)
    f = features(np.swapaxes(q, 0, 1), np.swapaxes(p, 0, 1), r["masses"], r["cell"])
    m = r["masses"]
    box = (p.sum(2) ** 2).sum(-1) / (2 * m.sum()) / (0.5 * ((p ** 2).sum(-1) / m).sum(-1))   # share of the kinetic energy that is the box moving as a whole
    ke = ((p ** 2).sum(-1) / (2 * m)).reshape(p.shape[0], p.shape[1], -1, 3)                   # eV per atom, box motion NOT removed (as E28's scores)
    raw_gap = (2 * ke[..., 1:].mean((-1, -2)) - 2 * ke[..., 0].mean(-1)) / (3 * KB)
    return steps[idx], f, [str(x) for x in r["runs"]], box.T, raw_gap.T


def verdict_for(measured, measured_se, pred, pred_lo, pred_hi):
    """The rule fixed in the card before the runs. Bands are around the measured value."""
    if not np.isfinite([measured, measured_se, pred, pred_lo, pred_hi]).all():
        return "no verdict: a value is not finite"
    if abs(measured) < 3 * measured_se:
        return "no verdict: the measured error is less than 3 standard errors from zero"
    band = lambda f: (min(measured / f, measured * f), max(measured / f, measured * f))  # noqa: E731
    lo15, hi15 = band(1.5)
    lo2, hi2 = band(2.0)
    if lo15 <= pred <= hi15 and not (pred_lo <= 0.0 <= pred_hi):
        return "holds: within a factor of 1.5 of the measured value, and its 95% interval excludes zero"
    if pred_hi < lo2 or pred_lo > hi2:
        return "fails: the 95% interval of the prediction lies wholly outside a factor of 2 of the measured value"
    return "undecided: neither of the two conditions written in the card is met"


def analyse(exact_feat, energy, roll_steps, roll_feat, pump, lo, hi, pump_from, n_list, n_head, n_boot, seed, n_mol, block=156, log=print):
    """exact_feat [runs, steps + 1, d]: exact dynamics at every step; energy [runs]: total energy of
    each run; roll_feat [runs, T, d] at roll_steps (the whole rollout); pump: the arrays of a pump
    file. Everything is paired by run (same start, so same total energy)."""
    B, T1, d = exact_feat.shape
    assert roll_feat.shape[:2] == (B, len(roll_steps)) and roll_steps.max() < T1 and max(n_list) < T1 // 2
    names = list(NAMES)
    W = combos(n_mol)
    allnames = names + list(W.keys())
    ext = lambda v: np.concatenate([v, np.stack([v @ w for w in W.values()], -1)], -1)  # noqa: E731  append the combinations
    named = lambda v: {n: float(v[j]) for j, n in enumerate(allnames)}  # noqa: E731
    out = {"names": allnames, "combinations": {k: v.tolist() for k, v in W.items()}, "runs": B, "exact_steps": int(T1 - 1),
           "window_steps": [int(lo), int(hi)], "pump_from_step": int(pump_from), "lags": [int(n) for n in n_list],
           "headline_lag": int(n_head)}

    # 1. measured bias, per run: mean of the rollout over its settled window minus the long-run mean of
    #    exact dynamics from the same start (from step lo to the end of the exact run)
    win = (roll_steps >= lo) & (roll_steps <= hi)
    assert win.sum() > 10
    assert np.isfinite(roll_feat).all(), "a rollout stopped early (states that are not finite): decide by hand what to do with that run"
    ex_win = exact_feat[:, lo:].mean(1)
    ro_win = np.nanmean(roll_feat[:, win], 1)
    bias_run = ro_win - ex_win                         # [runs, d]
    out["exact_mean"] = named(ext(ex_win.mean(0)))
    out["rollout_mean"] = named(ext(np.nanmean(ro_win, 0)))
    # the same against time since the start, in blocks, against exact dynamics at the same times
    edges = list(range(0, int(roll_steps.max()) + 1, block))
    bt, bm, bs = [], [], []
    for a, b_ in zip(edges[:-1], edges[1:]):
        sel = (roll_steps >= a) & (roll_steps < b_)
        if sel.sum() == 0:
            continue
        m, s_ = mean_se(ext(np.nanmean(roll_feat[:, sel], 1) - exact_feat[:, a:b_].mean(1)))
        bt.append(0.5 * (a + b_ - 1)); bm.append(m.tolist()); bs.append(s_.tolist())
    out["bias_against_time"] = {"step": bt, "names": allnames, "value": bm, "standard_error": bs, "block_steps": block}

    # 2. pump, per run
    step, run = pump["pair_step"], pump["pair_run"]
    diff = pump["model_next"] - pump["exact_next"]

    def pump_runs(a, b_):
        o = np.full((B, d), np.nan)
        for r_ in range(B):
            sel = (run == r_) & (step >= a) & (step <= b_)
            if sel.any():
                o[r_] = diff[sel].mean(0)
        return o
    pump_run = pump_runs(pump_from, 10 ** 9)
    assert np.isfinite(pump_run).all(), "a run has no pair at or after --pump_from"
    early_run = pump_runs(0, 124)
    have_early = bool(np.isfinite(early_run).all())
    out["pairs_used"] = int((step >= pump_from).sum())
    out["pairs_first_2ps"] = int((step <= 124).sum())
    out["pump_spread_between_pairs"] = named(ext(diff[step >= pump_from]).std(0, ddof=1))

    # 3. covariances of exact dynamics, per run. Long-run means from the straight line in the energy
    #    (centre_runs); the run's own means as a check that is known to come out lower.
    C_run = corr_runs(centre_runs(exact_feat, energy), max(n_list))
    C_own = corr_runs(centre_runs(exact_feat, None), max(n_list)).mean(0)
    Cm = C_run.mean(0)
    out["condition_number_C0"] = float(np.linalg.cond(Cm[0]))
    out["equilibrium_spread"] = named(np.concatenate([np.sqrt(np.diag(Cm[0])), [np.sqrt(w @ Cm[0] @ w) for w in W.values()]]))
    out["own_memory_steps"] = {int(N): {n: float(Cm[:N + 1, i, i].sum() / Cm[0, i, i]) for i, n in enumerate(names)} for N in n_list}
    ev = np.linalg.eigvals(gain(Cm, n_head))
    out["gain_eigenvalues_steps"] = sorted([[float(e.real), float(e.imag)] for e in ev], key=lambda t: -t[0])
    # if the properties carried all the memory between them (each step a fixed linear map of the seven
    # plus noise), this matrix would be the identity: G times (1 minus the one-step map)
    out["closure_check"] = closure(Cm, n_head).tolist()

    # 4. measured bias, pump, prediction from fluctuations at each lag, and the pump the measured bias would need
    def stat(idx):
        C = C_run[idx].mean(0)
        pm, bm_ = pump_run[idx].mean(0), bias_run[idx].mean(0)
        rows = [bm_, pm] + [gain(C, N) @ pm for N in n_list]
        rows.append(np.linalg.solve(gain(C, n_head), bm_))
        rows.append(early_run[idx].mean(0) if have_early else np.full(d, np.nan))
        return ext(np.stack(rows))
    est, se, lo95, hi95 = bootstrap(stat, B, n_boot, seed)
    pack = lambda i: {"value": named(est[i]), "standard_error": named(se[i]), "low95": named(lo95[i]), "high95": named(hi95[i])}  # noqa: E731
    out["measured_bias"] = pack(0)
    out["pump_per_step"] = pack(1)
    out["predicted_bias_from_fluctuations"] = {int(N): pack(2 + j) for j, N in enumerate(n_list)}
    out["implied_pump_per_step"] = pack(2 + len(n_list))
    out["pump_per_step_first_2ps"] = pack(3 + len(n_list))
    out["measured_bias_se_over_runs"] = named(mean_se(ext(bias_run))[1])
    out["pump_se_over_runs"] = named(mean_se(ext(pump_run))[1])
    pm_all = pump_run.mean(0)
    out["check_prediction_with_each_runs_own_mean"] = {int(N): named(ext(gain(C_own, N) @ pm_all)) for N in n_list}
    # what each property's pump contributes to the predicted bias of the main property at the headline lag
    j_main = names.index(MAIN)
    out["contributions_to_main"] = {n: float(gain(Cm, n_head)[j_main, i] * pm_all[i]) for i, n in enumerate(names)}

    # prediction against the lag where the sum stops. To first order this is also the predicted bias
    # after that many steps of a rollout that starts from a true state.
    curve_n = sorted(set(list(range(0, 63)) + list(range(63, max(n_list) + 1, 8)) + [max(n_list)]))
    out["prediction_against_lag"] = {"lag": curve_n, "names": allnames,
                                     "value": np.stack([ext(gain(Cm, N) @ pm_all) for N in curve_n]).tolist()}

    # 5. kick response (direct): running sum over lags of (model branch minus exact branch), per run
    if len(pump["kick_pair"]):
        kp = pump["kick_pair"]
        kd = pump["kick_model"] - pump["kick_exact"]   # [pairs, lags, d]
        assert np.allclose(pump["kick_model"][:, 0], pump["model_next"][kp]) and np.allclose(pump["kick_exact"][:, 0], pump["exact_next"][kp])
        K = kd.shape[1]
        krun = run[kp]
        has = [bool((krun == r_).any()) for r_ in range(B)]
        nan = np.full((K, len(allnames)), np.nan)
        cum_run = np.stack([ext(np.cumsum(kd[krun == r_], 1).mean(0)) if has[r_] else nan for r_ in range(B)])
        lag_run = np.stack([ext(kd[krun == r_].mean(0)) if has[r_] else nan for r_ in range(B)])
        m, s_ = mean_se(cum_run)
        ml, sl = mean_se(lag_run)
        pk = np.nanmean(np.stack([diff[kp][krun == r_].mean(0) if has[r_] else np.full(d, np.nan) for r_ in range(B)]), 0)
        # P5: direct estimate minus the estimate from fluctuations for the same pairs, summed to the last lag, per run
        jm = allnames.index(MAIN)
        gk = gain(Cm, K - 1)
        dif = np.array([cum_run[r_, -1, jm] - (gk @ diff[kp][krun == r_].mean(0))[names.index(MAIN)] if has[r_] else np.nan for r_ in range(B)])
        dm, ds = mean_se(dif)
        out["p5"] = {"property": MAIN, "lags_summed": int(K), "direct": float(m[-1, jm]), "direct_se": float(s_[-1, jm]),
                     "direct_minus_from_fluctuations": float(dm), "standard_error": float(ds), "within_2_standard_errors": bool(abs(dm) <= 2 * ds)}
        out["kick"] = {"pairs": int(len(kp)), "runs_with_pairs": int(sum(has)), "lags": K, "names": allnames,
                       "direct_cumulative": m.tolist(), "direct_cumulative_se": s_.tolist(),
                       "direct_per_lag": ml.tolist(), "direct_per_lag_se": sl.tolist(),
                       "from_fluctuations_cumulative": np.stack([ext(gain(Cm, N) @ pk) for N in range(K)]).tolist()}

    # 6. the rule fixed in the card, for the hydrogen-minus-oxygen temperature
    j = allnames.index(MAIN)
    row = 2 + list(n_list).index(n_head)
    v = verdict_for(est[0, j], se[0, j], est[row, j], lo95[row, j], hi95[row, j])
    clear = [n for jn, n in enumerate(allnames) if abs(est[0, jn]) > 3 * se[0, jn]]
    same = {n: bool(est[0, allnames.index(n)] * est[row, allnames.index(n)] > 0) for n in clear}
    out["p4"] = {"properties_with_a_clear_measured_error": clear, "same_sign": same, "holds": bool(all(same.values()))}
    out["rule"] = {"property": MAIN, "measured": float(est[0, j]), "measured_se": float(se[0, j]), "predicted": float(est[row, j]),
                   "predicted_se": float(se[row, j]), "predicted_low95": float(lo95[row, j]), "predicted_high95": float(hi95[row, j]),
                   "verdict": v}
    log(f"{MAIN}: measured {est[0, j]:+.2f} ({se[0, j]:.2f}) K; predicted from fluctuations at lag {n_head}: {est[row, j]:+.2f} "
        f"({se[row, j]:.2f}) K, 95% interval {lo95[row, j]:+.2f} to {hi95[row, j]:+.2f}: {v}")
    return out


def mode_analyse(args):
    e = np.load(args.exact, allow_pickle=True)
    assert bool(e["check_reproduces_data"]) and bool(e["check_conserves_energy"]) and bool(e["check_finite"]), "the exact file failed its checks"
    X = e["feat"]
    assert [str(n) for n in e["names"]] == NAMES
    steps, rf, runs, box, raw_gap = rollout_features(args.rollout)
    B = X.shape[0]
    assert runs[:B] == [str(x) for x in e["runs"]], "the rollout and the exact file do not hold the same runs in the same order"
    pz = dict(np.load(args.pump, allow_pickle=True))
    assert bool(pz["check_finite"]) and [str(n) for n in pz["names"]] == NAMES
    assert [str(x) for x in pz["runs"]] == [str(x) for x in e["runs"]], "the pump file holds other runs"
    assert os.path.basename(str(pz["rollout"])) == os.path.basename(args.rollout), "the pump file was made from another rollout file"
    n_list = [int(n) for n in args.lags.split(",")]
    assert args.headline_lag in n_list
    out = analyse(X, e["total_energy_eV"], steps, rf[:B], pz, args.lo, args.hi, args.pump_from, n_list, args.headline_lag,
                  args.n_boot, args.seed, int(e["n_mol"]))
    win = (steps >= args.lo) & (steps <= args.hi)
    out.update({"exact": args.exact, "rollout": args.rollout, "pump": args.pump, "rollout_frames_every_steps": int(steps[1] - steps[0]),
                "box_motion_share_of_kinetic_energy": float(np.nanmean(box[:B][:, win])),
                "rollout_H_minus_O_K_with_box_motion_left_in": [float(v) for v in mean_se(np.nanmean(raw_gap[:B][:, win], 1))],
                "energy_spread_between_runs_eV": float(np.std(e["total_energy_eV"], ddof=1)), "tested_on": args.tested_on})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"written {args.out}")
    return 0


# ---------------------------------------------------------------- self-test (numpy only)

def _toy_step(ul, uh, theta, perm, sgn):
    c, s = np.cos(theta), np.sin(theta) * sgn
    a, b = ul, uh[perm]
    a2, b2 = c * a - s * b, s * a + c * b
    uh2 = np.empty_like(uh); uh2[perm] = b2
    return a2, uh2


def _toy_model(ul, uh, theta, shrink, perm, sgn):
    e0 = (ul ** 2).sum() + (uh ** 2).sum()
    l2, h2 = _toy_step(ul, uh, theta, perm, sgn)
    l2 = l2 * (1 - shrink)
    r = np.sqrt(e0 / ((l2 ** 2).sum() + (h2 ** 2).sum()))
    return l2 * r, h2 * r


def _toy(theta_true, theta_for_lifetime, shrink, runs, steps, n, lag, seed):
    """Light and heavy particles that swap energy (see experiments/pump_lifetime/card.md). One property:
    temperature of the heavy minus the light particles. A 'model' takes the true step, then removes a
    little kinetic energy from the light particles and rescales everything to the old total energy.
    Returns (measured bias, prediction) and their standard errors."""
    rng = np.random.default_rng(seed)
    gap = lambda a, b: (b ** 2).mean() - (a ** 2).mean()  # noqa: E731
    X = np.empty((runs, steps, 1)); bias = np.empty((runs, 1)); pump = np.empty((runs, 1)); energy = np.empty(runs)
    for r in range(runs):
        ul, uh = rng.normal(scale=np.sqrt(300.0), size=(n, 3)), rng.normal(scale=np.sqrt(300.0), size=(n, 3))
        el, eh = ul.copy(), uh.copy()
        energy[r] = (ul ** 2).sum() + (uh ** 2).sum()
        g_roll, d_pump = [], []
        for t in range(steps):
            perm, sgn = rng.permutation(n), rng.choice([-1.0, 1.0], size=(n, 1))
            X[r, t, 0] = gap(el, eh)
            el, eh = _toy_step(el, eh, theta_for_lifetime, perm, sgn)        # exact dynamics used for the lifetime
            if t >= steps // 4:
                tl, th = _toy_step(ul, uh, theta_true, perm, sgn)
                ml, mh = _toy_model(ul, uh, theta_true, shrink, perm, sgn)
                d_pump.append(gap(ml, mh) - gap(tl, th)); g_roll.append(gap(ul, uh))
            ul, uh = _toy_model(ul, uh, theta_true, shrink, perm, sgn)
        bias[r, 0] = np.mean(g_roll); pump[r, 0] = np.mean(d_pump)     # the exact long-run mean of the gap is zero
    C = corr_runs(centre_runs(X, energy), lag)

    def stat(idx):
        return np.array([bias[idx].mean(), (gain(C[idx].mean(0), lag) @ pump[idx].mean(0))[0]])
    est, se, _, _ = bootstrap(stat, runs, 300, seed)
    return est, se


def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")

    rng = np.random.default_rng(0)
    n = 27
    L = np.array([9.3, 9.3, 9.3])
    mO, mH = 15.9994, 1.00794
    masses = np.tile([mO, mH, mH], n)
    m3 = masses[:3]
    r_eq, th = REOH * BOHR_A, np.radians(THETA_DEG)

    def box(dr1=0.0, dth=0.0, turn=True, dr2=0.0, r_eq=r_eq, th=th):
        """n molecules on a 3 x 3 x 3 grid (3.1 A apart), each turned at random; bonds longer by dr1 and dr2 (A), angle wider by dth (rad)."""
        q = np.empty((n, 3, 3))
        grid = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)]) * 3.1 + 0.4
        for a in range(n):
            mol = np.array([[0, 0, 0], [(r_eq + dr1), 0, 0],
                            [(r_eq + dr2) * np.cos(th + dth), (r_eq + dr2) * np.sin(th + dth), 0]])
            if turn:
                Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
                Q = Q * np.sign(np.diag(R))
                if np.linalg.det(Q) < 0:
                    Q[:, 0] = -Q[:, 0]
                mol = mol @ Q.T
            q[a] = mol + grid[a]
        return q.reshape(3 * n, 3)

    q = box()
    p0 = np.zeros((3 * n, 3))
    f = features(q, p0, masses, L)
    check("equilibrium shape has no stretch or bend energy, and no motion", np.abs(f[[0, 1, 2, 3, 4, 5]]).max() < 1e-9, f"{f}")
    # one bond longer by 0.1 bohr: energy from the formula by hand
    f = features(box(dr1=0.1 * BOHR_A), p0, masses, L)
    by_hand = DE_H * (ALP ** 2 * 0.01 - ALP ** 3 * 0.001 + (7 / 12) * ALP ** 4 * 1e-4) * HARTREE_EV / KB
    check("stretch energy of a bond 0.1 bohr too long", abs(f[4] - by_hand) < 1e-6 * by_hand and abs(f[5]) < 1e-9, f"{f[4]:.4f} against {by_hand:.4f} K")
    f = features(box(dth=np.radians(5.0)), p0, masses, L)
    by_hand = DEB_H * np.radians(5.0) ** 2 * HARTREE_EV / KB
    check("bend energy of an angle 5 degrees too wide", abs(f[5] - by_hand) < 1e-6 * by_hand and abs(f[4]) < 1e-9, f"{f[5]:.4f} against {by_hand:.4f} K")
    # the same two energies from the published q-TIP4P/f values (Habershon, Markland and Manolopoulos 2009), typed
    # here in their own units and not taken from the constants above: D = 116.09 kcal/mol, alpha = 2.287 per A,
    # r = 0.9419 A, k = 87.85 kcal/mol per rad^2, 107.4 degrees; 1 kcal/mol = 503.22 K
    f = features(box(dr1=0.05, dr2=-0.03, r_eq=0.9419), p0, masses, L)
    morse = lambda x: 116.09 * (2.287 ** 2 * x ** 2 - 2.287 ** 3 * x ** 3 + (7 / 12) * 2.287 ** 4 * x ** 4) * 503.22  # noqa: E731
    pub = morse(0.05) + morse(-0.03)
    check("stretch energy of two bonds (+0.05 and -0.03 A) against the published values, within 0.5%", abs(f[4] / pub - 1) < 5e-3, f"{f[4]:.2f} against {pub:.2f} K")
    f = features(box(dth=np.radians(5.0), r_eq=0.9419, th=np.radians(107.4)), p0, masses, L)
    pub = 0.5 * 87.85 * np.radians(5.0) ** 2 * 503.22
    check("bend energy (5 degrees) against the published values, within 0.5%", abs(f[5] / pub - 1) < 5e-3, f"{f[5]:.2f} against {pub:.2f} K")
    # whole-molecule movement only (zero total momentum)
    v = rng.standard_normal((n, 1, 3)); v -= v.mean(0)
    p = (v * m3[None, :, None]).reshape(3 * n, 3)
    f = features(q, p, masses, L)
    k = 0.5 * ((p ** 2).sum(-1) / masses).sum()
    check("movement only: turning and vibration are zero, movement holds all kinetic energy",
          f[1] < 1e-9 and f[2] < 1e-9 and abs(f[0] - 2 * k / (KB * (3 * n - 3))) < 1e-9 * f[0], f"{f[:3]}")
    # rigid turning only
    x = q.reshape(n, 3, 3); com = (x * m3[None, :, None]).sum(1, keepdims=True) / m3.sum()
    w = rng.standard_normal((n, 1, 3))
    p = (np.cross(w, x - com) * m3[None, :, None]).reshape(3 * n, 3)
    f = features(q, p, masses, L)
    check("turning only: movement and vibration are zero", f[0] < 1e-9 and f[2] < 1e-9 and f[1] > 0, f"{f[:3]}")
    # vibration only: the two atoms of bond 1 move along the bond with opposite momenta
    u = x[:, 1] - x[:, 0]; u /= np.linalg.norm(u, axis=-1, keepdims=True)
    pm = np.zeros((n, 3, 3)); pm[:, 1] = u; pm[:, 0] = -u
    f = features(q, pm.reshape(3 * n, 3), masses, L)
    check("bond vibration only: movement and turning are zero", f[0] < 1e-9 and f[1] < 1e-9 and f[2] > 0, f"{f[:3]}")
    # sums: the three kinds of motion, and the two elements, each hold all the kinetic energy left after removing the box's motion
    p = rng.standard_normal((3 * n, 3)) * np.sqrt(masses)[:, None]
    f = features(q, p, masses, L)
    pr = p - masses[:, None] * p.sum(0) / masses.sum()
    k = 0.5 * ((pr ** 2).sum(-1) / masses).sum()
    three = KB * ((3 * n - 3) * f[0] + 3 * n * f[1] + 3 * n * f[2]) / 2
    ke = (pr ** 2).sum(-1) / (2 * masses)
    t_h, t_o = 2 * ke.reshape(n, 3)[:, 1:].mean() / (3 * KB), 2 * ke.reshape(n, 3)[:, 0].mean() / (3 * KB)
    check("the three kinds of motion add up to the kinetic energy", abs(three - k) < 1e-9 * k)
    check("hydrogen minus oxygen temperature by hand", abs(f[3] - (t_h - t_o)) < 1e-9 * abs(t_h - t_o))
    check("temperature of all atoms from the combination", abs(combos(n)["all_atoms_K"] @ f - 2 * k / (KB * (9 * n - 3))) < 1e-9 * 300)
    # moving the whole box at one speed changes nothing
    f2 = features(q, p + masses[:, None] * np.array([0.3, -0.2, 0.1]), masses, L)
    check("adding a motion of the whole box changes nothing", np.abs(f2 - f).max() < 1e-9 * np.abs(f).max())
    # a hydrogen written one box length away, and the whole molecule moved by a box length: nothing changes
    q2 = q.copy(); q2[1] += [L[0], 0, 0]; q2[3:6] -= [0, L[1], 0]
    f2 = features(q2, p, masses, L)
    check("periodic copies give the same properties", np.abs(f2 - f).max() < 1e-9 * np.abs(f).max())
    # the order of leading dimensions and chunks
    Q = np.stack([q, box(dr1=0.02), box(dth=0.03)]); Pm = np.stack([p, 0.5 * p, 2 * p])
    fa = features(Q, Pm, masses, L, chunk=2)
    check("stacked states give the same as one at a time", np.allclose(fa, np.stack([features(Q[i], Pm[i], masses, L) for i in range(3)])))
    # near oxygens: two molecules 2.8 A apart, the rest far away
    qq = np.zeros((2, 3, 3)); mol = np.array([[0, 0, 0], [r_eq, 0, 0], [r_eq * np.cos(th), r_eq * np.sin(th), 0]])
    for d_oo, expect in ((2.8, 1.0), (3.0, 0.0), (2.6, 0.0), (20.0 - 2.8, 1.0), (2.66, 1.0), (2.64, 0.0), (2.89, 1.0), (2.91, 0.0)):
        qq[0] = mol + [1.0, 1.0, 1.0]; qq[1] = mol + [1.0, 1.0, 1.0 + d_oo]
        fn = features(qq.reshape(6, 3), np.zeros((6, 3)), np.tile(m3, 2), np.array([20.0, 20.0, 20.0]))
        check(f"near oxygens at {d_oo} A in a 20 A box", fn[6] == expect, f"{fn[6]}")
    # a state that is not finite gives NaN and does not stop the others
    Qn = Q.copy(); Qn[1, 0, 0] = np.nan
    fn = features(Qn, Pm, masses, L)
    check("a state that is not finite gives NaN only for itself", np.isnan(fn[1]).all() and np.allclose(fn[[0, 2]], fa[[0, 2]]))

    # the estimate from fluctuations on a process with a known answer: x[t+1] = A x[t] + noise, around a
    # mean that depends on the run's energy. First property: lifetime 50 steps. 12 data sets of the real size.
    A = np.array([[0.98, 0.05, 0.0], [0.0, 0.6, 0.1], [0.0, -0.2, 0.3]])
    Bn, T, N = 28, 6251, 300
    truth = sum(np.linalg.matrix_power(A, k_) for k_ in range(N + 1))
    g_en, g_own = [], []
    for _ in range(12):
        X = np.zeros((Bn, T, 3))
        X[:, 0] = rng.standard_normal((Bn, 3)) * [5.0, 1.3, 1.1]
        for t in range(1, T):
            X[:, t] = X[:, t - 1] @ A.T + rng.standard_normal((Bn, 3))
        en = rng.standard_normal(Bn)
        X += en[:, None, None] * np.array([5.0, -3.0, 2.0])
        g_en.append(gain(corr_runs(centre_runs(X, en), N).mean(0), N))
        g_own.append(gain(corr_runs(centre_runs(X, None), N).mean(0), N))
    g_en, g_own = np.mean(g_en, 0), np.mean(g_own, 0)
    rel = np.abs(g_en - truth).max() / np.abs(truth).max()
    check("summed future excess of a known linear process, means from the line in the energy: within 6%", rel < 0.06,
          f"largest difference {rel:.3f} of the largest entry")
    low = (g_en[0, 0] - g_own[0, 0]) / truth[0, 0]
    check("the same with each run's own mean comes out lower, by about 2 N / steps = 10% (between 5% and 13%)", 0.05 < low < 0.13, f"{low:.3f}")
    Q = np.array([[1.0, 0.4, 0.0], [0.4, 2.0, -0.3], [0.0, -0.3, 0.5]])     # noise covariance, not a multiple of the identity
    C0 = sum(np.linalg.matrix_power(A, k_) @ Q @ np.linalg.matrix_power(A, k_).T for k_ in range(3000))
    Cex = np.stack([np.linalg.matrix_power(A, k_) @ C0 for k_ in range(1501)])   # exact covariances of that process
    check("from exact covariances of a map that is not symmetric: the sum equals the sum of powers of the map",
          np.abs(gain(Cex, 1500) - np.linalg.inv(np.eye(3) - A)).max() < 1e-8 and np.abs(gain(Cex, 1500).T - np.linalg.inv(np.eye(3) - A)).max() > 1.0)
    check("from the same: the closure check is the identity", np.abs(closure(Cex, 1500) - np.eye(3)).max() < 1e-8)
    v = rng.standard_normal((400, 1))
    e_, s_, l_, h_ = bootstrap(lambda idx: v[idx].mean(0), 400, 2000, 0)
    check("resampling: the 95% interval of a mean is 1.96 standard errors either side, within 10%",
          abs((h_[0] - l_[0]) / (2 * 1.96 * s_[0]) - 1) < 0.1 and abs(s_[0] / (v.std(ddof=1) / 20) - 1) < 0.1, f"{(h_[0] - l_[0]) / (2 * 1.96 * s_[0]):.3f}")

    # must work: the whole comparison on the toy with light and heavy particles (lifetime 10 steps)
    th10 = 0.5 * np.arccos(1 - 1 / 10.0)
    est, se = _toy(th10, th10, 0.005, runs=12, steps=3000, n=400, lag=60, seed=1)
    z = abs(est[0] - est[1]) / np.hypot(se[0], se[1])
    check("must work: toy rollout, prediction equals the measured bias within 3 standard errors and 15%",
          z < 3 and abs(est[1] / est[0] - 1) < 0.15 and est[0] > 10 * se[0], f"measured {est[0]:.2f} ({se[0]:.2f}), predicted {est[1]:.2f} ({se[1]:.2f}) K")
    # must fail: the lifetime taken from a system that forgets three times faster
    th3 = 0.5 * np.arccos(1 - 1 / 3.0)
    est, se = _toy(th10, th3, 0.005, runs=12, steps=3000, n=400, lag=60, seed=1)
    z = abs(est[0] - est[1]) / np.hypot(se[0], se[1])
    check("must fail: lifetime from a different system gives a wrong prediction (more than 5 standard errors off)", z > 5,
          f"measured {est[0]:.2f} ({se[0]:.2f}), predicted {est[1]:.2f} ({se[1]:.2f}) K")

    # the comparison function end to end on made-up data of the real layout: bias = (1 - A)^-1 pump by construction
    d = len(NAMES)
    Bn, T = 16, 4001
    A7 = np.diag([0.5, 0.6, 0.7, 0.9, 0.95, 0.8, 0.97])
    X = np.zeros((Bn, T, d))
    for t in range(1, T):
        X[:, t] = X[:, t - 1] @ A7.T + rng.standard_normal((Bn, d))
    pump_true = np.array([0.02, -0.01, 0.03, 0.05, -0.04, 0.0, 0.01])
    bias_true = np.linalg.solve(np.eye(d) - A7, pump_true)
    steps_ = np.arange(0, 4001, 10)
    roll = X[:, steps_] + np.where(steps_[None, :, None] >= 2000, bias_true, 0.0)
    npair = 8000
    pr_step = np.concatenate([rng.integers(700, 3900, 6000), rng.integers(0, 125, 2000)]); pr_run = np.arange(npair) % Bn
    early = (pr_step < 650)[:, None]                   # pairs before --pump_from carry a pump ten times larger: they must be left out
    ex_next = rng.standard_normal((npair, d)); mo_next = ex_next + np.where(early, 10.0, 1.0) * pump_true + 0.3 * rng.standard_normal((npair, d))
    K = 5
    kp = np.arange(0, 6000, 41)                        # 41 and the number of runs share no factor: every run gets kick pairs
    k_ex = rng.standard_normal((len(kp), K, d)); k_ex[:, 0] = ex_next[kp]
    later = np.stack([np.linalg.matrix_power(A7, j_) @ pump_true for j_ in range(K)])
    k_mo = k_ex + later[None]; k_mo[:, 0] = mo_next[kp]
    pz = {"pair_step": pr_step, "pair_run": pr_run, "model_next": mo_next, "exact_next": ex_next, "kick_pair": kp,
          "kick_model": k_mo, "kick_exact": k_ex}
    res = analyse(X, rng.standard_normal(Bn), steps_, roll, pz, 2000, 4000, 650, [62, 300], 300, 300, 0, 64, log=lambda *a: None)
    get = lambda key, sub: np.array([res[key][sub][n_] for n_ in NAMES])  # noqa: E731
    getp = lambda sub: np.array([res["predicted_bias_from_fluctuations"][300][sub][n_] for n_ in NAMES])  # noqa: E731
    zz = np.abs(getp("value") - bias_true) / getp("standard_error")
    check("made-up data: prediction recovers the bias built in, within 4 standard errors for every property", (zz < 4).all(), f"largest {zz.max():.2f}")
    zz = np.abs(get("measured_bias", "value") - bias_true) / get("measured_bias", "standard_error")
    check("made-up data: measured bias recovers the bias built in, within 5 standard errors (16 runs)", (zz < 5).all(), f"largest {zz.max():.2f}")
    zz = np.abs(get("implied_pump_per_step", "value") - pump_true) / get("implied_pump_per_step", "standard_error")
    check("made-up data: the pump implied by the measured bias recovers the pump built in", (zz < 4).all(), f"largest {zz.max():.2f}")
    kc = np.array(res["kick"]["direct_cumulative"])[:, :d]
    check("made-up data: after the first step the kick response adds up exactly as built in",
          np.abs((kc[1:] - kc[0]) - np.cumsum(later[1:], 0)).max() < 1e-9)
    check("made-up data: verdict 'holds' when the bias was built from the pump", res["rule"]["verdict"].startswith("holds"), res["rule"]["verdict"])
    zz = np.abs(get("pump_per_step_first_2ps", "value") - 10 * pump_true) / get("pump_per_step_first_2ps", "standard_error")
    check("made-up data: the pump of the first 2 ps is the ten times larger one built in there", (zz < 4).all(), f"largest {zz.max():.2f}")
    check("made-up data: the rule reads the prediction at the headline lag",
          res["rule"]["predicted"] == res["predicted_bias_from_fluctuations"][300]["value"][MAIN]
          and res["rule"]["predicted"] != res["predicted_bias_from_fluctuations"][62]["value"][MAIN])
    kk = np.array(res["kick"]["direct_cumulative"])[-1, :d] - np.array(res["kick"]["from_fluctuations_cumulative"])[-1, :d]
    check("made-up data: direct and fluctuation estimates over the kick lags agree as built (within 4 standard errors), from all runs",
          abs(res["p5"]["direct_minus_from_fluctuations"]) < 4 * res["p5"]["standard_error"] and res["kick"]["runs_with_pairs"] == Bn
          and abs(res["p5"]["direct_minus_from_fluctuations"] - kk[NAMES.index(MAIN)]) < 1e-9, f"{res['p5']}")
    check("made-up data: P4 lists the properties with a clear error and their signs agree", len(res["p4"]["same_sign"]) >= 3 and all(res["p4"]["same_sign"].values()))
    check("made-up data: the closure check is reported for every pair of properties", np.array(res["closure_check"]).shape == (d, d))
    ramp = 0.01 * np.arange(T)[None, :, None]          # a drift shared by exact and rollout must cancel block by block if the blocks are aligned
    res2 = analyse(X + ramp, rng.standard_normal(Bn), steps_, roll + ramp[:, steps_], pz, 2000, 4000, 650, [62, 300], 300, 20, 0, 64, log=lambda *a: None)
    bt2 = np.array(res2["bias_against_time"]["value"])[:, :d]; st2 = np.array(res2["bias_against_time"]["step"])
    check("made-up data: blocks of the rollout and of exact dynamics cover the same steps (a shared drift cancels)",
          np.abs(bt2[st2 < 1900]).max() < 0.8 and np.abs(bt2 - np.array(res["bias_against_time"]["value"])[:, :d]).max() < 0.1, f"{np.abs(bt2[st2 < 1900]).max():.2f}")
    bt = np.array(res["bias_against_time"]["value"])[:, :d]; st = np.array(res["bias_against_time"]["step"])
    check("made-up data: bias against time is near zero before the bias was added and near it after",
          np.abs(bt[st < 1900].mean(0)).max() < 0.5 and np.abs(bt[st > 2100].mean(0) - bias_true).max() < 0.5)
    # the verdict rule by hand
    for args_, want in (((10.0, 0.5, 12.0, 9.0, 15.0), "holds"), ((10.0, 0.5, 12.0, -1.0, 25.0), "undecided"), ((10.0, 0.5, 2.0, 1.0, 3.0), "fails"),
                        ((10.0, 0.5, -4.0, -6.0, -2.0), "fails"), ((10.0, 0.5, 4.0, 1.0, 7.0), "undecided"), ((-10.0, 0.5, -9.0, -12.0, -6.0), "holds"),
                        ((10.0, 0.5, 17.0, 16.0, 18.0), "undecided"), ((10.0, 0.5, 22.0, 21.0, 23.0), "fails"), ((10.0, 0.5, 14.9, 14.0, 15.5), "holds"),
                        ((10.0, 0.5, 6.0, 5.5, 6.5), "undecided"), ((10.0, 0.5, 4.0, 3.0, 4.9), "fails"), ((-10.0, 0.5, 9.0, 6.0, 12.0), "fails"),
                        ((10.0, 5.0, 12.0, 9.0, 15.0), "no verdict"), ((10.0, 0.5, float("nan"), 9.0, 15.0), "no verdict")):
        got = verdict_for(*args_)
        check(f"rule: measured {args_[0]:g} ({args_[1]:g}), predicted {args_[2]:g} ({args_[3]:g} to {args_[4]:g}) is '{want}'", got.startswith(want), got)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["exact", "pump", "analyse"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--like", help="exact: a rollout file of eval/rollout_water.py; its starts and run order are used")
    ap.add_argument("--compare", default="", help="exact: an earlier exact reference file from the same starts (reported only)")
    ap.add_argument("--n_steps", type=int, default=0, help="exact: 16 fs steps; 0 = as many as the rollout file")
    ap.add_argument("--rollout")
    ap.add_argument("--exact")
    ap.add_argument("--pump")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--runs", type=int, default=0, help="use only the first runs (trials)")
    ap.add_argument("--from_step", type=int, default=0)
    ap.add_argument("--to_step", type=int, default=10 ** 9)
    ap.add_argument("--max_pairs", type=int, default=0, help="pump: stop after this many pairs (trials)")
    ap.add_argument("--kick_steps", type=int, default=0, help="pump: exact steps followed after the step, for pairs chosen by --kick_from and --kick_every")
    ap.add_argument("--kick_from", type=int, default=650)
    ap.add_argument("--zero_control", action="store_true", help="pump: the file holds exact dynamics, so every difference must be below 1e-6")
    ap.add_argument("--save_states", action="store_true", help="exact: also save every state (two .npy files beside --out, 1.6 GB each for 28 runs of 200 ps)")
    ap.add_argument("--kick_every", type=int, default=50)
    ap.add_argument("--lo", type=int, default=3126, help="analyse: first step of the settled window (50 ps)")
    ap.add_argument("--hi", type=int, default=6250)
    ap.add_argument("--pump_from", type=int, default=650, help="analyse: pairs at or after this step count as the rollout's own settled states (10 ps)")
    ap.add_argument("--lags", default="62,125,310,625,1250")
    ap.add_argument("--headline_lag", type=int, default=1250)
    ap.add_argument("--tested_on", default="", help="analyse: one line saying which runs and model the files hold; copied into the result")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    assert args.mode, "give a mode or --selftest"
    sys.exit({"exact": mode_exact, "pump": mode_pump, "analyse": mode_analyse}[args.mode](args))


if __name__ == "__main__":
    main()
