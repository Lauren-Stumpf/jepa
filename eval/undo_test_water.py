"""
Undo test: when a true water state is displaced in a known way, how fast does the displacement go
away under exact dynamics, and how fast under the model? See experiments/undo_test/card.md.

Why. In the 100 ps rollout of the 16 fs water model (energy correction only), the temperature of
molecular turning goes about 5 K too cold and then stays there, while the energy inside molecules
(bond vibration) keeps rising for the whole run. An error that stays small is being undone as fast
as it is made. This test measures the undoing directly, for exact dynamics and for the model.

Design. Take a true state (a state of exact dynamics). Make a copy and displace the copy: move
kinetic energy from one kind of motion to another, leaving positions, total kinetic energy, total
energy and total momentum unchanged. Run the untouched state and the displaced copy forward with
the same rule (exact dynamics, or the model with its energy correction). The "gap" is a property of
the displaced run minus the same property of the untouched run, averaged over many starts. Both
runs have the same total energy, so in the long run the gap of every property is zero. How fast it
gets there is the answer.

Arms (all from the same true states):
  untouched   the true state
  vib_hot     temperature of bond vibration + 60 K; whole-molecule movement and turning pay for it
              (one common factor on both). Energy inside each molecule rises by 90 K (1.5 x 60).
              Followed property: intra_energy_K (kinetic energy of vibration plus bond and angle
              energy, per molecule, in kelvin). Inside a molecule, kinetic and bond energy swap
              within one vibration, so the temperature of vibration alone would halve in 16 fs
              without any energy leaving the molecule; the energy inside the molecule does not.
  rot_cold    temperature of turning - 30 K; whole-molecule movement pays (vibration untouched).
              Followed property: rot_K. Hindered turning swaps kinetic and potential energy within one
              step, so this set is read from its gap between 0.25 and 1 ps, not from the first step.
  zero_copy   control: the same code with 0 K. Must stay on top of the untouched run.
A further set, "rollout_end": the state of the saved model rollout after 100 ps (one per run),
continued with exact dynamics. Followed property: intra_energy_K minus its long-run mean in exact
dynamics of the same run (same total energy). There is no untouched twin for this set.

Modes
  --selftest   numpy only, runs anywhere
  make         build the starting states from the saved exact states and the saved rollout
  exact        exact dynamics (q-TIP4P/f through i-pi-driver) from every start and arm; CPU
  model        the model with its energy correction from every start and arm; one GPU. First it
               repeats the first steps of the saved rollout and must land on the saved states.
  analyse      gaps against time, time to halve, the card's predictions; writes a json file

  python eval/undo_test_water.py --selftest
  python eval/undo_test_water.py make --states OUT0/exact_features --exact_feat OUT0/exact_features.npz \
      --rollout OUT0/rollout_energy_every_step.npz --out OUT/starts.npz
  python eval/undo_test_water.py exact --starts OUT/starts.npz --exact_feat OUT0/exact_features.npz --workers 28 --out OUT/exact.npz
  python eval/undo_test_water.py model --starts OUT/starts.npz --model MODEL.pt --config CONFIG.yaml \
      --check_rollout OUT0/rollout_energy_every_step.npz --out OUT/model.npz
  python eval/undo_test_water.py analyse --starts OUT/starts.npz --exact OUT/exact.npz --model_file OUT/model.npz --out OUT/result.json
(OUT0 = results/pump_lifetime of the run of 26 Dec 2026; the card has the commands as run)

Tested on: whatever the files hold. For the card: true states of the 28 water test runs (the same
liquid at 300 K as training; runs never seen in training), taken 40, 100 and 160 ps into exact
dynamics from each run's first frame; model flashmd_water16_scratch (16 fs, one seed), energy
correction only, no thermostat.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.breakdown_water import kinetic, split_momenta  # noqa: E402
from eval.pump_lifetime_water import KB, NAMES, RAW_PER_STEP, combos, features  # noqa: E402

STRIDE_FS = 16.0
KINDS = ("trans", "rot", "vib")
# arm -> (kind displaced, kelvin added to its temperature, kinds that pay)
ARMS = {"untouched": None,
        "vib_hot": ("vib", 60.0, ("trans", "rot")),
        "rot_cold": ("rot", -30.0, ("trans",)),
        "zero_copy": ("vib", 0.0, ("trans", "rot"))}
RUN_ARMS = ["untouched", "vib_hot", "rot_cold"]          # followed for the whole run; zero_copy only for the control
NAMES9 = NAMES + ["all_atoms_K", "intra_energy_K"]
PRIMARY = {"vib_hot": "intra_energy_K", "rot_cold": "rot_K", "rollout_end": "intra_energy_K"}
BLOCK = {"vib_hot": 16, "rot_cold": 1, "rollout_end": 16}   # steps averaged before reading the time to halve
WINDOWS_PS = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
LATE_PS = {"vib_hot": (1.0, 10.0), "rot_cold": (0.25, 1.0)}   # the "late gap": after the fast swaps, before the gap is gone
MARGIN = {"vib_hot": 4.0, "rot_cold": 8.0}                    # late gaps "differ a lot" beyond (gap at step 0) / this
K_PROPS = [i for i, nm in enumerate(NAMES) if nm != "near_O"]   # the properties measured in kelvin


def start_gap(name):
    """Gap of the followed property at step 0 that the displacement of an arm must give (K)."""
    kind, kelvin, _ = ARMS[name]
    return 1.5 * kelvin if PRIMARY[name] == "intra_energy_K" else kelvin


def linear_response(EF, n_mol, arm_names, n_lags, n_boot=200, seed=0):
    """What exact dynamics does to a SMALL displacement, read off its natural fluctuations (no new run).
    Scaling velocities at fixed positions weights the states of exact dynamics by their kinetic energies, so the
    mean gap of a property t later is a combination of the correlations between the three kinetic temperatures
    now and that property t later. The combination h is fixed by asking that the three kinetic temperatures at
    lag 0 change by exactly what the arm imposes.
    EF [runs, steps, 7] (properties of exact dynamics at every step). Returns {arm: (mean [n_lags + 1, 9],
    standard error from resampling the runs)}. The first eighth of each run is dropped; each run is centred on
    its own mean."""
    B, T = EF.shape[:2]
    Y = nine(EF[:, T // 8:], n_mol)
    D = Y - Y.mean(1, keepdims=True)
    kin = [NAMES9.index(k) for k in ("trans_K", "rot_K", "vib_K")]
    Cb = np.empty((B, n_lags + 1, 3, 9))
    for n_ in range(n_lags + 1):
        a = D[:, :D.shape[1] - n_][..., kin]
        Cb[:, n_] = np.einsum("btk,bta->bka", a, D[:, n_:]) / a.shape[1]
    Tm = Y[..., kin].mean((0, 1))
    dof = np.array([3 * n_mol - 3, 3 * n_mol, 3 * n_mol], float)
    rng = np.random.default_rng(seed)
    out = {}
    for name in arm_names:
        kind, kelvin, payers = ARMS[name]
        j = KINDS.index(kind)
        pay = [KINDS.index(k) for k in payers]
        dT = np.zeros(3)
        dT[j] = kelvin
        dT[pay] = Tm[pay] * (-dof[j] * kelvin / (dof[pay] * Tm[pay]).sum())

        def curve(sel):
            C = Cb[sel].mean(0)                                        # [lags, 3, 9]
            h = np.linalg.solve(C[0][:, kin].T, dT)
            return np.einsum("k,lka->la", h, C)
        boot = np.array([curve(rng.integers(0, B, B)) for _ in range(n_boot)]) if n_boot else np.zeros((1, n_lags + 1, 9))
        out[name] = (curve(np.arange(B)), boot.std(0))
    return out


# ---------------------------------------------------------------- the displacement

def box_lengths(cell):
    L = np.asarray(cell, float)
    if L.shape == (3, 3):
        assert np.allclose(L, np.diag(np.diag(L))), "the box is not rectangular"
        L = np.diag(L)
    assert L.shape == (3,), "the box must be three lengths"
    return L


def split_state(q, p, masses, cell):
    """q, p [F, N, 3], atoms ordered O H H. Returns the velocity of the box as a whole [F, 1, 3] and the
    velocities of whole-molecule movement, turning and vibration, each [F, n_mol, 3, 3], measured after the
    motion of the box is removed: the same split as eval/pump_lifetime_water.features."""
    F, N, _ = q.shape
    n = N // 3
    m3 = masses[:3]
    assert N % 3 == 0 and np.allclose(masses.reshape(n, 3), m3[None]) and m3[0] > 10 * m3[1] and m3[1] == m3[2], "atoms are not O H H"
    L = box_lengths(cell)
    x = q.reshape(F, n, 3, 3).copy()
    for a in (1, 2):                                   # each hydrogen next to its own oxygen (nearest periodic copy)
        d = x[:, :, a] - x[:, :, 0]
        x[:, :, a] = x[:, :, 0] + d - L * np.round(d / L)
    vbox = p.sum(1, keepdims=True) / masses.sum()
    pr = p - masses[None, :, None] * vbox
    vc, vr, vv = split_momenta(x, pr.reshape(F, n, 3, 3), m3)
    return vbox, {"trans": np.array(vc), "rot": vr, "vib": vv}, m3


def displace(q, p, masses, cell, kind, kelvin, payers):
    """Momenta of the state (q, p) after the temperature of one kind of motion is changed by `kelvin` and the
    kinds in `payers` are scaled by one common factor so that the total kinetic energy is unchanged.
    Positions are not changed (so the potential energy and the total energy are unchanged), and neither is
    the total momentum. q, p [N, 3] or [F, N, 3]; returns momenta of the same shape."""
    q = np.asarray(q, float); p = np.asarray(p, float); masses = np.asarray(masses, float)
    assert q.shape == p.shape and kind in KINDS and kind not in payers and len(payers) > 0 and all(k in KINDS for k in payers)
    single = q.ndim == 2
    qf, pf = (q[None], p[None]) if single else (q, p)
    F, N, _ = qf.shape
    n = N // 3
    vbox, v, m3 = split_state(qf, pf, masses, cell)
    dof = {"trans": 3 * n - 3, "rot": 3 * n, "vib": 3 * n}
    K = {k: kinetic(v[k], m3).sum(-1) for k in KINDS}                 # eV, [F]
    dK = 0.5 * KB * dof[kind] * kelvin                                # eV; the same for every state
    K_pay = sum(K[k] for k in payers)
    assert (K[kind] + dK > 0).all() and (K_pay - dK > 0).all(), "the displacement asks for more kinetic energy than there is"
    scale = {k: np.ones(F) for k in KINDS}
    scale[kind] = np.sqrt(1.0 + dK / K[kind])
    for k in payers:
        scale[k] = np.sqrt(1.0 - dK / K_pay)
    vnew = sum(scale[k][:, None, None, None] * v[k] for k in KINDS)   # [F, n, 3, 3]
    pnew = (m3[None, None, :, None] * vnew).reshape(F, N, 3) + masses[None, :, None] * vbox
    return pnew[0] if single else pnew


def kinetic_total(p, masses):
    """Kinetic energy (eV) of each state. p [..., N, 3]."""
    return 0.5 * ((p ** 2).sum(-1) / masses).sum(-1)


def nine(feat, n_mol):
    """[..., 7] -> [..., 9]: the seven properties and the two combinations (NAMES9)."""
    c = combos(n_mol)
    return np.concatenate([feat, (feat * c["all_atoms_K"]).sum(-1, keepdims=True),
                           (feat * c["intra_energy_K"]).sum(-1, keepdims=True)], -1)


# ---------------------------------------------------------------- make: the starting states

def mode_make(args):
    assert args.states and args.exact_feat and args.rollout and args.out, "make needs --states, --exact_feat, --rollout and --out"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sq = np.load(args.states + "_states_q.npy", mmap_mode="r")        # (runs, steps + 1, atoms, 3): every state of exact dynamics
    sp = np.load(args.states + "_states_p.npy", mmap_mode="r")
    ef = np.load(args.exact_feat, allow_pickle=True)
    r = np.load(args.rollout, allow_pickle=True)
    numbers, cell, masses = r["numbers"], r["cell"], r["masses"]
    runs = [str(x) for x in r["runs"]]
    assert runs == [str(x) for x in ef["runs"]], "the rollout file and the exact file do not hold the same runs in the same order"
    B, T1, N, _ = sq.shape
    EF = ef["feat"]                                                   # read once: every access to a member of an .npz file reads it again
    assert B == len(runs) and EF.shape[:2] == (B, T1) and len(numbers) == N
    assert float(r["stride_fs"]) == 16.0 and bool(r["conserve_energy"]) and float(r["langevin_fs"]) == 0.0 \
        and not bool(r["fix_momentum"]) and not bool(r["random_rotation"]) and float(r["momentum_scale"]) == 1.0, \
        "the rollout file is not a 16 fs rollout with the energy correction and no other option"
    n_mol = N // 3
    steps = [int(s) for s in args.start_steps.split(",")]
    assert all(0 <= s and s + args.n_steps <= T1 - 1 for s in steps), "a start step leaves no room for the untouched run to be compared with the saved exact run"
    start_run = np.repeat(np.arange(B), len(steps))                   # start index -> run; starts of one step are B apart
    start_step = np.tile(steps, B)
    order = np.lexsort((start_run, start_step))                       # sorted by step, then run: the first B starts share a step
    start_run, start_step = start_run[order], start_step[order]
    S = len(start_run)
    q0 = np.stack([np.array(sq[b, s]) for b, s in zip(start_run, start_step)])
    pu = np.stack([np.array(sp[b, s]) for b, s in zip(start_run, start_step)])
    arms = list(ARMS)
    p0 = np.empty((S, len(arms), N, 3))
    for a, name in enumerate(arms):
        p0[:, a] = pu if ARMS[name] is None else displace(q0, pu, masses, cell, *ARMS[name])
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)

    f = nine(features(np.repeat(q0[:, None], len(arms), 1), p0, masses, cell), n_mol)        # [S, arms, 9]
    saved = nine(np.stack([EF[b, s] for b, s in zip(start_run, start_step)]), n_mol)
    check("the states file and the properties file agree at every start", np.abs(f[:, 0] - saved).max() < 1e-9,
          f"largest difference {np.abs(f[:, 0] - saved).max():.2e}")
    ke = kinetic_total(p0, masses)
    check("every arm has the kinetic energy of the untouched state", np.abs(ke / ke[:, :1] - 1).max() < 1e-12,
          f"largest relative difference {np.abs(ke / ke[:, :1] - 1).max():.2e}")
    ptot = p0.sum(2)
    check("every arm has the total momentum of the untouched state", np.abs(ptot - ptot[:, :1]).max() < 1e-9 * np.abs(pu).mean(),
          f"largest difference {np.abs(ptot - ptot[:, :1]).max():.2e} (a typical momentum is {np.abs(pu).mean():.2e})")
    gap0 = f - f[:, :1]                                               # [S, arms, 9]
    i9 = {nm: i for i, nm in enumerate(NAMES9)}
    a_v, a_r, a_z = arms.index("vib_hot"), arms.index("rot_cold"), arms.index("zero_copy")
    kv, kr = ARMS["vib_hot"][1], ARMS["rot_cold"][1]
    check(f"vib_hot: vibration {kv:+.0f} K, energy inside molecules {start_gap('vib_hot'):+.0f} K, at every start",
          np.abs(gap0[:, a_v, i9["vib_K"]] - kv).max() < 1e-6 and np.abs(gap0[:, a_v, i9["intra_energy_K"]] - start_gap("vib_hot")).max() < 1e-6,
          f"vibration {gap0[:, a_v, i9['vib_K']].mean():+.6f}, inside molecules {gap0[:, a_v, i9['intra_energy_K']].mean():+.6f}, "
          f"movement {gap0[:, a_v, i9['trans_K']].mean():+.3f}, turning {gap0[:, a_v, i9['rot_K']].mean():+.3f} K")
    check(f"rot_cold: turning {kr:+.0f} K, vibration unchanged, at every start",
          np.abs(gap0[:, a_r, i9["rot_K"]] - kr).max() < 1e-6 and np.abs(gap0[:, a_r, i9["vib_K"]]).max() < 1e-6,
          f"turning {gap0[:, a_r, i9['rot_K']].mean():+.6f}, movement {gap0[:, a_r, i9['trans_K']].mean():+.3f}, "
          f"vibration {gap0[:, a_r, i9['vib_K']].mean():+.2e} K")
    check("zero_copy: no property differs from the untouched state", np.abs(gap0[:, a_z]).max() < 1e-9,
          f"largest difference {np.abs(gap0[:, a_z]).max():.2e}")
    steps_saved = [int(k) for k in r["saved_steps"]]
    end_step = max(steps_saved)
    end_q = np.array(r["q"][steps_saved.index(end_step)])
    end_p = np.array(r["p"][steps_saved.index(end_step)])
    check(f"every rollout reached its last step {end_step} (expected {args.expect_end_step}: 100 ps)",
          end_step == args.expect_end_step and np.isfinite(end_q).all() and np.isfinite(end_p).all())
    lr = linear_response(EF, n_mol, ["vib_hot", "rot_cold"], args.n_steps)
    for name in ("vib_hot", "rot_cold"):
        i = i9[PRIMARY[name]]
        m_, s_ = lr[name]
        txt = ", ".join(f"{k * STRIDE_FS / 1000:.2f} ps {m_[k, i]:+.1f} ({s_[k, i]:.1f})" for k in (0, 1, 2, 4, 16, 31, 62, 125, 312, 625) if k <= args.n_steps)
        print(f"read off the natural fluctuations of exact dynamics (small-displacement limit), {name}, gap of {PRIMARY[name]}: {txt}")
    lo = T1 // 4                                                      # long-run mean of exact dynamics: from a quarter of the run on (50 ps of 200)
    ref_mean = EF[:, lo:].mean(1)                                     # [B, 7]
    f_end = nine(features(end_q, end_p, masses, cell), n_mol) - nine(ref_mean, n_mol)
    print("state of the rollout at its last step minus the long-run mean of exact dynamics, mean over runs:")
    for i, nm in enumerate(NAMES9):
        print(f"   {nm:16s} {f_end[:, i].mean():+9.3f}  (standard error {f_end[:, i].std(ddof=1) / np.sqrt(B):.3f})")
    np.savez_compressed(args.out, numbers=numbers, cell=cell, masses=masses, runs=np.array(runs), arms=np.array(arms),
                        start_run=start_run, start_step=start_step, q0=q0, p0=p0, end_q=end_q, end_p=end_p, end_step=end_step,
                        ref_mean=ref_mean, ref_from_step=lo, exact_total_energy_eV=ef["total_energy_eV"], n_mol=n_mol,
                        n_steps=args.n_steps, spec=json.dumps({k: v for k, v in ARMS.items()}), states=args.states,
                        exact_feat=args.exact_feat, rollout=args.rollout, checks_pass=ok,
                        lr_arms=np.array(["vib_hot", "rot_cold"]), lr_mean=np.stack([lr["vib_hot"][0], lr["rot_cold"][0]]),
                        lr_se=np.stack([lr["vib_hot"][1], lr["rot_cold"][1]]))
    print(f"written {args.out}: {S} starts ({len(steps)} per run, steps {steps}), arms {arms}, {B} rollout end states")
    return 0 if ok else 1


# ---------------------------------------------------------------- exact dynamics from the starts

def _init():
    global _calc
    from multiprocessing.util import Finalize
    from eval.qtip4pf_ase import QTIP4PF
    _calc = QTIP4PF()
    Finalize(None, _calc.close, exitpriority=10)       # stop the driver and remove its socket when the worker exits


def _exact_job(job):
    from eval.qtip4pf_ase import exact_dynamics, potential_energy
    key, numbers, cell, masses, q0, p0, n_steps = job
    t0 = time.time()
    e0 = potential_energy(_calc, numbers, q0, cell, masses) + float(kinetic_total(p0, masses))
    q1, p1, rq, rp = exact_dynamics(_calc, numbers, q0, p0, cell, masses, n_steps * RAW_PER_STEP, record_every=RAW_PER_STEP)
    rq, rp = np.array(rq), np.array(rp)
    assert len(rq) == n_steps + 1, (len(rq), n_steps)
    e1 = potential_energy(_calc, numbers, q1, cell, masses) + float(kinetic_total(p1, masses))
    return key, features(rq, rp, masses, cell), e0, e1, q1, p1, time.time() - t0


def zero_control(gap_by_step, early_steps=16, early_limit=1e-6, ceiling=1e-3):
    """Control of exact dynamics: a copy displaced by 0 K against the untouched run.
    gap_by_step [k+1]: the largest gap of any property at steps 0, 1, ..., k. The two runs start from states that differ
    by rounding (about 1e-13 K), and liquid water multiplies any difference with time, so "stays on the untouched run"
    is tested where rounding is still far below the limit: the first `early_steps` steps (16 steps, 0.26 ps, the horizon
    of the model's control) must stay below `early_limit`, and all the steps below the looser `ceiling`.
    Returns (passes, largest gap over the early steps, largest gap over all steps, number of early steps).
    A gap that is not finite fails."""
    g = np.asarray(gap_by_step, dtype=float)
    ke = min(early_steps, len(g) - 1)
    early, whole = float(g[:ke + 1].max()), float(g.max())
    return bool(early < early_limit and whole < ceiling), early, whole, ke


def mode_exact(args):
    import shutil
    from multiprocessing import Pool
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    assert args.starts and args.out and args.exact_feat, "exact needs --starts, --exact_feat and --out"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    s = np.load(args.starts, allow_pickle=True)
    assert bool(s["checks_pass"]), "the starts file was written with a failed check"
    numbers, cell, masses = s["numbers"], s["cell"], s["masses"]
    arms = [str(a) for a in s["arms"]]
    q0, p0, end_q, end_p = s["q0"], s["p0"], s["end_q"], s["end_p"]
    S, N = q0.shape[0], q0.shape[1]
    B = end_q.shape[0]
    n, n_end, n_zero = args.n_steps or int(s["n_steps"]), args.end_steps, args.control_steps
    if args.trial:                                     # a few short runs, to see that every part works
        S, B, n, n_end, n_zero = min(S, 2), min(B, 2), 4, 6, 3
    C = min(args.control_starts, S)
    jobs = [(("arm", i, a), numbers, cell, masses, q0[i], p0[i, arms.index(name)], n) for i in range(S) for a, name in enumerate(RUN_ARMS)]
    jobs += [(("zero", i, 0), numbers, cell, masses, q0[i], p0[i, arms.index("zero_copy")], n_zero) for i in range(C)]
    jobs += [(("end", b, 0), numbers, cell, masses, end_q[b], end_p[b], n_end) for b in range(B)]
    jobs.sort(key=lambda j: -j[-1])                    # the long jobs first
    feat = np.full((S, len(RUN_ARMS), n + 1, len(NAMES)), np.nan)
    feat_zero = np.full((C, n_zero + 1, len(NAMES)), np.nan)
    feat_end = np.full((B, n_end + 1, len(NAMES)), np.nan)
    e0 = {"arm": np.full((S, len(RUN_ARMS)), np.nan), "zero": np.full((C, 1), np.nan), "end": np.full((B, 1), np.nan)}
    e1 = {k: v.copy() for k, v in e0.items()}
    last_q = np.full((S, len(RUN_ARMS), N, 3), np.nan); last_p = np.full_like(last_q, np.nan)
    end_last_q = np.full((B, N, 3), np.nan); end_last_p = np.full_like(end_last_q, np.nan)
    print(f"{len(jobs)} runs of exact dynamics: {S} starts x {len(RUN_ARMS)} arms of {n} steps, {C} control copies of {n_zero} steps, "
          f"{B} rollout end states of {n_end} steps", flush=True)
    t0 = time.time()
    done = 0
    failed = ""
    with Pool(min(args.workers, len(jobs)), initializer=_init) as pool:
        try:
            for (kind, i, a), f, x0, x1, q1, p1, secs in pool.imap_unordered(_exact_job, jobs):
                if kind == "arm":
                    feat[i, a], last_q[i, a], last_p[i, a] = f, q1, p1
                elif kind == "zero":
                    feat_zero[i] = f
                else:
                    feat_end[i], end_last_q[i], end_last_p[i] = f, q1, p1
                e0[kind][i, a], e1[kind][i, a] = x0, x1
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    print(f"{done} of {len(jobs)} runs, {time.time() - t0:.0f} s", flush=True)
            pool.close()
            pool.join()
        except Exception as err:                       # keep what is finished: the file is written, the checks fail
            failed = repr(err)
            pool.terminate()
    ok = not failed
    if failed:
        print(f"FAIL  a run of exact dynamics raised an error after {done} of {len(jobs)} runs: {failed}", flush=True)

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)

    n_mol = N // 3
    check("every property is finite at every step", np.isfinite(feat).all() and np.isfinite(feat_zero).all() and np.isfinite(feat_end).all())
    f_start = features(np.repeat(q0[:S, None], len(RUN_ARMS), 1), p0[:S][:, [arms.index(nm) for nm in RUN_ARMS]], masses, cell)
    d0 = np.abs(feat[:, :, 0] - f_start).max()
    check("step 0 of every run has the properties of the start of its own arm", d0 < 1e-9, f"largest difference {d0:.2e}")
    for kind, steps_ in (("arm", n), ("zero", n_zero), ("end", n_end)):
        drift = (e1[kind] - e0[kind]) / n_mol * 1e3                   # meV per molecule
        limit = max(1.0, steps_ * 16 / 1e5)                           # the limit of eval/pump_lifetime_water.py
        check(f"total energy is kept ({kind} runs)", np.isfinite(drift).all() and np.abs(drift).max() <= limit,
              f"largest change {np.abs(drift).max():.4f} meV per molecule (limit {limit:.2f})")
    de = np.abs(e0["arm"] - e0["arm"][:, :1]).max() / n_mol * 1e3
    check("displaced copies start with the total energy of the untouched state", de < 1e-6, f"largest difference {de:.2e} meV per molecule")
    # must work: the untouched run retraces the saved exact run it was cut from
    EF = np.load(args.exact_feat, allow_pickle=True)["feat"]
    k = min(n, 62)
    sr, ss = s["start_run"], s["start_step"]
    d = np.array([np.abs(feat[i, 0, :k + 1] - EF[int(sr[i]), int(ss[i]):int(ss[i]) + k + 1]).max() for i in range(S)])
    check(f"the untouched runs retrace the saved exact run over the first {k} steps", d.max() < 1e-6, f"largest difference of any property {d.max():.2e}")
    # must show nothing: a copy displaced by 0 K stays on the untouched run
    # (changed on 27 Dec 2026 after the first full run: the limit of 1e-6 K used to hold over all the control steps;
    # see "First run stopped" on the card)
    kz = min(n_zero, n)
    gz = np.abs(feat_zero[:, :kz + 1] - feat[:C, 0, :kz + 1]).max(axis=(0, 2)) if C else np.zeros(kz + 1)
    z_ok, z_early, z_whole, ke = zero_control(gz)
    check(f"control, a copy displaced by 0 K stays on the untouched run ({ke} steps within 1e-6, all {kz} steps within 1e-3)", z_ok,
          f"largest gap of any property {z_early:.2e} over the first {ke} steps (limit 1e-6), {z_whole:.2e} over all {kz} steps "
          f"(ceiling 1e-3: rounding grows through chaos)")
    # the rollout's end states have the total energy of that run's exact dynamics (the energy correction kept it)
    dE = np.abs(e0["end"][:, 0] - s["exact_total_energy_eV"][:B]) / n_mol * 1e3
    check("rollout end states have the total energy of the exact run they are compared with", dE.max() < 0.01,
          f"largest difference {dE.max():.2e} meV per molecule (limit 0.01)")
    np.savez_compressed(args.out, feat=feat, feat_zero=feat_zero, feat_end=feat_end, names=np.array(NAMES), run_arms=np.array(RUN_ARMS),
                        e0_arm=e0["arm"], e1_arm=e1["arm"], e0_end=e0["end"][:, 0], e1_end=e1["end"][:, 0], last_q=last_q, last_p=last_p,
                        end_last_q=end_last_q, end_last_p=end_last_p, n_steps=n, end_steps=n_end, control_steps=n_zero,
                        starts=args.starts, trial=bool(args.trial), checks_pass=ok)
    print(f"written {args.out}, {time.time() - t0:.0f} s")
    return 0 if ok else 1


# ---------------------------------------------------------------- the model from the starts

def model_rollout(step_fn, pot_fn, bad_fn, q, p, masses, cell, n_steps, keep_states=False):
    """The loop of eval/rollout_water.py with --conserve_energy and no other option, for B systems stepped
    together: model step, then every momentum of a system is multiplied by sqrt(1 - (E' - E) / K') so that the
    total energy (exact potential energy plus kinetic energy) is what it was before the step; a system stops at
    its first unphysical step. step_fn(q, p) -> next (q, p); pot_fn(q) -> potential energy (eV) per system, NaN
    if rejected; bad_fn(q, p) -> a reason string per system ('' if physical).
    Returns properties [B, n_steps + 1, 7] (NaN after a stop), total energy [B, n_steps + 1], the step each
    system stopped at (-1: it did not), the reasons, the number of steps that could not be rescaled, the last
    (q, p), and the states at every step if keep_states."""
    q = np.array(q, float); p = np.array(p, float)
    B = q.shape[0]
    feat = np.full((B, n_steps + 1, len(NAMES)), np.nan)
    E = np.full((B, n_steps + 1), np.nan)
    states = (np.full((n_steps + 1,) + q.shape, np.nan), np.full((n_steps + 1,) + p.shape, np.nan)) if keep_states else None
    alive = np.ones(B, bool)
    stopped_at = np.full(B, -1)
    reason = [""] * B
    not_rescaled = 0
    model_rollout.alpha = np.full((B, n_steps), np.nan)               # the rescaling factor of every step (kept for a later look)
    V = np.array(pot_fn(q), float)
    for k in range(n_steps + 1):
        feat[alive, k] = features(q[alive], p[alive], masses, cell)
        E[alive, k] = kinetic_total(p[alive], masses) + V[alive]
        if keep_states:
            states[0][k, alive] = q[alive]; states[1][k, alive] = p[alive]
        if k == n_steps or not alive.any():
            break
        idx = np.where(alive)[0]
        qn, pn = step_fn(q[idx], p[idx])
        e_before = kinetic_total(p[idx], masses) + V[idx]
        v_new = np.array(pot_fn(qn), float)
        k_new = kinetic_total(pn, masses)
        arg = 1.0 - (k_new + v_new - e_before) / k_new
        okk = arg > 0
        not_rescaled += int((~okk).sum())
        alpha = np.where(okk, np.sqrt(np.where(okk, arg, 1.0)), 1.0)
        pn = pn * alpha[:, None, None]
        model_rollout.alpha[idx, k] = alpha
        V[idx] = v_new
        q[idx], p[idx] = qn, pn
        why = bad_fn(qn, pn)
        for j, b in enumerate(idx):
            if why[j]:
                alive[b] = False; stopped_at[b] = k + 1; reason[b] = why[j]
    return feat, E, stopped_at, reason, not_rescaled, q, p, states


def mode_model(args):
    import shutil
    import torch
    from eval.eval_onestep import load_flashmd
    from eval.qtip4pf_ase import QTIP4PF, config_masses, potential_energy
    from eval.rollout_water import batched_step, check_order, unphysical
    assert shutil.which("i-pi-driver"), "i-pi-driver is not on PATH (source env_train.sh first)"
    assert args.starts and args.out and args.model and args.config and args.check_rollout, \
        "model needs --starts, --model, --config, --check_rollout and --out"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda" or args.allow_cpu, "no graphics card is visible (use --allow_cpu for a trial without one)"
    s = np.load(args.starts, allow_pickle=True)
    assert bool(s["checks_pass"]), "the starts file was written with a failed check"
    numbers, cell, masses = s["numbers"], s["cell"], s["masses"]
    check_order(numbers)
    masses_z = config_masses(args.config)
    assert np.allclose(masses, [masses_z[int(z)] for z in numbers]), "the masses of the starts file are not the masses of the model's config"
    model = load_flashmd(args.model, STRIDE_FS, device)
    arms = [str(a) for a in s["arms"]]
    q0, p0 = s["q0"], s["p0"]
    S = q0.shape[0]
    n, n_zero = args.n_steps or int(s["n_steps"]), args.control_steps
    calc = QTIP4PF()

    def pot(qq):                                       # as in eval/rollout_water.py
        out = []
        for x in qq:
            try:
                out.append(potential_energy(calc, numbers, x, cell, masses) if np.isfinite(x).all() else np.nan)
            except RuntimeError:
                if calc.proc.poll() is not None:       # the driver has exited: stop, do not go on uncorrected
                    raise
                out.append(np.nan)
        return np.array(out)

    step = lambda qq, pp: batched_step(model, numbers, qq, pp, cell, masses, device)          # noqa: E731
    bad = lambda qq, pp: unphysical(qq, pp, numbers, cell, masses, device)                     # noqa: E731
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)

    try:
        # must work: this loop, started where the saved rollout started, lands on the saved rollout's states
        r = np.load(args.check_rollout, allow_pickle=True)
        assert str(r["model"]).split("/")[-3:] == args.model.split("/")[-3:], \
            f"the saved rollout was made with {r['model']}, not with {args.model}"
        steps_saved = [int(k) for k in r["saved_steps"]]
        kc = args.check_steps
        assert all(k in steps_saved for k in range(kc + 1)), "the saved rollout does not hold its first steps"
        first = [steps_saved.index(k) for k in range(kc + 1)]
        rq = np.array(r["q"][first]); rp = np.array(r["p"][first])    # each read once
        Bc = rq.shape[1]
        t0 = time.time()
        _, Ec, _, _, _, _, _, st = model_rollout(step, pot, bad, rq[0], rp[0], masses, cell, kc, keep_states=True)
        st2 = model_rollout(step, pot, bad, rq[0], rp[0], masses, cell, 1, keep_states=True)[7]   # the same first step again: the yardstick
        rel_q = lambda a, b: float((np.abs(a - b) / np.maximum(np.abs(b), 1.0)).max())   # noqa: E731  relative to the coordinate, or absolute below 1 A (as check_onestep)
        rel_p = lambda a, b: float(np.abs(a - b).max() / np.sqrt((rp ** 2).mean()))      # noqa: E731
        rq1, rp1 = rel_q(st2[0][1], st[0][1]), rel_p(st2[1][1], st[1][1])
        lq, lp = max(1e-5, 10 * rq1), max(1e-5, 10 * rp1)
        # a ceiling on the yardstick itself: a model or force driver that answers differently from call to call by more
        # than rounding would otherwise raise its own limit
        check("two runs of the same first step agree to rounding", rq1 <= 1e-4 and rp1 <= 1e-4,
              f"position {rq1:.1e}, momentum {rp1:.1e} of the momentum spread (ceiling 1e-4 each)")
        check("this loop repeats step 1 of the saved rollout", rel_q(st[0][1], rq[1]) <= lq and rel_p(st[1][1], rp[1]) <= lp,
              f"largest difference: position {rel_q(st[0][1], rq[1]):.2e} (limit {lq:.1e}), momentum {rel_p(st[1][1], rp[1]):.2e} of the momentum spread (limit {lp:.1e}); "
              f"the limits are 1e-5 or 10 times the difference between two runs of the same step here ({rq1:.1e}, {rp1:.1e}); "
              f"at step {kc}: {rel_q(st[0][kc], rq[kc]):.2e}, {rel_p(st[1][kc], rp[kc]):.2e} (reported: rounding grows through chaos); {Bc} runs, {time.time() - t0:.0f} s")
        dE = np.abs(Ec - Ec[:, :1]).max() / (len(numbers) // 3) * 1e3
        check("the energy correction keeps the total energy", dE < 1e-6, f"largest change {dE:.2e} meV per molecule")
        # must show nothing, at full size and before the long runs: a copy displaced by 0 K stays on the untouched run.
        # The graphics card may round differently from call to call and chaos makes that grow, so the yardstick is
        # the same untouched batch run twice. near_O is a count that moves in steps of 2 / n_mol and is left out.
        C = min(args.batch, S)
        kz = 16
        rep = [model_rollout(step, pot, bad, q0[:C], p0[:C, arms.index("untouched")], masses, cell, kz)[0][..., K_PROPS] for _ in range(2)]
        fz = model_rollout(step, pot, bad, q0[:C], p0[:C, arms.index("zero_copy")], masses, cell, kz)[0]
        g_rep = float(np.abs(rep[1] - rep[0]).max()); g_zero = float(np.abs(fz[..., K_PROPS] - rep[0]).max())
        g_zero2 = float(np.abs(fz[:, :3][..., K_PROPS] - rep[0][:, :3]).max()); g_rep2 = float(np.abs(rep[1][:, :3] - rep[0][:, :3]).max())
        lim, lim2 = max(0.05, 10 * g_rep), max(0.05, 10 * g_rep2)
        check("two runs of the same untouched batch agree to rounding", g_rep2 <= 0.5 and g_rep <= 5.0,
              f"largest gap of a property in kelvin: {g_rep2:.2e} over 2 steps (ceiling 0.5), {g_rep:.2e} over {kz} steps (ceiling 5)")
        check(f"control, a copy displaced by 0 K stays on the untouched run ({C} systems)", g_zero2 <= lim2 and g_zero <= lim,
              f"largest gap of a property in kelvin: {g_zero2:.2e} over 2 steps (limit {lim2:.2e}), {g_zero:.2e} over {kz} steps (limit {lim:.2e}); "
              f"each limit is 0.05 K or 10 times the gap between two runs of the same untouched batch ({g_rep2:.2e} over 2 steps, {g_rep:.2e} over {kz})")
        if args.check_only:
            print("check only: stopping here")
            return 0 if ok else 1
        if args.trial:
            S, n, n_zero = min(S, 2), 4, 3
        feat = np.full((S, len(RUN_ARMS), n + 1, len(NAMES)), np.nan)
        stopped = np.full((S, len(RUN_ARMS)), -1)
        reasons = np.full((S, len(RUN_ARMS)), "", dtype=object)
        last_q = np.full((S, len(RUN_ARMS)) + q0.shape[1:], np.nan); last_p = np.full_like(last_q, np.nan)
        energy = np.full((S, len(RUN_ARMS), n + 1), np.nan)
        alpha = np.full((S, len(RUN_ARMS), n), np.nan)
        not_rescaled = 0
        t0 = time.time()
        try:
            for lo in range(0, S, args.batch):         # a batch is the starts of one step (one per run), as the saved rollout's batch
                sel = np.arange(lo, min(lo + args.batch, S))
                for a, name in enumerate(RUN_ARMS):
                    f, E, st_at, why, nr, ql, pl, _ = model_rollout(step, pot, bad, q0[sel], p0[sel, arms.index(name)], masses, cell, n)
                    feat[sel, a], stopped[sel, a], last_q[sel, a], last_p[sel, a] = f, st_at, ql, pl
                    reasons[sel, a] = why
                    energy[sel, a], alpha[sel, a] = E, model_rollout.alpha
                    not_rescaled += nr
                    print(f"starts {lo} to {sel[-1]}, arm {name}: {int((st_at < 0).sum())} of {len(sel)} reached step {n}, {time.time() - t0:.0f} s", flush=True)
        except Exception as err:                       # keep what is finished: the file is written, the checks fail
            check("the model runs ended without an error", False, repr(err))
        f_start = features(np.repeat(q0[:S, None], len(RUN_ARMS), 1), p0[:S][:, [arms.index(nm) for nm in RUN_ARMS]], masses, cell)
        d0 = np.abs(feat[:, :, 0] - f_start).max()
        check("step 0 of every run has the properties of the start of its own arm", d0 < 1e-9, f"largest difference {d0:.2e}")
        check("no run stopped at an unphysical step", (stopped < 0).all(), f"{int((stopped >= 0).sum())} of {stopped.size} stopped")
        check("every property is finite at every step", np.isfinite(feat).all())
        e_ok = np.isfinite(energy).all()
        e_drift = float(np.abs(energy - energy[:, :, :1]).max()) / (len(numbers) // 3) * 1e3 if e_ok else np.nan
        check("the total energy is finite and kept at every step of every run, and every step was rescaled",
              e_ok and e_drift < 1e-6 and not_rescaled == 0, f"largest change {e_drift:.2e} meV per molecule; {not_rescaled} steps could not be rescaled")
    finally:
        calc.close()
    np.savez_compressed(args.out, feat=feat, feat_zero=fz, names=np.array(NAMES), run_arms=np.array(RUN_ARMS), stopped_at=stopped,
                        reasons=reasons.astype(str), last_q=last_q, last_p=last_p, not_rescaled=not_rescaled, n_steps=n,
                        total_energy_eV=energy, alpha=alpha.astype(np.float32), control_gap_K=g_zero, repeat_gap_K=g_rep,
                        control_gap_2_steps_K=g_zero2, repeat_gap_2_steps_K=g_rep2, repeat_step1_position=rq1, repeat_step1_momentum=rp1,
                        starts=args.starts, model=args.model, config=args.config, trial=bool(args.trial), checks_pass=ok)
    print(f"written {args.out}, {time.time() - t0:.0f} s")
    return 0 if ok else 1


# ---------------------------------------------------------------- the comparison

def by_run(x, start_run, B):
    """x [S, ...] -> [B, ...]: mean over the starts of each run (the run is the unit that is resampled)."""
    out = np.full((B,) + x.shape[1:], np.nan)
    for b in range(B):
        m = start_run == b
        if m.any():
            out[b] = x[m].mean(0)
    return out


def half_time(curve, w):
    """curve [T]: the mean gap at steps 0, 1, ... Time (ps) at the centre of the first block of w steps whose
    mean is at or below half of the gap at step 0 (a block that has changed sign counts), or None if no block is.
    Descriptive only: the readings of the card use window means with their standard errors."""
    nb = len(curve) // w
    bm = curve[:nb * w].reshape(nb, w).mean(1) / curve[0]
    hit = np.where(bm <= 0.5)[0]
    return None if len(hit) == 0 else float((hit[0] * w + (w - 1) / 2) * STRIDE_FS / 1000)


def window_per_run(per_run, a_ps, b_ps):
    """per_run [B, T, ...] -> [B, ...]: mean over the steps with a_ps <= time < b_ps, or None if the run does not
    reach the end of the window."""
    t = np.arange(per_run.shape[1]) * STRIDE_FS / 1000
    m = (t >= a_ps) & (t < b_ps)
    if not m.any() or t[-1] < b_ps - STRIDE_FS / 1000 - 1e-9:
        return None
    return per_run[:, m].mean(1)


def mean_se(v):
    """Mean and standard error over the runs (axis 0)."""
    return v.mean(0), v.std(0, ddof=1) / np.sqrt(v.shape[0])


def against(mean, se, line):
    """'below', 'above' or 'unclear': where a mean with its standard error lies against a line, with a margin of
    two standard errors."""
    if not (np.isfinite(mean) and np.isfinite(se)):
        return "unclear"
    return "below" if mean + 2 * se < line else ("above" if mean - 2 * se > line else "unclear")


def summarise(per_run, prop, w, n_boot, rng):
    """per_run [B, T, 9]: gap of every property, run by run. The curve, the windows, and (descriptive) the time to halve of `prop`."""
    B, T, _ = per_run.shape
    i = NAMES9.index(prop)
    mean, se = mean_se(per_run)
    ht = half_time(mean[:, i], w)
    boot = np.array([np.inf if h is None else h for h in (half_time(per_run[rng.integers(0, B, B), :, i].mean(0), w) for _ in range(n_boot))])
    # no interpolation between resamples: "not reached" is kept as infinity
    lo, hi = (np.percentile(boot, 2.5, method="lower"), np.percentile(boot, 97.5, method="higher")) if n_boot else (np.nan, np.nan)
    windows = []
    for a, b in WINDOWS_PS:
        v = window_per_run(per_run, a, b)
        if v is not None:
            m_, s_ = mean_se(v)
            windows.append({"from_ps": a, "to_ps": b, "mean": m_.tolist(), "standard_error": s_.tolist()})
    nb = T // w
    blocks = per_run[:, :nb * w, i].reshape(B, nb, w).mean(2)          # [B, nb]: the followed property, block means, run by run
    fin = lambda x: None if not np.isfinite(x) else float(x)          # noqa: E731
    return {"property": prop, "block_steps": w, "start": float(mean[0, i]), "start_standard_error": float(se[0, i]),
            "half_time_ps": ht, "half_time_95_low_ps": fin(lo), "half_time_95_high_ps": fin(hi),
            "run_length_ps": float((T - 1) * STRIDE_FS / 1000), "windows": windows, "mean": mean.tolist(), "standard_error": se.tolist(),
            "block_time_ps": ((np.arange(nb) * w + (w - 1) / 2) * STRIDE_FS / 1000).tolist(),
            "block_mean": blocks.mean(0).tolist(), "block_standard_error": (blocks.std(0, ddof=1) / np.sqrt(B)).tolist(),
            "block_per_run": blocks.tolist()}


def window_of(summary, a, b):
    """Mean and standard error of the followed property in a window of a summary, or (nan, nan)."""
    i = NAMES9.index(summary["property"])
    for w in summary["windows"]:
        if w["from_ps"] == a and w["to_ps"] == b:
            return w["mean"][i], w["standard_error"][i]
    return float("nan"), float("nan")


def analyse(start_run, B, n_mol, exact_feat, model_feat, end_feat, ref_mean, n_boot=1000, seed=0, log=print, strict=True):
    """exact_feat, model_feat [S, 3, T, 7] (arms in the order of RUN_ARMS); end_feat [B, T_end, 7]; ref_mean [B, 7].
    strict: stop if a gap at step 0 is not the displacement of its arm (off only for the made-up runs of the self-test)."""
    rng = np.random.default_rng(seed)
    res = {"names": NAMES9, "arms": {k: ARMS[k] for k in RUN_ARMS[1:]}, "followed_property": PRIMARY, "stride_fs": STRIDE_FS,
           "starts": int(len(start_run)), "runs": int(B), "late_window_ps": LATE_PS, "exact": {}, "model": {}}
    d0 = float(np.abs(exact_feat[:, :, 0] - model_feat[:, :, 0]).max())
    assert d0 < 1e-6 or not strict, f"exact and model runs do not start from the same states (largest difference of a property at step 0: {d0:.2e})"
    gaps = {}
    for runner, feat in (("exact", exact_feat), ("model", model_feat)):
        f9 = nine(feat, n_mol)
        for a, name in enumerate(RUN_ARMS):
            if name == "untouched":
                continue
            gap = by_run(f9[:, a] - f9[:, 0], start_run, B)           # [B, T, 9]
            assert np.isfinite(gap).all(), f"{runner} {name}: a gap is not finite (a run stopped, or a run has no start)"
            g0 = gap[:, 0, NAMES9.index(PRIMARY[name])]
            assert np.abs(g0 - start_gap(name)).max() < 1e-6 or not strict, \
                f"{runner} {name}: the gap at step 0 is {g0.mean():+.6f} K, not the {start_gap(name):+.1f} K of this arm"
            gaps[runner, name] = gap
            res[runner][name] = summarise(gap, PRIMARY[name], BLOCK[name], n_boot, rng)
    excess = nine(end_feat, n_mol) - nine(ref_mean, n_mol)[:, None]
    res["exact"]["rollout_end"] = summarise(excess, PRIMARY["rollout_end"], BLOCK["rollout_end"], n_boot, rng)
    # reported: the untouched exact runs against the long-run mean of their run (should be near zero: checks ref_mean)
    floor = by_run(nine(exact_feat[:, 0], n_mol) - nine(ref_mean, n_mol)[start_run][:, None], start_run, B)
    res["exact"]["untouched_minus_long_run_mean"] = {"windows": [
        {"from_ps": a, "to_ps": b, "mean": mean_se(v)[0].tolist(), "standard_error": mean_se(v)[1].tolist()}
        for a, b in WINDOWS_PS for v in [window_per_run(floor, a, b)] if v is not None]}

    # the late gap of each displaced arm: model against exact, run by run
    ex, mo = res["exact"], res["model"]
    late = {}
    for name in RUN_ARMS[1:]:
        i = NAMES9.index(PRIMARY[name])
        a, b = LATE_PS[name]
        ve, vm = window_per_run(gaps["exact", name][..., i], a, b), window_per_run(gaps["model", name][..., i], a, b)
        s = np.sign(start_gap(name)); G = abs(start_gap(name))
        if ve is None:
            late[name] = {"model_against_exact": "unclear (the run is shorter than the window)"}
            continue
        (me, se_e), (mm, se_m), (md, se_d) = mean_se(ve), mean_se(vm), mean_se(vm - ve)
        if against(s * md, se_d, G / MARGIN[name]) == "above":
            verdict = "the model keeps much more of the gap than exact dynamics"
        elif against(s * md, se_d, G / MARGIN[name]) == "below":
            verdict = "the model keeps about as much of the gap as exact dynamics, or less"
        else:
            verdict = "unclear"
        late[name] = {"window_ps": [a, b], "exact": float(me), "exact_standard_error": float(se_e), "model": float(mm),
                      "model_standard_error": float(se_m), "model_minus_exact": float(md), "model_minus_exact_standard_error": float(se_d),
                      "line_K": float(G / MARGIN[name]), "model_against_exact": verdict,
                      "model_clearly_keeps_less": bool(s * md + 2 * se_d < 0), "model_not_much_less": bool(s * md + 2 * se_d > -G / MARGIN[name])}
    res["late_gap"] = late

    # the card's predictions and reading. Each uses a window mean with a margin of two standard errors.
    Gv = abs(start_gap("vib_hot"))
    w25, w510 = window_of(ex["vib_hot"], 2.0, 5.0), window_of(ex["vib_hot"], 5.0, 10.0)
    st25, st510 = against(*w25, Gv / 2), against(*w510, Gv / 2)       # the start gap of vib_hot is positive
    exact_speed = "fast" if st25 == "below" else ("slow" if st510 == "above" else "unclear")
    p3a = {"above": "true", "below": "false", "unclear": "unclear"}[st510]
    lv = late["vib_hot"]
    p3b = "unclear" if "model_clearly_keeps_less" not in lv else ("false" if lv["model_clearly_keeps_less"] else "true (the model is not shown to be faster)")
    r_ex, r_mo = ex["rot_cold"]["half_time_ps"], mo["rot_cold"]["half_time_ps"]
    p2 = r_ex is not None and r_ex <= 0.5 and r_mo is not None and r_mo <= 0.5
    e = excess[..., NAMES9.index("intra_energy_K")]
    first, at10 = window_per_run(e, 0.0, 0.25), window_per_run(e, 9.5, 10.5)
    if at10 is None or first is None:
        p4, p4_mean, p4_se = "unclear", float("nan"), float("nan")
    else:
        p4_mean, p4_se = (float(x) for x in mean_se(at10 - 0.5 * first))
        p4 = {"above": "true", "below": "false", "unclear": "unclear"}[against(p4_mean, p4_se, 0.0)]
        if against(*(float(x) for x in mean_se(first)), 0.0) != "above":      # no clear excess at the start: nothing to halve
            p4 = "unclear"
    mv = lv.get("model_against_exact", "unclear")
    if exact_speed == "slow" and lv.get("model_not_much_less", False) and not lv.get("model_clearly_keeps_less", True):
        reading = "A: exact dynamics is slow to take the energy back and the model is no faster: a slow leak piles up"
    elif exact_speed == "fast" and mv.startswith("the model keeps much more"):
        reading = "B: exact dynamics takes the energy back within a few ps and the model does not: the model lacks the return path"
    elif exact_speed == "fast" and mv.startswith("the model keeps about as much"):
        reading = "C: exact dynamics and the model both take the energy back within a few ps: slow return does not explain the pile-up"
    else:
        reading = "D: none of the three readings written in advance is established (see the curves)"
    res["predictions"] = {
        "P2_turning_gap_at_or_below_half_within_0.5_ps_for_both": bool(p2),
        "turning_late_gap_model_against_exact": late["rot_cold"].get("model_against_exact", "unclear"),
        "P3a_exact_has_not_halved_vibration_gap_within_10_ps": p3a,
        "P3b_model_is_no_faster_than_exact_for_vibration": p3b,
        "P4_rollout_end_excess_still_above_half_at_10_ps": p4,
        "rollout_end_excess_at_10_ps_minus_half_of_start": p4_mean, "rollout_end_excess_at_10_ps_minus_half_of_start_standard_error": p4_se,
        "rollout_end_start_first_0.25_ps": float("nan") if first is None else float(first.mean()),
        "rollout_end_start_standard_error": float("nan") if first is None else float(first.std(ddof=1) / np.sqrt(B)),
        "vibration_exact_speed": exact_speed, "vibration_late_gap_model_against_exact": mv, "reading": reading}
    fmt = lambda h: "not within the run" if h is None else f"{h:.3f} ps"   # noqa: E731
    for runner in ("exact", "model"):
        for name in RUN_ARMS[1:]:
            d = res[runner][name]
            log(f"{runner:6s} {name:9s} {d['property']:15s} start {d['start']:+8.3f} K   first block at or below half: {fmt(d['half_time_ps'])} "
                f"(95% {fmt(d['half_time_95_low_ps'])} to {fmt(d['half_time_95_high_ps'])})")
            for w in d["windows"]:
                i = NAMES9.index(d["property"])
                log(f"          {w['from_ps']:5.2f} to {w['to_ps']:5.2f} ps: {w['mean'][i]:+8.3f} (standard error {w['standard_error'][i]:.3f})")
    d = ex["rollout_end"]
    log(f"exact  rollout_end intra_energy_K start {d['start']:+8.3f} K (standard error {d['start_standard_error']:.3f})   first block at or below half: {fmt(d['half_time_ps'])}")
    for w in d["windows"]:
        i = NAMES9.index("intra_energy_K")
        log(f"          {w['from_ps']:5.2f} to {w['to_ps']:5.2f} ps: {w['mean'][i]:+8.3f} (standard error {w['standard_error'][i]:.3f})")
    for name, lg in late.items():
        log(f"late gap {name}: {lg}")
    for k, v in res["predictions"].items():
        log(f"{k}: {v}")
    return res


def mode_analyse(args):
    assert args.starts and args.exact and args.model_file and args.out, "analyse needs --starts, --exact, --model_file and --out"
    s = np.load(args.starts, allow_pickle=True)
    e = np.load(args.exact, allow_pickle=True)
    m = np.load(args.model_file, allow_pickle=True)
    for name, f in (("starts", s), ("exact", e), ("model", m)):
        assert bool(f["checks_pass"]), f"the {name} file was written with a failed check"
    assert args.allow_trial or (not bool(e["trial"]) and not bool(m["trial"])), "a trial file is analysed only with --allow_trial"
    assert [str(a) for a in e["run_arms"]] == RUN_ARMS and [str(a) for a in m["run_arms"]] == RUN_ARMS
    assert e["feat"].shape == m["feat"].shape, "exact and model runs do not have the same starts and length"
    assert (m["stopped_at"] < 0).all(), "a model run stopped at an unphysical step"
    S = e["feat"].shape[0]
    start_run = s["start_run"][:S]
    B = len(s["runs"]) if not args.allow_trial else int(start_run.max()) + 1
    res = analyse(start_run, B, int(s["n_mol"]), e["feat"], m["feat"], e["feat_end"][:B], s["ref_mean"][:B], args.n_boot, args.seed)
    res["tested_on"] = args.tested_on
    res["files"] = {"starts": args.starts, "exact": args.exact, "model": args.model_file}
    res["start_steps"] = sorted(set(int(x) for x in s["start_step"]))
    res["exact_read_off_natural_fluctuations"] = {str(nm): {"mean": s["lr_mean"][k].tolist(), "standard_error": s["lr_se"][k].tolist()}
                                                  for k, nm in enumerate(s["lr_arms"])}
    with open(args.out, "w") as fh:
        json.dump(res, fh)
    print(f"written {args.out}")
    return 0


# ---------------------------------------------------------------- self-test (numpy only)

def _toy_box(rng, n=27, T=300.0, box_velocity=False):
    """n water-like molecules on a grid, turned at random, with thermal momenta. Returns q, p [3n, 3], masses, box lengths."""
    side = int(round(n ** (1 / 3)))
    assert side ** 3 == n
    L = np.array([3.1 * side] * 3)
    mO, mH = 15.9994, 1.00794
    masses = np.tile([mO, mH, mH], n)
    r_eq, th = 0.9419, np.radians(107.4)
    grid = np.array([[i, j, k] for i in range(side) for j in range(side) for k in range(side)]) * 3.1 + 0.4
    q = np.empty((n, 3, 3))
    for a in range(n):
        mol = np.array([[0, 0, 0], [r_eq * (1 + 0.03 * rng.standard_normal()), 0, 0],
                        [r_eq * np.cos(th), r_eq * np.sin(th), 0]])
        Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
        Q = Q * np.sign(np.diag(R))
        if np.linalg.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        q[a] = mol @ Q.T + grid[a]
    q = q.reshape(3 * n, 3)
    p = rng.standard_normal((3 * n, 3)) * np.sqrt(masses * KB * T)[:, None]
    p -= masses[:, None] * (p.sum(0) / masses.sum())
    if box_velocity:
        p += masses[:, None] * np.array([0.01, -0.02, 0.005])
    return q, p, masses, L


def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")

    rng = np.random.default_rng(0)
    q, p, masses, L = _toy_box(rng)
    n = len(masses) // 3
    i9 = {nm: i for i, nm in enumerate(NAMES9)}
    f0 = nine(features(q, p, masses, L), n)
    # 1. vibration + 20 K, paid by movement and turning
    pv = displace(q, p, masses, L, "vib", 20.0, ("trans", "rot"))
    fv = nine(features(q, pv, masses, L), n)
    check("vib_hot: vibration + 20 K", abs(fv[i9["vib_K"]] - f0[i9["vib_K"]] - 20.0) < 1e-9, f"{fv[i9['vib_K']] - f0[i9['vib_K']]:+.12f}")
    check("vib_hot: energy inside molecules + 30 K", abs(fv[i9["intra_energy_K"]] - f0[i9["intra_energy_K"]] - 30.0) < 1e-9)
    rt, rr = fv[i9["trans_K"]] / f0[i9["trans_K"]], fv[i9["rot_K"]] / f0[i9["rot_K"]]
    check("vib_hot: movement and turning are scaled by one common factor below 1", abs(rt - rr) < 1e-12 and rt < 1, f"{rt:.6f} {rr:.6f}")
    check("vib_hot: total kinetic energy unchanged", abs(kinetic_total(pv, masses) / kinetic_total(p, masses) - 1) < 1e-13)
    check("vib_hot: total momentum unchanged", np.abs(pv.sum(0) - p.sum(0)).max() < 1e-12)
    check("vib_hot: bond and angle energies and near neighbours unchanged (positions are not touched)",
          np.abs(fv[[i9["stretch_K"], i9["bend_K"], i9["near_O"]]] - f0[[i9["stretch_K"], i9["bend_K"], i9["near_O"]]]).max() == 0)
    # the kelvin by hand: the temperature of all atoms is unchanged, so 3n x 20 = (3n - 3) x d_trans + 3n x d_rot must hold
    lhs = 3 * n * 20.0 + (3 * n - 3) * (fv[i9["trans_K"]] - f0[i9["trans_K"]]) + 3 * n * (fv[i9["rot_K"]] - f0[i9["rot_K"]])
    check("vib_hot: what vibration gains, movement and turning lose (degrees of freedom counted by hand)", abs(lhs) < 1e-8, f"{lhs:.2e}")
    # 2. turning - 10 K, paid by movement only
    pr = displace(q, p, masses, L, "rot", -10.0, ("trans",))
    fr = nine(features(q, pr, masses, L), n)
    check("rot_cold: turning - 10 K, vibration unchanged", abs(fr[i9["rot_K"]] - f0[i9["rot_K"]] + 10.0) < 1e-9 and abs(fr[i9["vib_K"]] - f0[i9["vib_K"]]) < 1e-9)
    check("rot_cold: movement gains 10 K x 3n / (3n - 3)", abs(fr[i9["trans_K"]] - f0[i9["trans_K"]] - 10.0 * 3 * n / (3 * n - 3)) < 1e-9)
    check("rot_cold: total kinetic energy and total momentum unchanged",
          abs(kinetic_total(pr, masses) / kinetic_total(p, masses) - 1) < 1e-13 and np.abs(pr.sum(0) - p.sum(0)).max() < 1e-12)
    # 3. zero displacement goes through the same code and changes nothing beyond rounding
    pz = displace(q, p, masses, L, "vib", 0.0, ("trans", "rot"))
    check("zero displacement returns the momenta (rounding only)", np.abs(pz - p).max() < 1e-12 * np.abs(p).max(), f"{np.abs(pz - p).max():.2e}")
    # 4. a box that moves as a whole keeps its motion; the temperatures change as asked
    qb, pb, _, _ = _toy_box(rng, box_velocity=True)
    fb0 = nine(features(qb, pb, masses, L), n)
    pbv = displace(qb, pb, masses, L, "vib", 20.0, ("trans", "rot"))
    fbv = nine(features(qb, pbv, masses, L), n)
    check("moving box: total momentum kept, vibration + 20 K", np.abs(pbv.sum(0) - pb.sum(0)).max() < 1e-12 and abs(fbv[i9["vib_K"]] - fb0[i9["vib_K"]] - 20.0) < 1e-9)
    kb = lambda pp: kinetic_total(pp - masses[:, None] * pp.sum(0) / masses.sum(), masses)   # noqa: E731
    check("moving box: kinetic energy relative to the box unchanged", abs(kb(pbv) / kb(pb) - 1) < 1e-13)
    # 5. a batch gives what the states give one by one; hydrogens written across the box edge change nothing
    Q2 = np.stack([q, qb]); P2 = np.stack([p, pb])
    pb2 = displace(Q2, P2, masses, L, "vib", 20.0, ("trans", "rot"))
    check("a batch of states equals the states one by one", np.abs(pb2[0] - pv).max() == 0 and np.abs(pb2[1] - pbv).max() == 0)
    qw = q.copy(); qw[1::3] += L * np.array([1, 0, -1])                # the first hydrogen of every molecule in another periodic copy
    check("hydrogens written in another periodic copy: same displaced momenta", np.abs(displace(qw, p, masses, L, "vib", 20.0, ("trans", "rot")) - pv).max() < 1e-12)
    # 6. must fail: asking for more energy than the payers hold
    try:
        displace(q, p, masses, L, "vib", 1000.0, ("trans", "rot"))
        check("asking for more kinetic energy than there is raises an error", False)
    except AssertionError:
        check("asking for more kinetic energy than there is raises an error", True)
    # 7. the rollout loop: a made-up step that loses 1% of every momentum and moves atoms a little; made-up potential
    k_spring = 0.5
    pot = lambda qq: 0.5 * k_spring * ((qq - q[None]) ** 2).sum((1, 2))     # noqa: E731
    step = lambda qq, pp: (qq + 0.002 * pp / masses[None, :, None], 0.99 * pp)   # noqa: E731
    never = lambda qq, pp: [""] * len(qq)                               # noqa: E731
    Q3 = np.stack([q, q, q]); P3 = np.stack([p, pv, pr])
    f, E, st, why, nr, ql, pl, states = model_rollout(step, pot, never, Q3, P3, masses, L, 20, keep_states=True)
    check("rollout loop: the energy correction keeps the total energy of every system", np.abs(E / E[:, :1] - 1).max() < 1e-12 and nr == 0, f"{np.abs(E / E[:, :1] - 1).max():.2e}")
    check("rollout loop: properties at step 0 are those of the starts", np.abs(nine(f[:, 0], n) - np.stack([f0, fv, fr])).max() < 1e-9)
    # by hand for one system and one step
    qn = q + 0.002 * p / masses[:, None]; pn = 0.99 * p
    e_before = kinetic_total(p, masses) + 0.0
    alpha = np.sqrt(1 - (kinetic_total(pn, masses) + pot(qn[None])[0] - e_before) / kinetic_total(pn, masses))
    check("rollout loop: step 1 of system 0 by hand", np.abs(states[0][1, 0] - qn).max() < 1e-13 and np.abs(states[1][1, 0] - alpha * pn).max() < 1e-13)
    check("rollout loop: the returned last state is the state at the last step", np.abs(ql - states[0][-1]).max() == 0 and np.abs(pl - states[1][-1]).max() == 0)
    calls = {"k": 0}

    def bad_at_3(qq, pp):                                              # the second system of the batch becomes unphysical at step 3
        calls["k"] += 1
        return ["made-up reason" if (calls["k"] == 3 and i == 1) else "" for i in range(len(qq))]
    f2, E2, st2, why2, _, _, _, _ = model_rollout(step, pot, bad_at_3, Q3, P3, masses, L, 8)
    check("rollout loop: a system that becomes unphysical at step 3 stops there and the others go on",
          st2.tolist() == [-1, 3, -1] and why2[1] == "made-up reason" and np.isfinite(f2[1, :3]).all() and np.isnan(f2[1, 3:]).all()
          and np.isfinite(f2[[0, 2]]).all())
    check("rollout loop: the other systems are not changed by the stop", np.abs(f2[[0, 2]] - f[[0, 2], :9]).max() < 1e-9)
    # a step that cannot be rescaled (potential energy rises by more than the kinetic energy) is counted and left
    big = lambda qq: np.full(len(qq), 1e6) * (np.abs(qq - q[None]).max((1, 2)) > 0)   # noqa: E731
    _, _, _, _, nr3, _, _, _ = model_rollout(step, big, never, Q3[:1], P3[:1], masses, L, 2)
    check("rollout loop: a step that cannot be rescaled is counted", nr3 >= 1, f"{nr3}")

    check("rollout loop: the rescaling factor of step 1 is kept", abs(model_rollout.alpha[0, 0] - 1.0) < 1.0 and np.isfinite(model_rollout.alpha).all())
    # a starting potential energy that is not zero: the first correction must use it
    pot2 = lambda qq: 3.0 + 0.5 * k_spring * ((qq - q[None]) ** 2).sum((1, 2))   # noqa: E731
    _, E4, _, _, _, _, _, st4 = model_rollout(step, pot2, never, Q3[:1], P3[:1], masses, L, 3, keep_states=True)
    check("rollout loop: a constant added to the potential energy changes the energy by that constant and nothing else",
          np.abs(E4 - E[:1, :4] - 3.0).max() < 1e-12 and np.abs(st4[1] - states[1][:4, :1]).max() < 1e-13)

    # 8. the comparison, on made-up runs with known return times
    B, per, T = 28, 3, 626
    S = B * per
    start_run = np.tile(np.arange(B), per)
    t = np.arange(T) * STRIDE_FS / 1000
    base = 300.0 + rng.standard_normal((S, 1, T, 7))                   # the untouched run, shared by its displaced copies
    kv, kr = ARMS["vib_hot"][1], ARMS["rot_cold"][1]
    Gv = start_gap("vib_hot")

    def made_up(tau_vib, tau_rot, noise):
        feat = np.repeat(base, 3, 1).copy()
        iv, ir, it_ = NAMES.index("vib_K"), NAMES.index("rot_K"), NAMES.index("trans_K")
        feat[:, 1, :, iv] += kv * np.exp(-t / tau_vib)                  # intra_energy_K = 1.5 vib + stretch + bend
        feat[:, 2, :, ir] += kr * np.exp(-t / tau_rot)
        feat[:, 2, :, it_] += -kr * np.exp(-t / tau_rot)
        feat[:, 1:] += noise * rng.standard_normal((S, 2, T, 7)) * (t > 0)[None, None, :, None]   # no noise at step 0: the twins start together
        return feat
    ref = 300.0 + 5.0 * rng.standard_normal((B, 7))                    # long-run means that differ from run to run
    te = np.arange(1876) * STRIDE_FS / 1000
    endf = np.repeat(ref[:, None], 1876, 1)
    endf[:, :, NAMES.index("vib_K")] += 60.0 * np.exp(-te / 40.0)[None]
    quiet = lambda *a: None                                            # noqa: E731
    res = analyse(start_run, B, 64, made_up(40.0, 0.10, 0.5), made_up(40.0, 0.10, 0.5), endf, ref, n_boot=100, seed=1, log=quiet)
    ex, pr_ = res["exact"], res["predictions"]
    check("made-up slow vibration (40 ps): start gap as the arm asks, no block at or below half within 10 ps",
          ex["vib_hot"]["half_time_ps"] is None and abs(ex["vib_hot"]["start"] - Gv) < 1e-9, f"{ex['vib_hot']['half_time_ps']} {ex['vib_hot']['start']:.6f}")
    check("made-up fast turning (0.10 ps): first step at or below half within one step of the true 0.069 ps",
          ex["rot_cold"]["half_time_ps"] is not None and abs(ex["rot_cold"]["half_time_ps"] - 0.10 * np.log(2)) <= 0.016 + 1e-9, f"{ex['rot_cold']['half_time_ps']}")
    check("made-up case A (both slow): P2 true, P3a true, P3b true, P4 true, reading A",
          pr_["P2_turning_gap_at_or_below_half_within_0.5_ps_for_both"] and pr_["P3a_exact_has_not_halved_vibration_gap_within_10_ps"] == "true"
          and pr_["P3b_model_is_no_faster_than_exact_for_vibration"].startswith("true") and pr_["P4_rollout_end_excess_still_above_half_at_10_ps"] == "true"
          and pr_["reading"].startswith("A"), pr_["reading"])
    w, wse = window_of(ex["vib_hot"], 5.0, 10.0)
    by_hand = Gv * np.exp(-t[(t >= 5) & (t < 10)] / 40.0).mean()
    check("window mean of the gap, 5 to 10 ps, against the formula", abs(w - by_hand) < 4 * wse + 1e-9, f"{w:.3f} against {by_hand:.3f} (standard error {wse:.3f})")
    # the standard error of a window: per run, the mean of `per` starts x 312 steps of independent noise in the gap
    # (the twins share the untouched run's noise, which cancels; the displaced copy adds 0.5 in each of vib, stretch, bend: weights 1.5, 1, 1)
    sd_gap = 0.5 * np.sqrt(1.5 ** 2 + 1 + 1)
    expect = sd_gap / np.sqrt(per * ((t >= 5) & (t < 10)).sum()) / np.sqrt(B)
    check("standard error of a window mean against the known spread (within a factor 1.5)", expect / 1.5 < wse < expect * 1.5, f"{wse:.4f} against {expect:.4f}")
    p4m = pr_["rollout_end_excess_at_10_ps_minus_half_of_start"]
    e10 = 90.0 * (np.exp(-te[(te >= 9.5) & (te < 10.5)] / 40.0).mean() - 0.5 * np.exp(-te[te < 0.25] / 40.0).mean())
    check("rollout end: excess at 10 ps minus half of the start, against the formula (long-run means differ between runs)", abs(p4m - e10) < 1e-9, f"{p4m:.4f} against {e10:.4f}")
    # case B: exact fast (1.5 ps), model slow (40 ps)
    res = analyse(start_run, B, 64, made_up(1.5, 0.10, 0.5), made_up(40.0, 0.10, 0.5), endf, ref, n_boot=50, seed=1, log=quiet)
    check("made-up case B (exact 1.5 ps, model 40 ps): reading B, P3a false, P3b true",
          res["predictions"]["reading"].startswith("B") and res["predictions"]["P3a_exact_has_not_halved_vibration_gap_within_10_ps"] == "false"
          and res["predictions"]["P3b_model_is_no_faster_than_exact_for_vibration"].startswith("true"), res["predictions"]["reading"])
    lg = res["late_gap"]["vib_hot"]
    lat = (t >= 1) & (t < 10)
    check("late gap, model minus exact, against the formula",
          abs(lg["model_minus_exact"] - Gv * (np.exp(-t[lat] / 40.0).mean() - np.exp(-t[lat] / 1.5).mean())) < 4 * lg["model_minus_exact_standard_error"] + 1e-9)
    # case C: both fast
    res = analyse(start_run, B, 64, made_up(1.5, 0.10, 0.5), made_up(1.8, 0.10, 0.5), endf, ref, n_boot=50, seed=1, log=quiet)
    check("made-up case C (1.5 and 1.8 ps): reading C", res["predictions"]["reading"].startswith("C"), res["predictions"]["reading"])
    # in between (return time 6 ps): above half from 2 to 5 ps, below half from 5 to 10 ps: neither fast nor slow -> D, P3a false
    res = analyse(start_run, B, 64, made_up(6.0, 0.10, 0.5), made_up(6.0, 0.10, 0.5), endf, ref, n_boot=50, seed=1, log=quiet)
    check("made-up in-between case (6 ps): reading D, P3a false", res["predictions"]["reading"].startswith("D")
          and res["predictions"]["P3a_exact_has_not_halved_vibration_gap_within_10_ps"] == "false", res["predictions"]["reading"])
    # exact slow and the model clearly faster, but by less than the line (20 ps): P3b false, and the reading is D, not A
    res = analyse(start_run, B, 64, made_up(40.0, 0.10, 0.5), made_up(20.0, 0.10, 0.5), endf, ref, n_boot=20, seed=1, log=quiet)
    check("made-up exact slow, model clearly faster: P3b false and reading D (not A)",
          res["predictions"]["P3b_model_is_no_faster_than_exact_for_vibration"] == "false" and res["predictions"]["reading"].startswith("D"), res["predictions"]["reading"])
    # exact fast, model a little slower (2.5 ps): the late gaps differ by less than the line (a quarter of the start): reading C
    res = analyse(start_run, B, 64, made_up(1.5, 0.10, 0.5), made_up(2.5, 0.10, 0.5), endf, ref, n_boot=20, seed=1, log=quiet)
    dl = res["late_gap"]["vib_hot"]["model_minus_exact"]
    check("made-up exact 1.5 ps, model 2.5 ps: late gaps differ by less than a quarter of the start: reading C",
          0 < dl < Gv / 4 and res["predictions"]["reading"].startswith("C"), f"{dl:.2f} K against the line {Gv / 4:.1f}")
    # exact fast, model 4.5 ps: the late gaps differ by more than the line: reading B
    res = analyse(start_run, B, 64, made_up(1.5, 0.10, 0.5), made_up(4.5, 0.10, 0.5), endf, ref, n_boot=20, seed=1, log=quiet)
    dl = res["late_gap"]["vib_hot"]["model_minus_exact"]
    check("made-up exact 1.5 ps, model 4.5 ps: late gaps differ by more than a quarter of the start: reading B",
          dl > Gv / 4 and res["predictions"]["reading"].startswith("B"), f"{dl:.2f} K against the line {Gv / 4:.1f}")
    # a gap that sits exactly on the line with a spread between runs (half the runs 15 K above half of the start, half
    # 15 K below, from step 1 on): nothing can be decided: P3a unclear, reading D (never A, B or C)
    on_line = np.repeat(base, 3, 1).copy()
    side = np.where(start_run % 2 == 0, 1.0, -1.0)[:, None]
    on_line[:, 1, :, NAMES.index("vib_K")] += np.where(t > 0, (Gv / 2 + 15.0 * side) / 1.5, kv)
    on_line[:, 2, :, NAMES.index("rot_K")] += kr * np.exp(-t / 0.10)
    res = analyse(start_run, B, 64, on_line, on_line.copy(), endf, ref, n_boot=20, seed=1, log=quiet)
    check("made-up gap on the line with a spread between runs: P3a unclear, exact speed unclear, reading D",
          res["predictions"]["P3a_exact_has_not_halved_vibration_gap_within_10_ps"] == "unclear" and res["predictions"]["vibration_exact_speed"] == "unclear"
          and res["predictions"]["reading"].startswith("D"), res["predictions"]["reading"])
    # model clearly faster than exact for vibration: P3b false; model slow for turning: P2 false and the late turning gap says so
    res = analyse(start_run, B, 64, made_up(40.0, 0.10, 0.5), made_up(1.5, 3.0, 0.5), endf, ref, n_boot=50, seed=1, log=quiet)
    check("made-up model faster for vibration and slow for turning: P3b false, P2 false, turning 'keeps much more', not reading A",
          res["predictions"]["P3b_model_is_no_faster_than_exact_for_vibration"] == "false" and not res["predictions"]["P2_turning_gap_at_or_below_half_within_0.5_ps_for_both"]
          and res["predictions"]["turning_late_gap_model_against_exact"].startswith("the model keeps much more") and not res["predictions"]["reading"].startswith("A"))
    # must stop: arms mixed up (the gap at step 0 is not the displacement of the arm), or exact and model from different states
    mixed = made_up(40.0, 0.10, 0.5)[:, [0, 2, 1]]
    for label, a_, b_ in (("arms swapped in one runner", mixed, made_up(40.0, 0.10, 0.5)), ("all arms untouched in one runner", np.repeat(base, 3, 1), made_up(40.0, 0.10, 0.5))):
        try:
            analyse(start_run, B, 64, a_, b_, endf, ref, n_boot=0, seed=1, log=quiet)
            check(f"analyse stops: {label}", False)
        except AssertionError:
            check(f"analyse stops: {label}", True)
    # must show nothing: identical twins give a gap of exactly zero in every property
    same = np.repeat(base, 3, 1)
    g = by_run(nine(same[:, 1], 64) - nine(same[:, 0], 64), start_run, B)
    check("identical twins: the gap of every property is exactly zero", np.abs(g).max() == 0)
    x = np.arange(5.0)[:, None]; sr = np.array([0, 0, 1, 1, 1])
    check("mean over the starts of each run", np.allclose(by_run(x, sr, 2)[:, 0], [0.5, 3.0]))
    check("half_time: first block at or below half; a sign change counts; none gives None",
          half_time(np.array([4.0, 3.0, 2.0, 1.0]), 1) == 2 * STRIDE_FS / 1000 and half_time(np.array([4.0, -1.0]), 1) == STRIDE_FS / 1000
          and half_time(np.array([4.0, 3.9, 3.8, 3.7]), 2) is None and half_time(np.array([-4.0, -4.0, -1.0, -1.0]), 2) == (2 + 0.5) * STRIDE_FS / 1000)
    check("against: two standard errors of margin", against(1.0, 0.4, 2.0) == "below" and against(1.0, 0.6, 2.0) == "unclear" and against(3.0, 0.4, 2.0) == "above"
          and against(float("nan"), 0.1, 2.0) == "unclear")
    # 9. the small-displacement prediction from natural fluctuations: three properties that each forget at a known rate
    Bn, Tn = 20, 6000
    rate = np.array([0.9, 0.6, 0.3])
    Z = np.zeros((Bn, Tn, 7))
    z = rng.standard_normal((Bn, 3))
    for k in range(Tn):
        z = z * rate + rng.standard_normal((Bn, 3)) * np.sqrt(1 - rate ** 2)
        Z[:, k, :3] = 300.0 + 30.0 * z
    Z[..., 3:] = 300.0 + rng.standard_normal((Bn, Tn, 4))
    lr = linear_response(Z, 64, ["vib_hot", "rot_cold"], 12, n_boot=20)
    mv_, _ = lr["vib_hot"]
    truth = kv * rate[2] ** np.arange(13)
    check("small-displacement prediction: a kinetic temperature that forgets at a known rate returns at that rate",
          np.abs(mv_[:, NAMES9.index("vib_K")] - truth).max() < 0.05 * kv and abs(mv_[0, NAMES9.index("vib_K")] - kv) < 1e-9
          and abs(lr["rot_cold"][0][0, NAMES9.index("rot_K")] - kr) < 1e-9, f"{np.round(mv_[:4, NAMES9.index('vib_K')], 2)} against {np.round(truth[:4], 2)}")
    # 10. the 0 K control of exact dynamics. Rounding that grows through chaos passes; a copy that is not the untouched
    # state, a difference that appears early, a blow-up late, and a gap that is not finite all fail.
    steps = np.arange(63)
    as_measured = 1e-13 * np.exp(np.log(6.64e-6 / 1e-13) * steps / 62)        # 1e-13 at step 0 to 6.64e-6 at step 62 (the run of 26 Dec)
    zc = zero_control(as_measured)
    check("0 K control: rounding that grows to 6.6e-6 K after 62 steps passes (it is 1e-8 or less after 16)",
          zc[0] and zc[1] < 1e-8 and abs(zc[2] - 6.64e-6) < 1e-9 and zc[3] == 16, f"early {zc[1]:.1e}, whole {zc[2]:.1e}")
    wrong_copy = np.full(63, 3e-3); wrong_copy[0] = 0.0                        # e.g. a copy passed through with a small real change
    early_fault = as_measured.copy(); early_fault[5:] = np.maximum(early_fault[5:], 2e-6)
    late_blow_up = as_measured.copy(); late_blow_up[60:] = 2e-3
    not_finite = as_measured.copy(); not_finite[30] = np.nan
    check("0 K control fails: a copy that differs from step 1, a difference above the limit within 16 steps, a gap above the ceiling late, a gap that is not finite",
          not zero_control(wrong_copy)[0] and not zero_control(early_fault)[0] and not zero_control(late_blow_up)[0] and not zero_control(not_finite)[0])
    check("0 K control: a run shorter than 16 steps is tested over all its steps",
          zero_control(np.array([0.0, 1e-12, 1e-11]))[3] == 2 and zero_control(np.array([0.0, 1e-12, 1e-11]))[0] and not zero_control(np.array([0.0, 1e-12, 5e-6]))[0])
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["make", "exact", "model", "analyse"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--states", help="make: stem of the saved exact states (<stem>_states_q.npy and _states_p.npy)")
    ap.add_argument("--exact_feat", help="make, exact: the properties file of the saved exact runs (exact_features.npz)")
    ap.add_argument("--rollout", help="make: the saved model rollout with every step (its last states are the rollout_end set)")
    ap.add_argument("--start_steps", default="2500,6250,10000", help="make: steps of the saved exact runs used as starts (40, 100 and 160 ps)")
    ap.add_argument("--expect_end_step", type=int, default=6250, help="make: the last step the saved rollout must have reached (100 ps)")
    ap.add_argument("--starts", help="exact, model, analyse: the file written by make")
    ap.add_argument("--n_steps", type=int, default=0, help="16 fs steps followed from every start; 0 = 625 for make (10 ps), the starts file's value otherwise")
    ap.add_argument("--end_steps", type=int, default=1875, help="exact: steps followed from the rollout end states (30 ps)")
    ap.add_argument("--control_steps", type=int, default=62, help="steps of the 0 K control copies (1 ps)")
    ap.add_argument("--control_starts", type=int, default=6, help="exact: number of starts that get a 0 K control copy")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--model", help="model: the exported model (model.pt)")
    ap.add_argument("--config", help="model: its training config (for the masses)")
    ap.add_argument("--check_rollout", help="model: the saved rollout whose first steps this loop must repeat")
    ap.add_argument("--check_steps", type=int, default=16)
    ap.add_argument("--check_only", action="store_true", help="model: stop after repeating the first steps of the saved rollout")
    ap.add_argument("--batch", type=int, default=28, help="model: systems stepped together (the saved rollout stepped 28)")
    ap.add_argument("--allow_cpu", action="store_true")
    ap.add_argument("--trial", action="store_true", help="exact, model: two starts and a few steps, to see that every part works")
    ap.add_argument("--allow_trial", action="store_true", help="analyse: accept trial files (to see that the analysis runs; its numbers mean nothing)")
    ap.add_argument("--exact", help="analyse: the file written by exact")
    ap.add_argument("--model_file", help="analyse: the file written by model")
    ap.add_argument("--out")
    ap.add_argument("--tested_on", default="", help="analyse: one line saying which runs and model the files hold; copied into the result")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    assert args.mode, "give a mode, or --selftest"
    if args.mode == "make" and not args.n_steps:
        args.n_steps = 625
    sys.exit({"make": mode_make, "exact": mode_exact, "model": mode_model, "analyse": mode_analyse}[args.mode](args))


if __name__ == "__main__":
    main()
