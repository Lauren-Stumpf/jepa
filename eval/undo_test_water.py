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
  vib_hot     temperature of bond vibration + 20 K; whole-molecule movement and turning pay for it
              (one common factor on both). Energy inside each molecule rises by 30 K (1.5 x 20).
              Followed property: intra_energy_K (kinetic energy of vibration plus bond and angle
              energy, per molecule, in kelvin). Inside a molecule, kinetic and bond energy swap
              within one vibration, so the temperature of vibration alone would halve in 16 fs
              without any energy leaving the molecule; the energy inside the molecule does not.
  rot_cold    temperature of turning - 10 K; whole-molecule movement pays (vibration untouched).
              Followed property: rot_K.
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
        "vib_hot": ("vib", 20.0, ("trans", "rot")),
        "rot_cold": ("rot", -10.0, ("trans",)),
        "zero_copy": ("vib", 0.0, ("trans", "rot"))}
RUN_ARMS = ["untouched", "vib_hot", "rot_cold"]          # followed for the whole run; zero_copy only for the control
NAMES9 = NAMES + ["all_atoms_K", "intra_energy_K"]
PRIMARY = {"vib_hot": "intra_energy_K", "rot_cold": "rot_K", "rollout_end": "intra_energy_K"}
BLOCK = {"vib_hot": 16, "rot_cold": 1, "rollout_end": 16}   # steps averaged before reading the time to halve
WINDOWS_PS = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 30.0)]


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
    assert float(r["stride_fs"]) == 16.0 and bool(r["conserve_energy"]) and float(r["langevin_fs"]) == 0.0, \
        "the rollout file is not a 16 fs rollout with the energy correction and no thermostat"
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
    check("vib_hot: vibration + 20 K, energy inside molecules + 30 K, at every start",
          np.abs(gap0[:, a_v, i9["vib_K"]] - 20.0).max() < 1e-6 and np.abs(gap0[:, a_v, i9["intra_energy_K"]] - 30.0).max() < 1e-6,
          f"vibration {gap0[:, a_v, i9['vib_K']].mean():+.6f}, inside molecules {gap0[:, a_v, i9['intra_energy_K']].mean():+.6f}, "
          f"movement {gap0[:, a_v, i9['trans_K']].mean():+.3f}, turning {gap0[:, a_v, i9['rot_K']].mean():+.3f} K")
    check("rot_cold: turning - 10 K, vibration unchanged, at every start",
          np.abs(gap0[:, a_r, i9["rot_K"]] + 10.0).max() < 1e-6 and np.abs(gap0[:, a_r, i9["vib_K"]]).max() < 1e-6,
          f"turning {gap0[:, a_r, i9['rot_K']].mean():+.6f}, movement {gap0[:, a_r, i9['trans_K']].mean():+.3f}, "
          f"vibration {gap0[:, a_r, i9['vib_K']].mean():+.2e} K")
    check("zero_copy: no property differs from the untouched state", np.abs(gap0[:, a_z]).max() < 1e-9,
          f"largest difference {np.abs(gap0[:, a_z]).max():.2e}")
    steps_saved = [int(k) for k in r["saved_steps"]]
    end_step = max(steps_saved)
    end_q = np.array(r["q"][steps_saved.index(end_step)])
    end_p = np.array(r["p"][steps_saved.index(end_step)])
    check(f"every rollout reached step {end_step}", np.isfinite(end_q).all() and np.isfinite(end_p).all())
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
                        exact_feat=args.exact_feat, rollout=args.rollout, checks_pass=ok)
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
    with Pool(min(args.workers, len(jobs)), initializer=_init) as pool:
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
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)

    n_mol = N // 3
    check("every property is finite at every step", np.isfinite(feat).all() and np.isfinite(feat_zero).all() and np.isfinite(feat_end).all())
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
    kz = min(n_zero, n)
    dz = np.abs(feat_zero[:, :kz + 1] - feat[:C, 0, :kz + 1]).max() if C else 0.0
    check(f"control, a copy displaced by 0 K stays on the untouched run for {kz} steps", dz < 1e-6, f"largest gap of any property {dz:.2e} (limit 1e-6)")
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
        assert str(r["model"]).split("/")[-3:] == args.model.split("/")[-3:] or args.trial, \
            f"the saved rollout was made with {r['model']}, not with {args.model}"
        steps_saved = [int(k) for k in r["saved_steps"]]
        kc = args.check_steps
        assert all(k in steps_saved for k in range(kc + 1)), "the saved rollout does not hold its first steps"
        first = [steps_saved.index(k) for k in range(kc + 1)]
        rq = np.array(r["q"][first]); rp = np.array(r["p"][first])    # each read once
        Bc = rq.shape[1]
        t0 = time.time()
        _, Ec, _, _, _, _, _, st = model_rollout(step, pot, bad, rq[0], rp[0], masses, cell, kc, keep_states=True)
        dq = np.abs(st[0] - rq) / np.maximum(np.abs(rq), 1.0)         # relative to the coordinate, or absolute below 1 A (as check_onestep)
        dp = np.abs(st[1] - rp) / np.sqrt((rp ** 2).mean())
        check("this loop repeats step 1 of the saved rollout", dq[1].max() <= 1e-5 and dp[1].max() <= 1e-5,
              f"largest difference: position {dq[1].max():.2e}, momentum {dp[1].max():.2e} of the momentum spread (limits 1e-5); "
              f"at step {kc}: {dq[kc].max():.2e}, {dp[kc].max():.2e} (reported: rounding grows through chaos); {Bc} runs, {time.time() - t0:.0f} s")
        dE = np.abs(Ec - Ec[:, :1]).max() / (len(numbers) // 3) * 1e3
        check("the energy correction keeps the total energy", dE < 1e-6, f"largest change {dE:.2e} meV per molecule")
        if args.check_only:
            print("check only: stopping here")
            return 0 if ok else 1
        if args.trial:
            S, n, n_zero = min(S, 2), 4, 3
        feat = np.full((S, len(RUN_ARMS), n + 1, len(NAMES)), np.nan)
        stopped = np.full((S, len(RUN_ARMS)), -1)
        reasons = np.full((S, len(RUN_ARMS)), "", dtype=object)
        last_q = np.full((S, len(RUN_ARMS)) + q0.shape[1:], np.nan); last_p = np.full_like(last_q, np.nan)
        e_drift = np.zeros((S, len(RUN_ARMS)))
        not_rescaled = 0
        t0 = time.time()
        for lo in range(0, S, args.batch):             # a batch is the starts of one step (one per run), as the saved rollout's batch
            sel = np.arange(lo, min(lo + args.batch, S))
            for a, name in enumerate(RUN_ARMS):
                f, E, st_at, why, nr, ql, pl, _ = model_rollout(step, pot, bad, q0[sel], p0[sel, arms.index(name)], masses, cell, n)
                feat[sel, a], stopped[sel, a], last_q[sel, a], last_p[sel, a] = f, st_at, ql, pl
                reasons[sel, a] = why
                e_drift[sel, a] = np.nanmax(np.abs(E - E[:, :1]), axis=1)
                not_rescaled += nr
                print(f"starts {lo} to {sel[-1]}, arm {name}: {int((st_at < 0).sum())} of {len(sel)} reached step {n}, {time.time() - t0:.0f} s", flush=True)
        C = min(args.batch, S)
        fz, _, _, _, _, _, _, _ = model_rollout(step, pot, bad, q0[:C], p0[:C, arms.index("zero_copy")], masses, cell, n_zero)
        # must show nothing. The limit is 1,000 times below the displacements; rounding that differs between calls on the
        # graphics card grows through chaos, so the gap is not exactly zero and is read over the first 16 steps only
        kz = min(16, n_zero, n)
        gapz = lambda k: float(np.nanmax(np.abs(fz[:, :k + 1] - feat[:C, 0, :k + 1])))   # noqa: E731
        check(f"control, a copy displaced by 0 K stays on the untouched run for {kz} steps", gapz(kz) < 1e-2, f"largest gap of any property {gapz(kz):.2e} K (limit 1e-2)")
        print(f"reported: the same gap over 4 steps {gapz(min(4, kz)):.2e}, over {min(n_zero, n)} steps {gapz(min(n_zero, n)):.2e}")
        check("no run stopped at an unphysical step", (stopped < 0).all(), f"{int((stopped >= 0).sum())} of {stopped.size} stopped")
        check("every property is finite at every step of the runs that did not stop", np.isfinite(feat[stopped < 0]).all())
        check("the energy correction keeps the total energy in every run", e_drift.max() / (len(numbers) // 3) * 1e3 < 1e-6,
              f"largest change {e_drift.max() / (len(numbers) // 3) * 1e3:.2e} meV per molecule; {not_rescaled} steps could not be rescaled")
    finally:
        calc.close()
    np.savez_compressed(args.out, feat=feat, feat_zero=fz, names=np.array(NAMES), run_arms=np.array(RUN_ARMS), stopped_at=stopped,
                        reasons=reasons.astype(str), last_q=last_q, last_p=last_p, not_rescaled=not_rescaled, n_steps=n,
                        control_steps=n_zero, starts=args.starts, model=args.model, config=args.config, trial=bool(args.trial), checks_pass=ok)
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
    mean is at or below half of the gap at step 0 (a block that has changed sign counts), or None if no block is."""
    nb = len(curve) // w
    bm = curve[:nb * w].reshape(nb, w).mean(1) / curve[0]
    hit = np.where(bm <= 0.5)[0]
    return None if len(hit) == 0 else float((hit[0] * w + (w - 1) / 2) * STRIDE_FS / 1000)


def summarise(per_run, prop, w, n_boot, rng):
    """per_run [B, T, 9]: gap of every property, run by run. The curve, the time to halve of `prop`, windows."""
    B, T, _ = per_run.shape
    i = NAMES9.index(prop)
    mean = per_run.mean(0)
    se = per_run.std(0, ddof=1) / np.sqrt(B)
    ht = half_time(mean[:, i], w)
    boot = []
    for _ in range(n_boot):
        pick = rng.integers(0, B, B)
        h = half_time(per_run[pick, :, i].mean(0), w)
        boot.append(np.inf if h is None else h)
    boot = np.array(boot)
    # no interpolation between resamples: "not reached" is kept as infinity
    lo, hi = (np.percentile(boot, 2.5, method="lower"), np.percentile(boot, 97.5, method="higher")) if n_boot else (np.nan, np.nan)
    t_ps = np.arange(T) * STRIDE_FS / 1000
    windows = []
    for a, b in WINDOWS_PS:
        m = (t_ps >= a) & (t_ps < b)
        if m.sum() and t_ps[-1] >= b - STRIDE_FS / 1000 - 1e-9:
            v = per_run[:, m].mean(1)                                 # [B, 9]
            windows.append({"from_ps": a, "to_ps": b, "mean": v.mean(0).tolist(), "standard_error": (v.std(0, ddof=1) / np.sqrt(B)).tolist()})
    nb = T // w
    blocks = per_run[:, :nb * w, i].reshape(B, nb, w).mean(2)          # [B, nb]: the followed property, block means, run by run
    fin = lambda x: None if not np.isfinite(x) else float(x)          # noqa: E731
    return {"property": prop, "block_steps": w, "start": float(mean[0, i]), "start_standard_error": float(se[0, i]),
            "half_time_ps": ht, "half_time_95_low_ps": fin(lo), "half_time_95_high_ps": fin(hi),
            "share_of_resamples_reaching_half": float(np.isfinite(boot).mean()) if n_boot else None,
            "run_length_ps": float(t_ps[-1]), "windows": windows, "mean": mean.tolist(), "standard_error": se.tolist(),
            "block_time_ps": ((np.arange(nb) * w + (w - 1) / 2) * STRIDE_FS / 1000).tolist(),
            "block_mean": blocks.mean(0).tolist(), "block_standard_error": (blocks.std(0, ddof=1) / np.sqrt(B)).tolist(),
            "block_per_run": blocks.tolist()}


def window_mean(summary, a, b, prop):
    for w in summary["windows"]:
        if w["from_ps"] == a and w["to_ps"] == b:
            i = NAMES9.index(prop)
            return w["mean"][i], w["standard_error"][i]
    return None, None


def analyse(start_run, B, n_mol, exact_feat, model_feat, end_feat, ref_mean, n_boot=1000, seed=0, log=print):
    """exact_feat, model_feat [S, 3, T, 7] (arms in the order of RUN_ARMS); end_feat [B, T_end, 7]; ref_mean [B, 7]."""
    rng = np.random.default_rng(seed)
    res = {"names": NAMES9, "arms": {k: ARMS[k] for k in RUN_ARMS[1:]}, "followed_property": PRIMARY, "stride_fs": STRIDE_FS,
           "starts": int(len(start_run)), "runs": int(B), "exact": {}, "model": {}}
    for runner, feat in (("exact", exact_feat), ("model", model_feat)):
        f9 = nine(feat, n_mol)
        for a, name in enumerate(RUN_ARMS):
            if name == "untouched":
                continue
            gap = by_run(f9[:, a] - f9[:, 0], start_run, B)           # [B, T, 9]
            assert np.isfinite(gap).all(), f"{runner} {name}: a gap is not finite (a run stopped, or a run has no start)"
            res[runner][name] = summarise(gap, PRIMARY[name], BLOCK[name], n_boot, rng)
    excess = nine(end_feat, n_mol) - nine(ref_mean, n_mol)[:, None]
    res["exact"]["rollout_end"] = summarise(excess, PRIMARY["rollout_end"], BLOCK["rollout_end"], n_boot, rng)
    # reported: the untouched exact runs against the long-run mean of their run (should be near zero: checks ref_mean)
    floor = by_run(nine(exact_feat[:, 0], n_mol) - nine(ref_mean, n_mol)[start_run][:, None], start_run, B)
    res["exact"]["untouched_minus_long_run_mean"] = summarise(floor, "intra_energy_K", 16, 0, rng)

    # the card's predictions
    ex, mo = res["exact"], res["model"]
    r_ex, r_mo = ex["rot_cold"]["half_time_ps"], mo["rot_cold"]["half_time_ps"]
    v_ex, v_mo = ex["vib_hot"]["half_time_ps"], mo["vib_hot"]["half_time_ps"]
    p2 = r_ex is not None and r_ex <= 0.5 and r_mo is not None and r_mo <= 0.5
    p3a = v_ex is None and ex["vib_hot"]["run_length_ps"] >= 9.9
    model_faster = v_mo is not None and (v_ex is None or v_mo < v_ex / 2)
    p3b = not model_faster
    e = ex["rollout_end"]
    at10, at10_se = window_mean_at(e, 9.5, 10.5)
    p4 = at10 is not None and at10 > 0.5 * e["start"]
    exact_speed = "fast" if (v_ex is not None and v_ex <= 2.0) else ("slow" if v_ex is None else "intermediate")
    if v_ex is None and v_mo is None:
        model_against_exact = "neither halves the gap within the run"
    elif model_faster:
        model_against_exact = "the model is faster than exact dynamics"
    elif v_mo is None or v_mo > 2 * v_ex:
        model_against_exact = "the model is slower than exact dynamics"
    else:
        model_against_exact = "the model is as fast as exact dynamics (within a factor of 2)"
    if exact_speed == "slow" and not model_faster:
        reading = "A: exact dynamics is slow to take the energy back and the model is no faster: a slow leak piles up"
    elif exact_speed == "fast" and (v_mo is None or v_mo > 2 * v_ex):
        reading = "B: exact dynamics takes the energy back quickly and the model does not: the model lacks the return path"
    elif exact_speed == "fast":
        reading = "C: exact dynamics and the model both take the energy back quickly: slow return does not explain the pile-up"
    else:
        reading = "D: none of the three readings written in advance (see the curves)"
    res["predictions"] = {
        "P2_turning_gap_halves_within_0.5_ps_for_both": bool(p2),
        "P3a_exact_has_not_halved_vibration_gap_within_10_ps": bool(p3a),
        "P3b_model_is_no_faster_than_exact_for_vibration": bool(p3b),
        "P4_rollout_end_excess_still_above_half_at_10_ps": bool(p4),
        "rollout_end_excess_at_10_ps": at10, "rollout_end_excess_at_10_ps_standard_error": at10_se,
        "vibration_exact_speed": exact_speed, "vibration_model_against_exact": model_against_exact, "reading": reading}
    fmt = lambda h: "not within the run" if h is None else f"{h:.3f} ps"   # noqa: E731
    for runner in ("exact", "model"):
        for name in RUN_ARMS[1:]:
            d = res[runner][name]
            log(f"{runner:6s} {name:9s} {d['property']:15s} start {d['start']:+8.3f} K   time to halve {fmt(d['half_time_ps'])} "
                f"(95% {fmt(d['half_time_95_low_ps'])} to {fmt(d['half_time_95_high_ps'])})")
            for w in d["windows"]:
                i = NAMES9.index(d["property"])
                log(f"          {w['from_ps']:5.2f} to {w['to_ps']:5.2f} ps: {w['mean'][i]:+8.3f} (standard error {w['standard_error'][i]:.3f})")
    log(f"exact  rollout_end intra_energy_K start {e['start']:+8.3f} K (standard error {e['start_standard_error']:.3f})   time to halve {fmt(e['half_time_ps'])} "
        f"(95% {fmt(e['half_time_95_low_ps'])} to {fmt(e['half_time_95_high_ps'])})")
    for w in e["windows"]:
        i = NAMES9.index("intra_energy_K")
        log(f"          {w['from_ps']:5.2f} to {w['to_ps']:5.2f} ps: {w['mean'][i]:+8.3f} (standard error {w['standard_error'][i]:.3f})")
    for k, v in res["predictions"].items():
        log(f"{k}: {v}")
    return res


def window_mean_at(summary, a_ps, b_ps):
    """Mean and standard error over runs of the followed property between a_ps and b_ps, from the per-step curve
    of means (standard error from the block means run by run is not available here, so the per-step standard
    errors are combined as if the steps of a run moved together: an upper bound)."""
    i = NAMES9.index(summary["property"])
    mean = np.array(summary["mean"])[:, i]; se = np.array(summary["standard_error"])[:, i]
    t = np.arange(len(mean)) * STRIDE_FS / 1000
    m = (t >= a_ps) & (t < b_ps)
    if not m.any() or t[-1] < b_ps - STRIDE_FS / 1000 - 1e-9:
        return None, None
    return float(mean[m].mean()), float(se[m].mean())


def mode_analyse(args):
    assert args.starts and args.exact and args.model_file and args.out, "analyse needs --starts, --exact, --model_file and --out"
    s = np.load(args.starts, allow_pickle=True)
    e = np.load(args.exact, allow_pickle=True)
    m = np.load(args.model_file, allow_pickle=True)
    for name, f in (("starts", s), ("exact", e), ("model", m)):
        assert bool(f["checks_pass"]), f"the {name} file was written with a failed check"
    assert not bool(e["trial"]) and not bool(m["trial"]), "a trial file is not analysed"
    assert [str(a) for a in e["run_arms"]] == RUN_ARMS and [str(a) for a in m["run_arms"]] == RUN_ARMS
    assert e["feat"].shape == m["feat"].shape, "exact and model runs do not have the same starts and length"
    assert (m["stopped_at"] < 0).all(), "a model run stopped at an unphysical step"
    B = len(s["runs"])
    res = analyse(s["start_run"], B, int(s["n_mol"]), e["feat"], m["feat"], e["feat_end"], s["ref_mean"], args.n_boot, args.seed)
    res["tested_on"] = args.tested_on
    res["files"] = {"starts": args.starts, "exact": args.exact, "model": args.model_file}
    res["start_steps"] = sorted(set(int(x) for x in s["start_step"]))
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

    # 8. the comparison, on made-up runs with known times to halve
    B, per, T = 28, 3, 626
    S = B * per
    start_run = np.tile(np.arange(B), per)
    t = np.arange(T) * STRIDE_FS / 1000
    base = 300.0 + rng.standard_normal((S, 1, T, 7))                   # the untouched run, shared by its displaced copies

    def made_up(tau_vib, tau_rot, noise):
        feat = np.repeat(base, 3, 1).copy()
        iv, ir, it_ = NAMES.index("vib_K"), NAMES.index("rot_K"), NAMES.index("trans_K")
        feat[:, 1, :, iv] += 20.0 * np.exp(-t / tau_vib)                # intra_energy_K = 1.5 vib + stretch + bend: + 30 at step 0
        feat[:, 2, :, ir] += -10.0 * np.exp(-t / tau_rot)
        feat[:, 2, :, it_] += 10.0 * np.exp(-t / tau_rot)
        feat[:, 1:] += noise * rng.standard_normal((S, 2, T, 7)) * (t > 0)[None, None, :, None]   # no noise at step 0: the twins start together
        return feat
    ref = np.full((B, 7), 300.0)
    endf = np.full((B, 1876, 7), 300.0); te = np.arange(1876) * STRIDE_FS / 1000
    endf[:, :, NAMES.index("vib_K")] += 60.0 * np.exp(-te / 40.0)[None]
    res = analyse(start_run, B, 64, made_up(40.0, 0.10, 0.5), made_up(40.0, 0.10, 0.5), endf, ref, n_boot=200, seed=1, log=lambda *a: None)
    ex, mo, pr_ = res["exact"], res["model"], res["predictions"]
    check("made-up slow vibration (40 ps): not halved within 10 ps, start + 30 K",
          ex["vib_hot"]["half_time_ps"] is None and abs(ex["vib_hot"]["start"] - 30.0) < 1e-9, f"{ex['vib_hot']['half_time_ps']} {ex['vib_hot']['start']:.6f}")
    true_rot = 0.10 * np.log(2)
    check("made-up fast turning (0.10 ps): time to halve within one step of the true 0.069 ps",
          ex["rot_cold"]["half_time_ps"] is not None and abs(ex["rot_cold"]["half_time_ps"] - true_rot) <= 0.016 + 1e-9, f"{ex['rot_cold']['half_time_ps']}")
    check("made-up case A: P2, P3a, P3b, P4 true and reading A",
          pr_["P2_turning_gap_halves_within_0.5_ps_for_both"] and pr_["P3a_exact_has_not_halved_vibration_gap_within_10_ps"]
          and pr_["P3b_model_is_no_faster_than_exact_for_vibration"] and pr_["P4_rollout_end_excess_still_above_half_at_10_ps"]
          and pr_["reading"].startswith("A"), pr_["reading"])
    w, wse = window_mean(ex["vib_hot"], 5.0, 10.0, "intra_energy_K")
    by_hand = 30.0 * np.exp(-t[(t >= 5) & (t < 10)] / 40.0).mean()
    check("window mean of the gap, 5 to 10 ps, against the formula", abs(w - by_hand) < 4 * wse + 1e-9, f"{w:.3f} against {by_hand:.3f} (standard error {wse:.3f})")
    e10 = 90.0 * np.exp(-te[(te >= 9.5) & (te < 10.5)] / 40.0).mean()
    check("rollout end: excess at 10 ps against the formula", abs(pr_["rollout_end_excess_at_10_ps"] - e10) < 1e-9, f"{pr_['rollout_end_excess_at_10_ps']:.4f} against {e10:.4f}")
    # case B: exact fast (1 ps), model slow (40 ps)
    res = analyse(start_run, B, 64, made_up(1.0, 0.10, 0.5), made_up(40.0, 0.10, 0.5), endf, ref, n_boot=200, seed=1, log=lambda *a: None)
    hv = res["exact"]["vib_hot"]
    check("made-up vibration of 1 ps: time to halve within one block of the true 0.693 ps, inside its own 95% interval",
          hv["half_time_ps"] is not None and abs(hv["half_time_ps"] - np.log(2)) <= 0.256 and hv["half_time_95_low_ps"] <= hv["half_time_ps"] <= hv["half_time_95_high_ps"],
          f"{hv['half_time_ps']} ({hv['half_time_95_low_ps']} to {hv['half_time_95_high_ps']})")
    check("made-up case B: reading B, P3a false, P3b true", res["predictions"]["reading"].startswith("B") and not res["predictions"]["P3a_exact_has_not_halved_vibration_gap_within_10_ps"]
          and res["predictions"]["P3b_model_is_no_faster_than_exact_for_vibration"], res["predictions"]["reading"])
    # case C: both fast
    res = analyse(start_run, B, 64, made_up(1.0, 0.10, 0.5), made_up(1.2, 0.10, 0.5), endf, ref, n_boot=50, seed=1, log=lambda *a: None)
    check("made-up case C: reading C", res["predictions"]["reading"].startswith("C"), res["predictions"]["reading"])
    # model faster than exact: P3b false; slow turning in the model: P2 false
    res = analyse(start_run, B, 64, made_up(40.0, 0.10, 0.5), made_up(1.0, 3.0, 0.5), endf, ref, n_boot=50, seed=1, log=lambda *a: None)
    check("made-up model faster for vibration and slow for turning: P3b false, P2 false",
          not res["predictions"]["P3b_model_is_no_faster_than_exact_for_vibration"] and not res["predictions"]["P2_turning_gap_halves_within_0.5_ps_for_both"])
    # must show nothing: identical twins give a gap of exactly zero in every property
    same = np.repeat(base, 3, 1)
    g = by_run(nine(same[:, 1], 64) - nine(same[:, 0], 64), start_run, B)
    check("identical twins: the gap of every property is exactly zero", np.abs(g).max() == 0)
    # by_run with unequal numbers of starts
    x = np.arange(5.0)[:, None]; sr = np.array([0, 0, 1, 1, 1])
    check("mean over the starts of each run", np.allclose(by_run(x, sr, 2)[:, 0], [0.5, 3.0]))
    check("half_time: first block at or below half; a sign change counts; none gives None",
          half_time(np.array([4.0, 3.0, 2.0, 1.0]), 1) == 2 * STRIDE_FS / 1000 and half_time(np.array([4.0, -1.0]), 1) == STRIDE_FS / 1000
          and half_time(np.array([4.0, 3.9, 3.8, 3.7]), 2) is None and half_time(np.array([-4.0, -4.0, -1.0, -1.0]), 2) == (2 + 0.5) * STRIDE_FS / 1000)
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
