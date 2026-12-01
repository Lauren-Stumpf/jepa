"""
R04: how does error build up when the organic FlashMD model is fed its own output? The design of
R01 and R02 (eval/rollout_error_water.py), for isolated organic molecules of different sizes, and
for two kinds of start: molecules the model was trained on, and molecules it never saw.
See experiments/R04/card.md.

Notation: G is 8 fs of exact dynamics: velocity Verlet, 0.25 fs, with PET-MAD 1.0.0, the potential
that made the data (eval/petmad_worker.py, run as separate processes in the FlashMD environment).
F is one step of the model (eval/eval_onestep._metatrain_one_step, the function of every one-step
evaluation; no corrections). A start is a stored frame advanced by 50 fs of exact dynamics, so
that for training molecules it is not a frame the model was trained on (the same is done for test
molecules, so that the two groups differ only in whether the molecule was in the training set).
The exact dynamics uses ASE's standard masses, with which the data were made; the masses of the
training config are used only where training used them (the scaling of the model's targets).

Curves, all from the same start and all compared with the truth at the same step:
  truth      x[k+1] = G(x[k])
  model      m[k+1] = F(m[k])
  one        o[1] = F(x0), then o[k+1] = G(o[k])            the model's first mistake only
  half       h[1] = x[1] + (F(x0) - x[1]) / 2, then exact   the same mistake at half its size
  flip       c[k+1] = G(c[k]) + s (F(c[k]) - G(c[k])), s = +1 or -1 at random: one sign for the
             whole molecule, new for every start, copy and step
  same-sign  the flip rule with s = +1 (the model rollout written another way; check 2)
  flip-half, same-sign-half     the two rules above with every mistake halved (same signs)
  random     r[k+1] = G(r[k]) + T(F(r[k]) - G(r[k])): every atom's mistake turned separately to a
             uniformly random direction of the same length (the same turn for an atom's position
             mistake and momentum mistake)

Window, reading step, error measures and the three numbers are defined as in
eval/rollout_error_water.py, per group of starts ("train molecules", "test molecules") and per
element (H, C, N, O). Uncertainty: resampling of molecules.

Checks (PASS or FAIL; results are written either way):
  1. G reproduces the data: one exact step from each stored frame matches the stored frame 8 fs
     later: root mean square position difference at most 1e-5 A and momentum difference at most
     1e-4 of the momentum size, for every start;
  2. "same-sign" stays on the model rollout inside the window (distance at most 1% of the model's
     own error at that step);
  3. the first step of "flip" has the model's error size (mean squared errors within 1e-3);
  4. the first step of "random" has the model's error size, and a turned mistake is unrelated in
     direction to the original (mean cosine near 0).

  python eval/rollout_error_organic.py results/runs/flashmd_organic8_scratch/model.pt configs/flashmd_organic8_scratch.yaml \
      --out_dir results/eval/r04 --worker_python /storage3/lauren/code/flashmd/.venv/bin/python --worker_gpus 1,2,3,4,5,6,7
"""

import argparse
import csv
import io
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

STRIDE_FS = 8.0
RAW_PER_STEP = 32            # 8 fs / 0.25 fs
ELEMENTS = (1, 6, 7, 8)
NAMES = ("H", "C", "N", "O")


# ---------------------------------------------------------------- exact dynamics: worker processes
def _read_msg(f):
    head = f.read(8)
    if len(head) < 8:
        raise EOFError("a worker closed its pipe (it has probably stopped; see its log)")
    n = struct.unpack("<Q", head)[0]
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError("a worker closed its pipe in the middle of a message")
        buf += chunk
    with np.load(io.BytesIO(bytes(buf)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _write_msg(f, **arrays):
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    b = bio.getvalue()
    f.write(struct.pack("<Q", len(b)))
    f.write(b)
    f.flush()


class Exact:
    """A pool of worker processes that advance states by exact dynamics."""

    def __init__(self, python, gpus, per_gpu, log_dir, stub=False, chunk=4, timeout=3600.0):
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "petmad_worker.py")
        self.procs, self.logs, self.chunk, self.timeout = [], [], chunk, timeout
        # Workers are started ONE AT A TIME, each waited for until it has loaded its potential: building the PET-MAD
        # calculator rewrites files in a cache directory shared by all processes (~/.cache/pet-mad), so two workers
        # starting together can read a half-written file. Once loaded, a worker no longer reads those files.
        t0 = time.time()
        for j in range(per_gpu):
            for g in gpus:
                env = dict(os.environ)
                if g is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(g)
                log = open(os.path.join(log_dir, f"worker_{g}_{j}.log"), "w")
                cmd = [python, script] + (["--stub"] if stub else [])
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
                self.procs.append(proc); self.logs.append(log)
                assert "ready" in _read_msg(proc.stdout)
                print(f"worker {len(self.procs)} ready (graphics card {g}), {time.time() - t0:.0f} s", flush=True)
        self.seconds_per_call = float("nan")

    def __call__(self, states, n_raw=RAW_PER_STEP):
        """states: list of (start dict, q, p). Returns lists of q and p after n_raw steps of 0.25 fs (default: 8 fs)."""
        jobs = queue.Queue()
        for i in range(0, len(states), self.chunk):
            jobs.put(list(range(i, min(i + self.chunk, len(states)))))
        outq, outp, errors, spc = [None] * len(states), [None] * len(states), [], []
        oute = [float("nan")] * len(states)             # potential energy (eV) of each end state, kept in self.last_energies

        def run(proc):
            try:
                while True:
                    try:
                        idx = jobs.get_nowait()
                    except queue.Empty:
                        return
                    st = [states[i] for i in idx]
                    _write_msg(proc.stdin,
                               counts=np.array([len(s["numbers"]) for s, _, _ in st]),
                               numbers=np.concatenate([s["numbers"] for s, _, _ in st]),
                               masses=np.concatenate([s["masses"] for s, _, _ in st]),
                               cells=np.stack([s["cell"] for s, _, _ in st]),
                               positions=np.concatenate([q for _, q, _ in st]),
                               momenta=np.concatenate([p for _, _, p in st]),
                               n_steps=np.array([n_raw] * len(st)))
                    r = _read_msg(proc.stdout)
                    off = 0
                    for j, (i, (s, _, _)) in enumerate(zip(idx, st)):
                        n = len(s["numbers"])
                        outq[i], outp[i] = r["positions"][off:off + n], r["momenta"][off:off + n]
                        off += n
                        if "energies" in r:
                            oute[i] = float(r["energies"][j])
                    spc.append(float(r["seconds_per_force_call"]))
            except BaseException as e:          # noqa: BLE001  (reported in the main thread)
                errors.append(e)

        threads = [threading.Thread(target=run, args=(p,), daemon=True) for p in self.procs]
        for t in threads:
            t.start()
        deadline = time.time() + self.timeout
        for t in threads:
            t.join(max(0.0, deadline - time.time()))
        if any(t.is_alive() for t in threads):          # a worker is stuck: stop them all, so the pipes close and the run ends with an error
            for p in self.procs:
                p.kill()
            raise RuntimeError(f"exact dynamics did not finish within {self.timeout:.0f} s; workers stopped")
        if errors:
            raise RuntimeError(f"exact dynamics failed in {len(errors)} worker(s): {errors[0]!r}")
        assert all(x is not None for x in outq)
        if spc:
            self.seconds_per_call = float(np.mean(spc))
        self.last_energies = oute
        return outq, outp

    def close(self):
        for p in self.procs:
            try:
                p.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        for p in self.procs:
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                p.kill()
        for log in self.logs:
            log.close()


# ---------------------------------------------------------------- the model
def make_F(model_path, config, device):
    import ase
    import yaml
    from eval.eval_onestep import _metatrain_one_step, load_flashmd
    model = load_flashmd(model_path, STRIDE_FS, device)
    masses_z = {int(k): float(v) for k, v in yaml.safe_load(open(config))["architecture"]["training"]["masses"].items()}

    def F(states):
        outq, outp = [], []
        for s, q, p in states:
            a = ase.Atoms(numbers=s["numbers"], positions=q, cell=s["cell"], pbc=True)
            a.set_momenta(p, apply_constraint=False)
            q1, p1 = _metatrain_one_step(a, model, STRIDE_FS, device, True, False, masses_z)
            outq.append(np.asarray(q1, dtype=np.float64)); outp.append(np.asarray(p1, dtype=np.float64))
        return outq, outp
    return F, masses_z


# ---------------------------------------------------------------- the starts
def load_starts(args, masses_z, rng):
    """Stored frames to start from: for each chosen molecule, the frames at the given offsets inside its block of
    500 frames (different constant-energy runs). Returns a list of dicts."""
    import ase.io
    rows = [r for r in csv.DictReader(open(args.frames_csv)) if r["written"] == "1"]
    starts = []
    for split, path, n_mol in (("train", args.train_xyz, args.n_train_molecules), ("test", args.test_xyz, args.n_test_molecules)):
        groups = [r["group"] for r in rows if r["split"] == split]
        order = list(dict.fromkeys(groups))                    # molecules in file order
        first = {g: groups.index(g) for g in order}
        assert all(groups[first[g]:first[g] + 500] == [g] * 500 for g in order), "molecules are not blocks of 500 frames"
        chosen = order if n_mol >= len(order) else [order[i] for i in sorted(rng.choice(len(order), n_mol, replace=False))]
        want = {first[g] + o: g for g in chosen for o in args.offsets}
        last = max(want)
        for i, atoms in enumerate(ase.io.iread(path, index=":", format="extxyz")):
            if i > last:
                break
            if i not in want:
                continue
            assert atoms.get_chemical_formula() == next(r["formula"] for r in rows if r["split"] == split and r["group"] == want[i]), \
                f"frame {i} of {path} is not molecule {want[i]}: frames.csv and the file are not in the same order"
            numbers = atoms.numbers.copy()
            m = np.array([masses_z[int(z)] for z in numbers])
            sm = np.sqrt(m)[:, None]
            q, p = atoms.get_positions(), atoms.get_momenta()
            # the file stores mass-scaled targets (data/prepare_organic.py): undo, as eval/eval_onestep.py does
            fq = q + (atoms.arrays["future_positions"] - q) / sm
            fp = atoms.arrays["future_momenta"] * sm
            # "masses" are the masses of the exact dynamics. NaN tells the worker to use ASE's standard masses, with
            # which the data were made; the config masses (m) are used only to undo the scaling above, as in training.
            starts.append({"numbers": numbers, "masses": np.full(len(numbers), np.nan), "cell": atoms.cell.array.copy(), "stored_q": q, "stored_p": p,
                           "future_q": fq, "future_p": fp, "molecule": want[i], "split": split, "frame": i,
                           "formula": atoms.get_chemical_formula()})
    return starts


def random_rotation_matrices(n, rng):
    """As eval/rollout_error_water.random_rotation_matrices: n rotations drawn uniformly."""
    Q, Rr = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    Q = Q * np.sign(np.einsum("nii->ni", Rr))[:, None, :]
    Q[:, :, 0] *= np.sign(np.linalg.det(Q))[:, None]
    assert np.abs(np.einsum("nij,nkj->nik", Q, Q) - np.eye(3)).max() < 1e-10 and (np.linalg.det(Q) > 0).all()
    return Q


def el_sums(d2, numbers):
    """Sum of d2 (per-atom squared distance) over the atoms of each element. Returns (4,)."""
    return np.array([d2[numbers == z].sum() for z in ELEMENTS])


# ---------------------------------------------------------------- the summary of one group of starts
def summarise_group(E, Eq_scale, Ep_scale, counts, idx, mol_of, K, C, n_boot, rng, mis):
    """E: {curve: (q sums, p sums)} with arrays (K+1, copies, S, 4); scales (K+1, S, 4); counts (S, 4).
    idx: the starts of this group. All quantities are root mean squares over the atoms of an element pooled over
    the group's starts (and copies)."""
    mols = np.unique(mol_of[idx])
    by_mol = [idx[mol_of[idx] == m] for m in mols]
    picks = [np.concatenate([by_mol[j] for j in rng.integers(0, len(mols), len(mols))]) for _ in range(n_boot)]

    def rms(e, pk):                    # e: (K+1, copies, S, 4) -> (K+1, 4) mean squared error per atom
        with np.errstate(invalid="ignore", divide="ignore"):
            return e[:, :, pk].sum((1, 2)) / (e.shape[1] * counts[pk].sum(0))

    def scale(sc, pk):
        with np.errstate(invalid="ignore", divide="ignore"):
            return sc[:, pk].sum(1) / counts[pk].sum(0)

    def curve(e, sc):
        with np.errstate(invalid="ignore", divide="ignore"):
            val = np.sqrt(rms(e, idx) / scale(sc, idx))
            boot = np.stack([np.sqrt(rms(e, pk) / scale(sc, pk)) for pk in picks])
            return {"value": val, "low": np.nanpercentile(boot, 16, 0), "high": np.nanpercentile(boot, 84, 0), "absolute": np.sqrt(rms(e, idx))}
    Sq = {n: curve(e[0], Eq_scale) for n, e in E.items()}
    Sp = {n: curve(e[1], Ep_scale) for n, e in E.items()}
    present = counts[idx].sum(0) > 0                                    # elements this group has

    def ratio_steps(Sx, num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            return Sx[num]["absolute"][1:] / Sx[den]["absolute"][1:]    # (K, 4), steps 1..K

    two = np.stack([2 * ratio_steps(Sq, "half", "one"), 2 * ratio_steps(Sp, "half", "one")], 1)[:, :, present]   # (K, 2, elements present)
    inside = (np.abs(two - 1) <= 0.10).all((1, 2))
    window = int(K if inside.all() else np.argmin(inside))
    kw = max(window, 1)
    r_full = np.stack([ratio_steps(Sq, "model", "flip"), ratio_steps(Sp, "model", "flip")], 1)[:, :, present]
    r_half = np.stack([ratio_steps(Sq, "same-sign-half", "flip-half"), ratio_steps(Sp, "same-sign-half", "flip-half")], 1)[:, :, present]
    agree = (np.abs(r_full - r_half) <= 0.05).all((1, 2))[:kw]
    kr = int(kw if agree.all() else max(np.argmin(agree), 1))

    def build_up(which, k, num, den):
        Ei = 0 if which == "position" else 1
        Sx = Sq if which == "position" else Sp
        with np.errstate(invalid="ignore", divide="ignore"):
            val = Sx[num]["absolute"][k] / Sx[den]["absolute"][k]
            boot = np.stack([np.sqrt(rms(E[num][Ei], pk)[k] / rms(E[den][Ei], pk)[k]) for pk in picks])
        return [{"element": NAMES[j], "ratio": float(val[j]), "low": float(np.nanpercentile(boot[:, j], 16)),
                 "high": float(np.nanpercentile(boot[:, j], 84))} for j in range(4) if present[j]]

    lst = lambda a: [[float(v) for v in row] for row in a]  # noqa: E731
    ks = range(1, K + 1)
    pairs = {"model_over_flip": ("model", "flip"), "model_over_flip_with_every_mistake_halved": ("same-sign-half", "flip-half"),
             "model_over_random": ("model", "random"), "flip_over_random": ("flip", "random")}
    with np.errstate(invalid="ignore", divide="ignore"):
        mistake = {name: {"position_A": lst(np.sqrt(mq[:, idx].sum(1) / counts[idx].sum(0))),
                          "momentum": lst(np.sqrt(mp[:, idx].sum(1) / counts[idx].sum(0)))} for name, (mq, mp) in mis.items()}
    out = {
        "starts": int(len(idx)), "molecules": int(len(mols)), "atoms_by_element": {NAMES[j]: int(counts[idx, j].sum()) for j in range(4)},
        "window_steps": window, "window_fs": window * STRIDE_FS, "window_is_whole_rollout": bool(window >= K),
        "reading_step": kr, "reading_fs": kr * STRIDE_FS,
        "half_times_two_over_one": {"position": lst(2 * ratio_steps(Sq, "half", "one")), "momentum": lst(2 * ratio_steps(Sp, "half", "one"))},
        "true_distance_moved_A": lst(np.sqrt(scale(Eq_scale, idx))), "true_momentum_size": lst(np.sqrt(scale(Ep_scale, idx))),
        "position_error_share_of_distance_moved": {n: {k2: lst(v) for k2, v in d.items()} for n, d in Sq.items()},
        "momentum_error_share_of_momentum_size": {n: {k2: lst(v) for k2, v in d.items()} for n, d in Sp.items()},
        "one_step_error": {"position_share": lst(Sq["model"]["value"][1:2])[0], "position_A": lst(Sq["model"]["absolute"][1:2])[0],
                           "momentum_share": lst(Sp["model"]["value"][1:2])[0]},
        "error_at_reading_step": {"step": kr, "position_share": lst(Sq["model"]["value"][kr:kr + 1])[0],
                                  "position_A": lst(Sq["model"]["absolute"][kr:kr + 1])[0], "momentum_share": lst(Sp["model"]["value"][kr:kr + 1])[0]},
        "ratios_at_reading_step": {name: {w: build_up(w, kr, a, b) for w in ("position", "momentum")} for name, (a, b) in pairs.items()},
        "ratios_by_step": {name: {w: [build_up(w, k, a, b) for k in ks] for w in ("position", "momentum")} for name, (a, b) in pairs.items()},
        "mistake_size_by_step": mistake,
    }
    return out, Sq, Sp, kw


def no_nan(o):
    if isinstance(o, dict):
        return {k: no_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [no_nan(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("config")
    ap.add_argument("--train_xyz", default="data/organic8/train.xyz")
    ap.add_argument("--test_xyz", default="data/organic8/test.xyz")
    ap.add_argument("--frames_csv", default="data/organic8/frames.csv")
    ap.add_argument("--n_train_molecules", type=int, default=21)
    ap.add_argument("--n_test_molecules", type=int, default=21)
    ap.add_argument("--offsets", type=lambda s: [int(x) for x in s.split(",")], default=[0, 200, 400],
                    help="frames inside a molecule's block of 500 to start from (even = stored forward frames; 50 frames per run)")
    ap.add_argument("--advance_fs", type=float, default=50.0,
                    help="exact dynamics from the stored frame to the start. Training frames of a run are 100 fs apart (each with a "
                         "copy 8 fs later); from 50 fs, states 8 fs apart never fall on one (the nearest are 2 fs away)")
    ap.add_argument("--n_steps", type=int, default=24, help="8 fs steps per rollout (24 = 192 fs)")
    ap.add_argument("--n_signs", type=int, default=2, help="independent copies per start of the flip and random curves")
    ap.add_argument("--worker_python", default="/storage3/lauren/code/flashmd/.venv/bin/python")
    ap.add_argument("--worker_gpus", default="", help="comma-separated graphics cards for the exact-dynamics workers; empty = inherit")
    ap.add_argument("--workers_per_gpu", type=int, default=3)
    ap.add_argument("--stub_workers", action="store_true", help="tests only: workers use a made-up potential")
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rng_rot = np.random.default_rng([args.seed, 2])
    gpus = [int(g) for g in args.worker_gpus.split(",")] if args.worker_gpus else [None]
    exact = Exact(args.worker_python, gpus, args.workers_per_gpu, args.out_dir, stub=args.stub_workers)
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        F, masses_z = make_F(args.model, args.config, device)
        starts = load_starts(args, masses_z, np.random.default_rng([args.seed, 3]))
        S, K, C = len(starts), args.n_steps, args.n_signs
        mol_of = np.array([f"{s['split']}:{s['molecule']}" for s in starts])
        print(f"{S} starts: {sum(s['split'] == 'train' for s in starts)} on {len({m for m in mol_of if m.startswith('train')})} training molecules, "
              f"{sum(s['split'] == 'test' for s in starts)} on {len({m for m in mol_of if m.startswith('test')})} test molecules; "
              f"{K} steps of {STRIDE_FS} fs; {C} copies; {len(exact.procs)} exact-dynamics workers", flush=True)
        t0 = time.time()
        G = lambda rows, n=RAW_PER_STEP: exact([(starts[s], q, p) for s, q, p in rows], n)      # noqa: E731  rows: (start index, q, p); n: steps of 0.25 fs
        Fm = lambda rows: F([(starts[s], q, p) for s, q, p in rows])                  # noqa: E731
        every = list(range(S))

        # check 1: one exact step from each stored frame against the stored frame 8 fs later
        gq, gp = G([(s, starts[s]["stored_q"], starts[s]["stored_p"]) for s in every])
        rms = lambda d: float(np.sqrt((d ** 2).mean()))  # noqa: E731
        c1q = max(rms(gq[s] - starts[s]["future_q"]) for s in every)
        c1p = max(rms(gp[s] - starts[s]["future_p"]) / rms(starts[s]["future_p"]) for s in every)
        ok1 = bool(c1q <= 1e-5 and c1p <= 1e-4)
        print(f"check 1, one exact step against the stored frame 8 fs later: largest position difference {c1q:.2e} A (limit 1e-5), "
              f"largest momentum difference {c1p:.2e} of the momentum size (limit 1e-4): {'PASS' if ok1 else 'FAIL'}; "
              f"{exact.seconds_per_call * 1e3:.1f} ms per force call", flush=True)
        # the starts: stored frames advanced by exact dynamics
        n_adv = int(round(args.advance_fs / 0.25))
        assert abs(n_adv * 0.25 - args.advance_fs) < 1e-9, "--advance_fs must be a multiple of 0.25 fs"
        x0q, x0p = G([(s, starts[s]["stored_q"], starts[s]["stored_p"]) for s in every], n_adv) \
            if n_adv > 0 else ([starts[s]["stored_q"] for s in every], [starts[s]["stored_p"] for s in every])
        print(f"starts advanced by {args.advance_fs:g} fs, {time.time() - t0:.0f} s", flush=True)

        # chains: name -> (copies, per-row index of its start); trajectories as lists over rows of lists over steps
        chains = {"truth": 1, "model": 1, "one": 1, "half": 1, "same-sign": 1, "same-sign-half": 1, "flip": C, "flip-half": C, "random": C}
        row_start = {n: [s for _ in range(c) for s in every] for n, c in chains.items()}          # copy c of start s at index c*S + s
        Tq = {n: [[x0q[s]] for s in row_start[n]] for n in chains}
        Tp = {n: [[x0p[s]] for s in row_start[n]] for n in chains}
        signs = rng.choice([-1.0, 1.0], size=(K, C * S))
        lim = 5.0 / np.sqrt(signs.size)
        assert abs(signs.mean()) < lim and (K < 2 or abs((signs[1:] * signs[:-1]).mean()) < lim), "the random signs are not random"
        mis = {n: (np.zeros((K, S, 4)), np.zeros((K, S, 4))) for n in ("model_chain", "flip_chain", "random_chain")}
        cos_sum, cos_n = 0.0, 0

        def cur(n):
            return [(s, Tq[n][i][-1], Tp[n][i][-1]) for i, s in enumerate(row_start[n])]

        def push(n, qs, ps):
            for i in range(len(qs)):
                Tq[n][i].append(qs[i]); Tp[n][i].append(ps[i])

        for k in range(K):
            # exact steps for every chain that needs one, in one call; model steps likewise
            g_names = ["truth", "same-sign", "same-sign-half", "flip", "flip-half", "random"] + (["one", "half"] if k > 0 else [])
            f_names = ["model", "same-sign", "same-sign-half", "flip", "flip-half", "random"]
            g_rows = [r for n in g_names for r in cur(n)]
            f_rows = [r for n in f_names for r in cur(n)]
            gq, gp = G(g_rows)
            fq, fp = Fm(f_rows)

            def take(names, name, aq, ap):
                o = sum(len(row_start[n]) for n in names[:names.index(name)])
                return aq[o:o + len(row_start[name])], ap[o:o + len(row_start[name])]
            xq1, xp1 = take(g_names, "truth", gq, gp)
            mq1, mp1 = take(f_names, "model", fq, fp)
            push("truth", xq1, xp1); push("model", mq1, mp1)
            if k == 0:
                push("one", mq1, mp1)
                push("half", [xq1[s] + 0.5 * (mq1[s] - xq1[s]) for s in every], [xp1[s] + 0.5 * (mp1[s] - xp1[s]) for s in every])
            else:
                for n in ("one", "half"):
                    push(n, *take(g_names, n, gq, gp))
            for n, size in (("same-sign", 1.0), ("same-sign-half", 0.5), ("flip", 1.0), ("flip-half", 0.5), ("random", 1.0)):
                Gq, Gp = take(g_names, n, gq, gp)
                Fq, Fp = take(f_names, n, fq, fp)
                nq, npm = [], []
                for i, s in enumerate(row_start[n]):
                    eq, ep = Fq[i] - Gq[i], Fp[i] - Gp[i]
                    if n in ("same-sign", "flip", "random"):
                        key = {"same-sign": "model_chain", "flip": "flip_chain", "random": "random_chain"}[n]
                        mis[key][0][k, s] += el_sums((eq ** 2).sum(-1), starts[s]["numbers"]) / chains[n]
                        mis[key][1][k, s] += el_sums((ep ** 2).sum(-1), starts[s]["numbers"]) / chains[n]
                    if n.startswith("flip"):
                        sg = signs[k, i]                                     # the same sign for flip and flip-half
                        nq.append(Gq[i] + size * sg * eq); npm.append(Gp[i] + size * sg * ep)
                    elif n == "random":
                        rot = random_rotation_matrices(len(eq), rng_rot)
                        tq, tp = np.einsum("nij,nj->ni", rot, eq), np.einsum("nij,nj->ni", rot, ep)
                        cos_sum += float(((tq * eq).sum(-1) / np.maximum((eq ** 2).sum(-1), 1e-300)).sum()); cos_n += len(eq)
                        nq.append(Gq[i] + tq); npm.append(Gp[i] + tp)
                    else:
                        nq.append(Gq[i] + size * eq); npm.append(Gp[i] + size * ep)
                push(n, nq, npm)
            print(f"step {k + 1}/{K} done, {time.time() - t0:.0f} s, {exact.seconds_per_call * 1e3:.1f} ms per force call", flush=True)
    finally:
        exact.close()

    # saved first, before any summary, so that a failure below loses nothing
    counts = np.array([[int((s["numbers"] == z).sum()) for z in ELEMENTS] for s in starts])
    # trajectories, padded to the largest molecule: differences from the truth as float32, the truth as float64
    nmax = max(len(s["numbers"]) for s in starts)

    def pad(T, n, diff):
        a = np.full((K + 1, len(row_start[n]), nmax, 3), np.nan, dtype=np.float32 if diff else np.float64)
        for i, s in enumerate(row_start[n]):
            for k in range(K + 1):
                a[k, i, :len(starts[s]["numbers"])] = (T[n][i][k] - T["truth"][s][k]) if diff else T[n][i][k]
        return a
    arrays = {"truth_q": pad(Tq, "truth", False), "truth_p": pad(Tp, "truth", False)}
    for n in chains:
        if n != "truth":
            arrays[n.replace("-", "_") + "_dq"] = pad(Tq, n, True); arrays[n.replace("-", "_") + "_dp"] = pad(Tp, n, True)
    numbers_pad = np.zeros((S, nmax), dtype=np.int32)
    for s in every:
        numbers_pad[s, :len(starts[s]["numbers"])] = starts[s]["numbers"]
    np.savez_compressed(os.path.join(args.out_dir, "trajectories.npz"), numbers=numbers_pad, signs=signs, counts=counts,
                        split=np.array([s["split"] for s in starts]), molecule=np.array([s["molecule"] for s in starts]),
                        frame=np.array([s["frame"] for s in starts]), stride_fs=STRIDE_FS, **arrays)
    # sums over the atoms of each element of the squared distance from the truth: (K+1, copies, S, 4)
    E = {}
    for n, c in chains.items():
        if n == "truth":
            continue
        eq, ep = np.full((K + 1, c, S, 4), np.nan), np.full((K + 1, c, S, 4), np.nan)
        for i, s in enumerate(row_start[n]):
            assert len(Tq[n][i]) == K + 1                      # every chain's list is: the start, step 1, ..., step K
            for k in range(K + 1):
                eq[k, i // S, s] = el_sums(((Tq[n][i][k] - Tq["truth"][s][k]) ** 2).sum(-1), starts[s]["numbers"])
                ep[k, i // S, s] = el_sums(((Tp[n][i][k] - Tp["truth"][s][k]) ** 2).sum(-1), starts[s]["numbers"])
        E[n] = (eq, ep)
    moved = np.array([[el_sums(((Tq["truth"][s][k] - Tq["truth"][s][0]) ** 2).sum(-1), starts[s]["numbers"]) for s in every] for k in range(K + 1)])
    psize = np.array([[el_sums((Tp["truth"][s][k] ** 2).sum(-1), starts[s]["numbers"]) for s in every] for k in range(K + 1)])

    groups = {"train molecules": np.array([i for i, s in enumerate(starts) if s["split"] == "train"]),
              "test molecules": np.array([i for i, s in enumerate(starts) if s["split"] == "test"])}
    summary = {"model": args.model, "steps": K, "stride_fs": STRIDE_FS, "copies": C, "elements": list(NAMES),
               "time_fs": [k * STRIDE_FS for k in range(K + 1)], "advance_fs": args.advance_fs,
               "offsets": args.offsets, "seed": args.seed, "seconds_per_force_call": exact.seconds_per_call,
               "starts": [{"split": s["split"], "molecule": s["molecule"], "formula": s["formula"], "frame": s["frame"], "atoms": len(s["numbers"])} for s in starts],
               "groups": {}}
    ok2 = ok3 = ok4 = True
    for gname, idx in groups.items():
        if len(idx) == 0:
            continue
        out, Sq, Sp, kw = summarise_group(E, moved, psize, counts, idx, mol_of, K, C, args.n_boot, np.random.default_rng([args.seed, 1]), mis)
        present = counts[idx].sum(0) > 0
        # check 2: same-sign against the model rollout, inside the window
        d2q = np.array([[el_sums(((Tq["same-sign"][s][k] - Tq["model"][s][k]) ** 2).sum(-1), starts[s]["numbers"]) for s in idx] for k in range(1, K + 1)]).sum(1)
        d2p = np.array([[el_sums(((Tp["same-sign"][s][k] - Tp["model"][s][k]) ** 2).sum(-1), starts[s]["numbers"]) for s in idx] for k in range(1, K + 1)]).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            c2q = np.sqrt(d2q / E["model"][0][1:, 0][:, idx].sum(1))[:, present].max(1); c2p = np.sqrt(d2p / E["model"][1][1:, 0][:, idx].sum(1))[:, present].max(1)
        g2 = bool(c2q[:kw].max() <= 1e-2 and c2p[:kw].max() <= 1e-2)
        # checks 3 and 4: first step of flip and of random against the first step of the model
        with np.errstate(invalid="ignore", divide="ignore"):
            def first_step(name):
                rq = E[name][0][1][:, idx].sum((0, 1)) / (chains[name] * E["model"][0][1][0, idx].sum(0))
                rp = E[name][1][1][:, idx].sum((0, 1)) / (chains[name] * E["model"][1][1][0, idx].sum(0))
                return float(max(np.abs(rq[present] - 1).max(), np.abs(rp[present] - 1).max()))
            r3, r4 = first_step("flip"), first_step("random")
        g3, g4 = bool(r3 <= 1e-3), bool(r4 <= 1e-3)
        ok2, ok3, ok4 = ok2 and g2, ok3 and g3, ok4 and g4
        out["checks"] = {"same_sign_reproduces_model": g2, "flip_first_step_size": g3, "random_first_step_size": g4,
                         "same_sign_distance_over_model_error_by_step": {"position": [float(v) for v in c2q], "momentum": [float(v) for v in c2p]}}
        summary["groups"][gname] = out
        print(f"--- {gname}: {out['starts']} starts on {out['molecules']} molecules; window {out['window_steps']} steps ({out['window_fs']:.0f} fs), "
              f"reading step {out['reading_step']}; checks 2, 3, 4: {'PASS' if g2 else 'FAIL'} ({c2q[:kw].max():.1e}, {c2p[:kw].max():.1e}), "
              f"{'PASS' if g3 else 'FAIL'} ({r3:.1e}), {'PASS' if g4 else 'FAIL'} ({r4:.1e})")
        pr = lambda v: ", ".join(f"{NAMES[j]} {100 * v[j]:.2f}%" for j in range(4) if present[j])  # noqa: E731
        print(f"    one-step error: position {pr(out['one_step_error']['position_share'])} of the distance moved; momentum {pr(out['one_step_error']['momentum_share'])}")
        print(f"    at step {out['reading_step']}: position {pr(out['error_at_reading_step']['position_share'])}; momentum {pr(out['error_at_reading_step']['momentum_share'])}")
        for name in ("model_over_flip", "model_over_random", "flip_over_random"):
            for w in ("position", "momentum"):
                print(f"    {name}, {w}: " + "; ".join(f"{d['element']} {d['ratio']:.3f} ({d['low']:.3f} to {d['high']:.3f})" for d in out["ratios_at_reading_step"][name][w]))
    mean_cos = cos_sum / max(cos_n, 1)
    ok4 = bool(ok4 and abs(mean_cos) <= 5.0 / np.sqrt(3.0 * max(cos_n, 1)))
    print(f"check 4, mean cosine between a turned mistake and the original: {mean_cos:+.1e} (limit {5.0 / np.sqrt(3.0 * max(cos_n, 1)):.1e})")
    summary["checks"] = {"exact_step_matches_stored_frame": ok1, "same_sign_reproduces_model": ok2, "flip_first_step_size": ok3,
                         "random_first_step_size_and_direction": ok4, "check_1_largest_position_difference_A": c1q,
                         "check_1_largest_momentum_difference": c1p, "mean_cosine_turned_against_original": mean_cos}

    json.dump(no_nan(summary), open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1, allow_nan=False)
    print(f"checks: 1 {'PASS' if ok1 else 'FAIL'}, 2 {'PASS' if ok2 else 'FAIL'}, 3 {'PASS' if ok3 else 'FAIL'}, 4 {'PASS' if ok4 else 'FAIL'}")
    print(f"written {args.out_dir}/summary.json and trajectories.npz; {time.time() - t0:.0f} s")
    sys.exit(0 if ok1 and ok2 and ok3 and ok4 else 1)


if __name__ == "__main__":
    main()
