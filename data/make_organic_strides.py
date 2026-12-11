"""
Organic training data at other step lengths (experiment R12).

The authors' file holds pairs that are 8 fs apart, and nothing else. To train the same model at other step lengths we
need, for every starting state of that file, the exact state after 4, 16, 32 and 64 fs. This script computes them with
the potential that made the file (PET-MAD 1.0.0, velocity Verlet, steps of 0.25 fs, through the worker processes of
eval/rollout_error_organic.py) and writes one data set per step length in the layout of data/organic8.

What the input looks like. data/organic8/{train,val,test}.xyz hold frames in pairs:
  frame 2k     a state of a reference run (positions, momenta) with the state 8 fs later as target;
  frame 2k+1   the authors' time-reversed copy: the later state with its momenta reversed as input, and the earlier
               state with its momenta reversed as target.
This is checked for every pair before anything is computed. Targets are stored mass-scaled (data/prepare_organic.py):
  future_positions = positions + (future - now) * sqrt(m)      future_momenta = future / sqrt(m)
with the masses of the training config; they are un-scaled on reading and scaled again on writing.

What is computed. For every pair, ONE exact trajectory, forwards, from the input of frame 2k: 256 steps of 0.25 fs,
taken in five pieces (16, 16, 32, 64 and 128 steps), which gives the states at 4, 8, 16, 32 and 64 fs. The dynamics
uses ASE's standard masses, with which the file was made (notes/decisions.md).

A check that comes for free. The computed state at 8 fs is compared with the authors' own 8 fs target of the same
frame. If our exact dynamics is theirs, the two agree. The typical and the largest difference are printed for every
block of frames; the data sets are not written if the typical difference over a split is above --limit_A.

What is written. For a step length S, data/organic<S>/{train,val,test}.xyz with the same molecules, boxes and order as
data/organic8, and for every pair:
  frame 2k     input (q0, p0),   target the exact state at S;
  frame 2k+1   input (qS, -pS),  target (q0, -p0):  the time-reversed copy, made as the authors made theirs.
The input of frame 2k is copied from the authors' file unchanged. Also a manifest.json with sizes, hashes and the
8 fs check. Nothing is overwritten: an existing output folder or file stops the script.

The work is done in blocks of --block pairs. The states of a finished block are saved (under a temporary name, then
renamed) in --work, and a block that is already there is not computed again, so a run that was stopped can simply be
started again. The files are written only when every block of every split is there.

Modes
  --selftest                       built-in tests, no potential, no files outside a temporary folder
  --timing N                       N pairs of the test split only: prints the rate, writes nothing but worker logs
  (default)                        compute all blocks that are missing, then write the data sets
  --compute_only                   compute the blocks and stop before writing

  python data/make_organic_strides.py --selftest
  python data/make_organic_strides.py --timing 240 --worker_gpus 0,1,2,3,4,5,6,7
  python data/make_organic_strides.py --worker_gpus 0,1,2,3,4,5,6,7
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RAW_FS = 0.25                                             # the time step of the exact dynamics
PIECES = ((4, 16), (8, 16), (16, 32), (32, 64), (64, 128))  # (time reached in fs, further steps of 0.25 fs to get there)
STRIDES = (4, 16, 32, 64)                                 # the step lengths that are written (8 fs exists already)
SPLITS = ("train", "val", "test")
PAIR_TOL_Q = 1e-6                                         # A: how well frame 2k+1 has to be the reversed copy of frame 2k
PAIR_TOL_P = 1e-5                                         # the same for momenta, relative to the largest momentum of the frame
assert sum(n for _, n in PIECES) * RAW_FS == 64.0 and all(sum(n for t, n in PIECES if t <= T) * RAW_FS == T for T, _ in PIECES)


def masses_from_config(path):
    import yaml
    return {int(k): float(v) for k, v in yaml.safe_load(open(path))["architecture"]["training"]["masses"].items()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- reading the 8 fs file
def unscale(atoms, masses_z):
    """A frame of an organic8 file -> (numbers, cell, q, p, future q, future p), targets un-scaled."""
    numbers = atoms.numbers.copy()
    sm = np.sqrt(np.array([masses_z[int(z)] for z in numbers]))[:, None]
    q, p = atoms.get_positions(), atoms.get_momenta()
    fq = q + (atoms.arrays["future_positions"] - q) / sm
    fp = atoms.arrays["future_momenta"] * sm
    return numbers, atoms.cell.array.copy(), q, p, fq, fp


def check_pair(k, a, b):
    """a, b: frames 2k and 2k+1, each (numbers, cell, q, p, fq, fp). Stops unless b is the time-reversed copy of a."""
    na, ca, qa, pa, fqa, fpa = a
    nb, cb, qb, pb, fqb, fpb = b
    assert len(na) == len(nb) and (na == nb).all() and np.allclose(ca, cb, atol=1e-9), f"frames {2 * k} and {2 * k + 1} are not the same molecule and box"
    scale = max(float(np.abs(pa).max()), float(np.abs(fpa).max()), 1e-12)
    dq = max(float(np.abs(qb - fqa).max()), float(np.abs(fqb - qa).max()))
    dp = max(float(np.abs(pb + fpa).max()), float(np.abs(fpb + pa).max())) / scale
    assert dq < PAIR_TOL_Q and dp < PAIR_TOL_P, (f"frame {2 * k + 1} is not the time-reversed copy of frame {2 * k}: positions differ by {dq:.2e} A, "
                                                 f"momenta by {dp:.2e} of the largest momentum")
    return dq, dp


def iter_pairs(path, masses_z):
    """The pairs of an organic8 file in file order (pair k = frames 2k and 2k+1), each checked, one at a time.
    A pair is a dict: numbers, cell, pbc, q0, p0, q8, p8 (the authors' 8 fs state, un-scaled)."""
    import ase.io
    prev = None
    for i, atoms in enumerate(ase.io.iread(path, index=":", format="extxyz")):
        cur = unscale(atoms, masses_z)
        if i % 2 == 0:
            prev = cur + (atoms.pbc.copy(),)
        else:
            check_pair(i // 2, prev[:6], cur)
            numbers, cell, q, p, fq, fp, pbc = prev
            prev = None
            yield {"numbers": numbers, "cell": cell, "pbc": pbc, "q0": q, "p0": p, "q8": fq, "p8": fp}
    assert prev is None, f"{path} holds an odd number of frames"


def read_pairs(path, masses_z, first=0, count=None):
    """Pairs first .. first+count-1 of an organic8 file, as a list (count None: to the end)."""
    import itertools
    return list(itertools.islice(iter_pairs(path, masses_z), first, None if count is None else first + count))


def count_frames(path):
    """Number of frames of an extended xyz file, from its atom-count lines (no parsing of the numbers)."""
    n = 0
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                return n
            for _ in range(int(line) + 1):
                f.readline()
            n += 1


# ---------------------------------------------------------------- the exact dynamics
def advance(exact, pairs):
    """pairs: list from read_pairs. Returns {time in fs: (list of q, list of p)} for 4, 8, 16, 32 and 64 fs, one
    exact trajectory per pair, started from (q0, p0). exact(states, n) advances every state by n steps of 0.25 fs."""
    starts = [{"numbers": d["numbers"], "masses": np.full(len(d["numbers"]), np.nan), "cell": d["cell"]} for d in pairs]
    q, p = [d["q0"] for d in pairs], [d["p0"] for d in pairs]
    out = {}
    for t_fs, n_raw in PIECES:
        q, p = exact([(s, a, b) for s, a, b in zip(starts, q, p)], n_raw)
        q, p = [np.asarray(a, float) for a in q], [np.asarray(b, float) for b in p]
        assert all(np.isfinite(a).all() and np.isfinite(b).all() for a, b in zip(q, p)), f"the exact dynamics returned a value that is not a number by {t_fs} fs"
        out[t_fs] = (q, p)
    return out


def compare_8fs(pairs, states):
    """The computed state at 8 fs against the authors' 8 fs target, per pair: root mean square difference of the
    positions (A), the same relative to how far the atoms moved in the 8 fs, and of the momenta relative to their size."""
    q8, p8 = states[8]
    dq = np.array([np.sqrt(((a - d["q8"]) ** 2).sum(-1).mean()) for a, d in zip(q8, pairs)])
    moved = np.array([np.sqrt(((d["q8"] - d["q0"]) ** 2).sum(-1).mean()) for d in pairs])
    dp = np.array([np.sqrt(((b - d["p8"]) ** 2).sum(-1).mean()) / max(np.sqrt((d["p8"] ** 2).sum(-1).mean()), 1e-12) for b, d in zip(p8, pairs)])
    return dq, moved, dp


def block_path(work, split, b):
    return os.path.join(work, f"{split}_{b:05d}.npz")


def save_block(path, pairs, states, dq, moved, dp):
    """All atoms of the block end to end, with the number of atoms of every pair, so that nothing depends on padding."""
    arrays = {"counts": np.array([len(d["numbers"]) for d in pairs]), "numbers": np.concatenate([d["numbers"] for d in pairs]),
              "q0": np.concatenate([d["q0"] for d in pairs]), "p0": np.concatenate([d["p0"] for d in pairs]),
              "check_dq_A": dq, "check_moved_A": moved, "check_dp_relative": dp}
    for t_fs, (q, p) in states.items():
        arrays[f"q{t_fs}"], arrays[f"p{t_fs}"] = np.concatenate(q), np.concatenate(p)
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)                       # a block file that exists is complete


def load_block(path):
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    off = np.concatenate([[0], np.cumsum(z["counts"])])
    cut = lambda a: [a[off[i]:off[i + 1]] for i in range(len(z["counts"]))]   # noqa: E731
    return {"numbers": cut(z["numbers"]), "q0": cut(z["q0"]), "p0": cut(z["p0"]),
            "states": {t: (cut(z[f"q{t}"]), cut(z[f"p{t}"])) for t, _ in PIECES},
            "check_dq_A": z["check_dq_A"], "check_moved_A": z["check_moved_A"], "check_dp_relative": z["check_dp_relative"]}


def compute(exact, in_dir, work, masses_z, block, splits=SPLITS, limit=None, log=print):
    """Every missing block of every split. Each file is read once, from its start. Returns {split: number of pairs}."""
    import itertools
    n_pairs = {}
    for split in splits:
        path = os.path.join(in_dir, f"{split}.xyz")
        n_frames = count_frames(path)
        assert n_frames % 2 == 0, f"{path} holds an odd number of frames"
        n = n_frames // 2 if limit is None else min(limit, n_frames // 2)
        n_pairs[split] = n
        stream = iter_pairs(path, masses_z)
        for b in range(0, n, block):
            pairs = list(itertools.islice(stream, min(block, n - b)))       # read also for a finished block: the file is read in order
            assert len(pairs) == min(block, n - b), f"{path} ended before pair {b + len(pairs)}"
            out = block_path(work, split, b // block)
            if os.path.exists(out):
                log(f"{split}, pairs {b} to {b + len(pairs) - 1}: block exists, not computed again", flush=True)
                continue
            t0 = time.time()
            states = advance(exact, pairs)
            dq, moved, dp = compare_8fs(pairs, states)
            save_block(out, pairs, states, dq, moved, dp)
            steps = len(pairs) * sum(k for _, k in PIECES)
            log(f"{split}, pairs {b} to {b + len(pairs) - 1}: {steps} steps of exact dynamics in {time.time() - t0:.0f} s "
                f"({steps / max(time.time() - t0, 1e-9):.0f} a second); at 8 fs against the authors' target: typical {np.median(dq):.2e} A, "
                f"largest {dq.max():.2e} A (the atoms moved {np.median(moved):.3f} A), momenta typical {np.median(dp):.2e} of their size", flush=True)
    return n_pairs


# ---------------------------------------------------------------- writing the data sets
def frames_for(numbers, cell, pbc, q0, p0, qS, pS, masses_z):
    """The two frames of one pair for one step length, as ase Atoms with mass-scaled targets (the layout of organic8)."""
    import ase
    sm = np.sqrt(np.array([masses_z[int(z)] for z in numbers]))[:, None]
    out = []
    for q, p, fq, fp in ((q0, p0, qS, pS), (qS, -pS, q0, -p0)):
        a = ase.Atoms(numbers=numbers, positions=q, cell=cell, pbc=pbc)
        a.set_momenta(p)
        a.arrays["future_positions"] = q + (fq - q) * sm
        a.arrays["future_momenta"] = fp / sm
        out.append(a)
    return out


def write_all(in_dir, work, out_root, masses_z, block, n_pairs, limit_A, log=print):
    """One folder per step length. Reads the 8 fs file again for the boxes and the unchanged inputs."""
    import itertools

    import ase.io
    check = {}
    for split in SPLITS:                                    # every block has to be there, and the 8 fs check has to pass, before anything is written
        dq, moved, dp = [], [], []
        for b in range(0, n_pairs[split], block):
            path = block_path(work, split, b // block)
            assert os.path.exists(path), f"{path} is missing: the blocks are not complete"
            z = load_block(path)
            assert len(z["numbers"]) == min(block, n_pairs[split] - b), f"{path} does not hold the pairs it should"
            dq.append(z["check_dq_A"]); moved.append(z["check_moved_A"]); dp.append(z["check_dp_relative"])
        dq, moved, dp = np.concatenate(dq), np.concatenate(moved), np.concatenate(dp)
        check[split] = {"pairs": int(len(dq)), "position_difference_typical_A": float(np.median(dq)), "position_difference_largest_A": float(dq.max()),
                        "movement_in_8_fs_typical_A": float(np.median(moved)), "momentum_difference_typical_relative": float(np.median(dp)),
                        "momentum_difference_largest_relative": float(dp.max()), "pairs_above_10_times_the_limit": int((dq > 10 * limit_A).sum())}
        log(f"8 fs check, {split}: {check[split]}", flush=True)
    bad = [s for s in SPLITS if check[s]["position_difference_typical_A"] > limit_A]
    if bad:
        log(f"the computed 8 fs states do not agree with the authors' targets in {bad} (limit {limit_A} A for the typical pair): nothing is written", flush=True)
        return None
    folders = {S: os.path.join(out_root, f"organic{S}") for S in STRIDES}
    for S, d in folders.items():
        assert not os.path.exists(d), f"{d} exists; nothing is overwritten"
    for d in folders.values():
        os.makedirs(d)
    manifest = {S: {"step_fs": S, "made_from": os.path.abspath(in_dir), "exact_dynamics": "PET-MAD 1.0.0, velocity Verlet, 0.25 fs, ASE standard masses",
                    "targets": "mass-scaled with the masses below, as in data/organic8", "masses": {str(k): v for k, v in masses_z.items()},
                    "check_8_fs_against_the_authors_target": check, "limit_typical_A": limit_A, "frames": {}, "sha256": {}} for S in STRIDES}
    for split in SPLITS:
        src = os.path.join(in_dir, f"{split}.xyz")
        files = {S: open(os.path.join(folders[S], f"{split}.xyz.tmp"), "w") for S in STRIDES}
        k = 0
        stream = iter_pairs(src, masses_z)
        for b in range(0, n_pairs[split], block):
            z = load_block(block_path(work, split, b // block))
            pairs = list(itertools.islice(stream, len(z["numbers"])))
            assert len(pairs) == len(z["numbers"]), f"{src} ended before pair {b + len(pairs)}"
            for j, d in enumerate(pairs):
                assert (d["numbers"] == z["numbers"][j]).all() and np.array_equal(d["q0"], z["q0"][j]) and np.array_equal(d["p0"], z["p0"][j]), \
                    f"pair {k} of {split}: the saved block was not computed from this frame"
                for S in STRIDES:
                    qS, pS = z["states"][S]
                    for a in frames_for(d["numbers"], d["cell"], d["pbc"], d["q0"], d["p0"], qS[j], pS[j], masses_z):
                        ase.io.write(files[S], a, format="extxyz")
                k += 1
        for S in STRIDES:
            files[S].close()
            final = os.path.join(folders[S], f"{split}.xyz")
            os.replace(final + ".tmp", final)
            manifest[S]["frames"][split] = 2 * k
            manifest[S]["sha256"][f"{split}.xyz"] = sha256(final)
        log(f"{split}: {2 * k} frames written for each of {list(STRIDES)} fs", flush=True)
    for S in STRIDES:
        with open(os.path.join(folders[S], "manifest.json.tmp"), "w") as f:
            json.dump(manifest[S], f, indent=1, allow_nan=False)
        os.replace(os.path.join(folders[S], "manifest.json.tmp"), os.path.join(folders[S], "manifest.json"))
    return check


# ---------------------------------------------------------------- built-in tests
def selftest():
    import ase
    import ase.io
    from eval.petmad_worker import stub_forces, verlet
    ok = True

    def report(name, good):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {name}: {'PASS' if good else 'FAIL'}")
    import ase.units
    dt = RAW_FS * ase.units.fs
    rng = np.random.default_rng(0)
    masses_z = {1: 1.00794, 6: 12.0107, 7: 14.00674, 8: 15.9994}
    calls = {"n": 0, "steps": 0}

    def fake_exact(states, n_raw):
        """Stands in for the worker pool: velocity Verlet with the worker's made-up forces and ASE's standard masses."""
        calls["n"] += 1
        Q, P = [], []
        for s, q, p in states:
            assert np.isnan(s["masses"]).all(), "the dynamics has to be asked for ASE's standard masses"
            m = ase.Atoms(numbers=s["numbers"]).get_masses()
            q1, p1 = verlet(stub_forces, np.array(q, float), np.array(p, float), m, n_raw, dt)
            calls["steps"] += n_raw
            Q.append(q1); P.append(p1)
        return Q, P
    report("the five pieces add up to 4, 8, 16, 32 and 64 fs", [sum(n for t, n in PIECES if t <= T) * RAW_FS for T, _ in PIECES] == [4.0, 8.0, 16.0, 32.0, 64.0])

    with tempfile.TemporaryDirectory() as tmp:
        in_dir, work, out_root = os.path.join(tmp, "organic8"), os.path.join(tmp, "work"), os.path.join(tmp, "out")
        os.makedirs(in_dir); os.makedirs(work); os.makedirs(out_root)
        # a made-up 8 fs file: molecules of different sizes, pairs (forward, reversed), targets mass-scaled, as in data/organic8
        mols = ([6, 1, 1, 1, 1], [6, 6, 8, 1, 1, 1, 1, 1, 1], [7, 1, 1, 1], [6, 8, 8])
        n_of = {"train": 7, "val": 3, "test": 5}
        truth = {}
        for split in SPLITS:
            frames, truth[split] = [], []
            for k in range(n_of[split]):
                numbers = np.array(mols[(k + len(split)) % len(mols)])
                m = ase.Atoms(numbers=numbers).get_masses()
                q0 = rng.normal(size=(len(numbers), 3)) + 1.5 * np.arange(len(numbers))[:, None]
                p0 = rng.normal(size=(len(numbers), 3)) * np.sqrt(m)[:, None] * 0.05
                cell = np.diag([20.0 + k, 21.0, 22.0])
                q8, p8 = verlet(stub_forces, q0, p0, m, 32, dt)
                truth[split].append({"numbers": numbers, "cell": cell, "q0": q0, "p0": p0, "q8": q8, "p8": p8,
                                     **{f"s{T}": verlet(stub_forces, q0, p0, m, int(T / RAW_FS), dt) for T in (4, 16, 32, 64)}})
                frames += frames_for(numbers, cell, [True] * 3, q0, p0, q8, p8, masses_z)
            ase.io.write(os.path.join(in_dir, f"{split}.xyz"), frames, format="extxyz")
        report("count_frames counts the frames of a file without reading the numbers", [count_frames(os.path.join(in_dir, f"{s}.xyz")) for s in SPLITS] == [14, 6, 10])
        pairs = read_pairs(os.path.join(in_dir, "train.xyz"), masses_z)
        t0 = truth["train"]
        report("read_pairs gives every pair with its un-scaled 8 fs state, in file order",
               len(pairs) == 7 and all((d["numbers"] == t["numbers"]).all() and np.allclose(d["q0"], t["q0"], atol=1e-9) and np.allclose(d["q8"], t["q8"], atol=1e-7)
                                       and np.allclose(d["p8"], t["p8"], atol=1e-7) and np.allclose(d["cell"], t["cell"]) for d, t in zip(pairs, t0)))
        part = read_pairs(os.path.join(in_dir, "train.xyz"), masses_z, 2, 3)
        report("read_pairs with a first pair and a count gives exactly those pairs", len(part) == 3 and all(np.array_equal(a["q0"], b["q0"]) for a, b in zip(part, pairs[2:5])))
        # a file in which one reversed copy is not the reversed copy
        bad = list(ase.io.iread(os.path.join(in_dir, "val.xyz"), index=":", format="extxyz"))
        bad[3].set_momenta(-bad[3].get_momenta())
        ase.io.write(os.path.join(tmp, "bad.xyz"), bad, format="extxyz")
        try:
            read_pairs(os.path.join(tmp, "bad.xyz"), masses_z)
            refused = False
        except AssertionError as e:
            refused = "not the time-reversed copy of frame 2" in str(e)
        report("a pair whose second frame is not the time-reversed copy of the first stops the script", refused)

        # compute in blocks of 3 pairs, stop after the first split, start again
        logs = []
        log = lambda *a, **k: logs.append(" ".join(str(x) for x in a))   # noqa: E731
        compute(fake_exact, in_dir, work, masses_z, 3, splits=("train",), log=log)
        first_calls = calls["n"]
        report("blocks: 7 pairs in blocks of 3 give 3 block files, 5 pieces each", sorted(os.listdir(work)) == [f"train_{b:05d}.npz" for b in range(3)] and first_calls == 15)
        n_pairs = compute(fake_exact, in_dir, work, masses_z, 3, log=log)
        report("a second start computes only what is missing (val and test: 1 and 2 blocks) and leaves the finished blocks alone",
               calls["n"] - first_calls == 15 and n_pairs == {"train": 7, "val": 3, "test": 5} and sum("not computed again" in l for l in logs) == 3
               and len(os.listdir(work)) == 6)
        report("the steps of exact dynamics are 256 per pair (15 pairs)", calls["steps"] == 256 * 15)
        z = load_block(block_path(work, "train", 1))
        report("a saved block holds the right pairs and states (pair 4 of train at 4, 16, 32 and 64 fs), and its 8 fs check is zero up to the rounding of the file",
               len(z["numbers"]) == 3 and (z["numbers"][1] == t0[4]["numbers"]).all()
               and all(np.allclose(z["states"][T][0][1], t0[4][f"s{T}"][0], atol=1e-7) and np.allclose(z["states"][T][1][1], t0[4][f"s{T}"][1], atol=1e-7) for T in (4, 16, 32, 64))
               and z["check_dq_A"].max() < 1e-7 and z["check_dp_relative"].max() < 1e-6 and np.median(z["check_moved_A"]) > 0.01)

        # the data sets
        check = write_all(in_dir, work, out_root, masses_z, 3, n_pairs, 1e-4, log=log)
        good = check is not None and sorted(os.listdir(out_root)) == ["organic16", "organic32", "organic4", "organic64"]
        for S in STRIDES:
            for split in SPLITS:
                fr = list(ase.io.iread(os.path.join(out_root, f"organic{S}", f"{split}.xyz"), index=":", format="extxyz"))
                src = list(ase.io.iread(os.path.join(in_dir, f"{split}.xyz"), index=":", format="extxyz"))
                good &= len(fr) == 2 * n_of[split] == len(src)
                for k, t in enumerate(truth[split]):
                    qS, pS = t[f"s{S}"]
                    a, b = unscale(fr[2 * k], masses_z), unscale(fr[2 * k + 1], masses_z)
                    # forward frame: the input of the authors' frame, unchanged, and the exact state at S as target
                    good &= np.array_equal(fr[2 * k].get_positions(), src[2 * k].get_positions()) and np.array_equal(fr[2 * k].get_momenta(), src[2 * k].get_momenta())
                    good &= np.allclose(a[4], qS, atol=1e-7) and np.allclose(a[5], pS, atol=1e-7) and np.allclose(a[1], t["cell"]) and (a[0] == t["numbers"]).all()
                    # reversed frame: starts at the state at S with reversed momenta, target the start with reversed momenta
                    good &= np.allclose(b[2], qS, atol=1e-7) and np.allclose(b[3], -pS, atol=1e-7) and np.allclose(b[4], t["q0"], atol=1e-7) and np.allclose(b[5], -t["p0"], atol=1e-7)
                    good &= fr[2 * k].pbc.all() and sorted(fr[2 * k].arrays) == sorted(src[2 * k].arrays)
                    # and the reversed frame, stepped forward by exact dynamics, does arrive at its target (the dynamics is reversible)
                    m = ase.Atoms(numbers=t["numbers"]).get_masses()
                    qb, pb = verlet(stub_forces, b[2], b[3], m, int(S / RAW_FS), dt)
                    good &= np.allclose(qb, b[4], atol=1e-6) and np.allclose(pb, b[5], atol=1e-6)
            man = json.load(open(os.path.join(out_root, f"organic{S}", "manifest.json")))
            good &= man["step_fs"] == S and man["frames"] == {s: 2 * n_of[s] for s in SPLITS} and man["sha256"]["test.xyz"] == sha256(os.path.join(out_root, f"organic{S}", "test.xyz"))
        report("the four data sets: same molecules, boxes, order and arrays as the 8 fs file; forward frames keep the authors' input and get the exact state at "
               "their step length as target; reversed frames start from that state with reversed momenta and exact dynamics takes them to their target; manifest with hashes", good)
        with open(os.path.join(out_root, "organic4", "train.xyz")) as f:
            head = [f.readline() for _ in range(2)]
        with open(os.path.join(in_dir, "train.xyz")) as f:
            head8 = [f.readline() for _ in range(2)]
        report("the first two lines of a written file have the same layout as the 8 fs file (atom count, then box, properties and periodicity)",
               head[0] == head8[0] and head[1].split("Properties=")[1] == head8[1].split("Properties=")[1] and head[1].split('"')[1] == head8[1].split('"')[1])
        try:
            write_all(in_dir, work, out_root, masses_z, 3, n_pairs, 1e-4, log=log)
            refused = False
        except AssertionError as e:
            refused = "nothing is overwritten" in str(e)
        report("a second call refuses to write over the data sets", refused)

        # an exact dynamics that is not the authors': the 8 fs check stops the writing
        work2, out2 = os.path.join(tmp, "work2"), os.path.join(tmp, "out2")
        os.makedirs(work2); os.makedirs(out2)

        def other_exact(states, n_raw):
            Q, P = fake_exact(states, n_raw)
            return [q + 1e-3 for q in Q], P
        n2 = compute(other_exact, in_dir, work2, masses_z, 4, log=log)
        report("a dynamics whose 8 fs state is 0.001 A per coordinate off the authors' target writes nothing",
               write_all(in_dir, work2, out2, masses_z, 4, n2, 1e-4, log=log) is None and os.listdir(out2) == [])
        os.rename(block_path(work2, "val", 0), block_path(work2, "val", 0) + ".away")
        try:
            write_all(in_dir, work2, out2, masses_z, 4, n2, 1.0, log=log)
            refused = False
        except AssertionError as e:
            refused = "the blocks are not complete" in str(e)
        report("a missing block stops the writing before any file is made", refused and os.listdir(out2) == [])

        def nan_exact(states, n_raw):
            Q, P = fake_exact(states, n_raw)
            Q[0] = Q[0] * np.nan
            return Q, P
        work3 = os.path.join(tmp, "work3")
        os.makedirs(work3)
        try:
            compute(nan_exact, in_dir, work3, masses_z, 4, splits=("val",), log=log)
            refused = False
        except AssertionError as e:
            refused = "not a number" in str(e)
        report("a state that is not a number stops the computing and leaves no block file", refused and os.listdir(work3) == [])
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/organic8")
    ap.add_argument("--out_root", default="data", help="the data sets are written to <out_root>/organic<step>")
    ap.add_argument("--work", default="data/organic_strides_work", help="the saved blocks and the workers' logs")
    ap.add_argument("--config", default="configs/flashmd_organic8_scratch.yaml", help="the training config whose masses scale the targets")
    ap.add_argument("--block", type=int, default=500, help="pairs per block")
    ap.add_argument("--limit_A", type=float, default=1e-3, help="largest typical difference from the authors' 8 fs target that is accepted")
    ap.add_argument("--worker_python", default="/storage3/lauren/code/flashmd/.venv/bin/python")
    ap.add_argument("--worker_gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--workers_per_gpu", type=int, default=3)
    ap.add_argument("--timing", type=int, default=0, help="this many pairs of the test split: print the rate and write nothing")
    ap.add_argument("--compute_only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    masses_z = masses_from_config(args.config)
    for S in STRIDES:
        d = os.path.join(args.out_root, f"organic{S}")
        if os.path.exists(d) and not args.timing:
            sys.exit(f"{d} exists; nothing is overwritten")
    from eval.rollout_error_organic import Exact
    gpus = [int(g) for g in args.worker_gpus.split(",")] if args.worker_gpus else [None]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    logs = os.path.join(args.work, f"workers_{stamp}")
    os.makedirs(logs)                                       # one folder of worker logs per start of the script
    exact = Exact(args.worker_python, gpus, args.workers_per_gpu, logs, timeout=6 * 3600.0)
    try:
        if args.timing:
            t0 = time.time()
            pairs = read_pairs(os.path.join(args.in_dir, "test.xyz"), masses_z, 0, args.timing)
            states = advance(exact, pairs)
            dq, moved, dp = compare_8fs(pairs, states)
            steps = len(pairs) * sum(k for _, k in PIECES)
            rate = steps / (time.time() - t0)
            print(f"timing: {len(pairs)} pairs, {steps} steps of exact dynamics in {time.time() - t0:.0f} s: {rate:.0f} a second", flush=True)
            print(f"timing: at 8 fs against the authors' target: typical {np.median(dq):.2e} A, largest {dq.max():.2e} A "
                  f"(the atoms moved {np.median(moved):.3f} A); momenta typical {np.median(dp):.2e} of their size", flush=True)
            total = sum(count_frames(os.path.join(args.in_dir, f"{s}.xyz")) for s in SPLITS) // 2
            per_pair = sum(k for _, k in PIECES)
            print(f"timing: all {total} pairs need {total * per_pair} steps: about {total * per_pair / rate / 3600:.1f} hours at this rate", flush=True)
            return
        n_pairs = compute(exact, args.in_dir, args.work, masses_z, args.block)
    finally:
        exact.close()
    if args.compute_only:
        print("every block is computed; nothing is written (--compute_only)", flush=True)
        return
    check = write_all(args.in_dir, args.work, args.out_root, masses_z, args.block, n_pairs, args.limit_A)
    sys.exit(0 if check is not None else 1)


if __name__ == "__main__":
    main()
