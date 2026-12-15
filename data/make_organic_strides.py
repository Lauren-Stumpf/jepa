"""
Organic training data at other step lengths (experiment R12; since 15 Dec 2026 with the state kept every 1 fs).

The authors' file holds pairs that are 8 fs apart, and nothing else. To train the same model at other step lengths we
need, for every starting state of that file, the exact state after other times. This script computes, for every
starting state, the exact state after every whole femtosecond from 1 to 64 fs, with the potential that made the file
(PET-MAD 1.0.0, velocity Verlet, steps of 0.25 fs, through the worker processes of eval/rollout_error_organic.py), and
writes one data set per wanted step length (--strides, any whole numbers from 1 to 64; default 4, 16, 32 and 64) in
the layout of data/organic8. Because every state from 1 to 64 fs is kept in the saved blocks, data sets for further
step lengths, or targets several steps ahead, can be written later from the same trajectories with no new dynamics.

What the input looks like. data/organic8/{train,val,test}.xyz hold frames in pairs:
  frame 2k     a state of a reference run (positions, momenta) with the state 8 fs later as target;
  frame 2k+1   the authors' time-reversed copy: the later state with its momenta reversed as input, and the earlier
               state with its momenta reversed as target.
Targets are stored mass-scaled (data/prepare_organic.py):
  future_positions = positions + (future - now) * sqrt(m)      future_momenta = future / sqrt(m)
with the masses of the training config; they are un-scaled on reading and scaled again on writing.

Before anything is computed (no graphics card, about a minute): the three files are read once from start to end. Their
hashes have to be the ones in data/organic8/manifest.json, and every pair has to be a pair: frame 2k+1 the
time-reversed copy of frame 2k to --pair_tol_A and --pair_tol_momentum (the file is rounded to 8 decimals, which
allows about 2e-8). The largest difference found is printed.

What is computed. For every pair, ONE exact trajectory, forwards, from the input of frame 2k: 256 steps of 0.25 fs,
taken in 64 pieces of 4 steps, which gives the states at 1, 2, 3, ..., 64 fs. Velocity Verlet needs nothing but the
state to go on, so a trajectory taken in pieces is the same trajectory; every piece costs one force evaluation more
than its 4 steps (5 instead of 4, a quarter more computing than one uninterrupted run). The dynamics uses ASE's
standard masses, with which the file was made (notes/decisions.md). The potential energy of the start and of each of
the 64 states is kept as well (the start costs one more evaluation per pair, the others none).

Three looks at every trajectory, all saved per pair:
  1. The computed state at 8 fs against the authors' own 8 fs target of the same frame (per pair: the root mean
     square, over the atoms, of the distance between the two positions). If our exact dynamics is theirs, the two
     agree to the rounding of the file. Limits (options): the typical pair of a block or split at most 1e-5 A in the
     positions and 1e-4 of their size in the momenta; a single pair at most 1e-4 A.
     (Measured before, per coordinate, which is about 1.7 times smaller: typical 5e-8 A on 50 frames, largest
     2.8e-6 A over R04's 126 starts; the wrong version of the potential gave 2.5e-3 A.)
  2. How far the atom that moved furthest is from its start at each time, against half the shortest height of the box.
  3. Kinetic plus potential energy at each time against the start (exact dynamics keeps it constant).

What stops the computing: a block whose typical pair (the median of its pairs) fails look 1, or a block in which more
than half of the trajectories gave a value that is not a number. Either means that the dynamics is not the authors',
and every further hour would be wasted. The block is then saved under a name starting with "rejected_", not as a
block, and the script ends with exit code 3.

What odd pairs do: nothing during the computing, however many there are short of that. The data hold a few very hot
reference runs (25 pairs in a row each; experiments/E10/card.md), and whether exact dynamics reproduces their 8 fs
targets to the single-pair limit is not known, so they must not stop a night's run. A pair is "flagged" if its
trajectory gave a value that is not a number (it is then not advanced further), if its 8 fs state is above the
single-pair limit, or if an atom moved more than half the box height; the block's line in the log names it. The data
sets are not written while there are more flagged pairs than --leave_out_at_most (default 0): the script lists them
and ends with exit code 3, and a person decides. With a larger --leave_out_at_most the flagged pairs are left out of
ALL the data sets of that writing (so they keep the same starting states) and listed in every manifest; the frame counts are
then smaller than those of data/organic8, and scripts/launch_r12.sh refuses such a set as it stands (accepting it is
a change of that script). Look 3 (energy) is recorded and printed, not judged: its usual size over 64 fs has not been
measured yet.

At writing, look 1 is applied again with the limits of that start: to the typical pair of every block and of every
split, and to every single pair. So a block that was computed under looser limits cannot get into the data sets under
stricter ones. The limits every block was computed with are stored in it, and the loosest are put in the manifests.

What is written. For every step length S of --strides, <out_root>/organic<S>/{train,val,test}.xyz with the same
molecules, boxes and order as data/organic8, and for every pair:
  frame 2k     input (q0, p0),   target the exact state at S;
  frame 2k+1   input (qS, -pS),  target (q0, -p0):  the time-reversed copy, made as the authors made theirs.
The input of frame 2k is the authors' input, unchanged in every digit; this is compared as text for the first frame
of every file. So the forward frames of all step lengths start from the same states; the reversed copies start one
step length later, by construction. Also a manifest.json (written last) with sizes, hashes, the three looks and the
flagged pairs. Nothing is overwritten: an existing output folder stops the script, and so does a step length of 8
with an --out_root in which organic8 is the input folder itself. The files are written into folders named
organic<S>.partial_<time> and these are renamed at the very end, so a folder organic<S> is always complete.
A block made by the earlier version of this script (five pieces) is refused: it does not hold the states every 1 fs.

The work is done in blocks of --block pairs. A finished block is saved (under a temporary name, then renamed) in
--work together with what it was made from, and a block that is already there is compared with the frames of the
input (before any worker is started, and again when it is skipped) and not computed again, so a run that was stopped
can simply be started again. If every block is there, no worker is started. Files named rejected_* and folders named
*.partial_* are never read by this script.

Modes
  --selftest                       built-in tests, no potential, no files outside a temporary folder
  --timing N [--timing_hottest K]  a sample: N pairs spread evenly over all three files (every molecule is met) and
                                   the K hottest starts of the whole input (where a trajectory is most likely to go
                                   wrong). Prints the rate and the three looks, writes nothing but worker logs;
                                   exit code 3 if look 1 fails or a pair is flagged
  (default)                        compute all blocks that are missing, then write the data sets of --strides
  --compute_only                   compute the blocks and stop before writing
  --strides 1,4,8,9                the step lengths to write (fs). With every block there, a second call with other
                                   step lengths and another --out_root writes more data sets and computes nothing

Exit codes: 0 done; 1 an error (the message says which); 2 a command line that is not understood; 3 stopped by one of
the checks above, nothing wrong written.

  python data/make_organic_strides.py --selftest
  python data/make_organic_strides.py --timing 240 --timing_hottest 60 --worker_gpus 0,1,2,3,4
  python data/make_organic_strides.py --worker_gpus 0,1,2,3,4
  python data/make_organic_strides.py --strides 1,4,8,9,11,12,15,16,32,64 --out_root data/organic_steps
"""

import argparse
import hashlib
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RAW_FS = 0.25                                             # the time step of the exact dynamics
LAST_FS = 64                                              # every trajectory is followed for this long
PIECES = tuple((t, 4) for t in range(1, LAST_FS + 1))     # (time reached in fs, further steps of 0.25 fs to get there): the state every 1 fs
TIMES = (0,) + tuple(t for t, _ in PIECES)                # the times at which energies are kept
STRIDES = (4, 16, 32, 64)                                 # the step lengths that are written unless --strides names others
SHOWN = (1, 4, 8, 16, 32, 64)                             # the times that --timing prints a line for
SPLITS = ("train", "val", "test")
STEPS_PER_PAIR = sum(n for _, n in PIECES)                # 256
MADE_WITH = "PET-MAD 1.0.0, velocity Verlet, steps of 0.25 fs, ASE standard masses"
FIXTURE = os.path.join(ROOT, "checks", "organic8_first_pair.xyz")   # the real first two frames of data/organic8/train.xyz
PAIR_TOL = {"A": 1e-7, "momentum": 1e-7}                  # how well frame 2k+1 has to be the reversed copy of frame 2k
LIMITS = {"typical_A": 1e-5, "largest_A": 1e-4, "typical_momentum": 1e-4}   # look 1, the 8 fs state against the authors' target
assert STEPS_PER_PAIR * RAW_FS == LAST_FS and all(sum(n for t, n in PIECES if t <= T) * RAW_FS == T for T, _ in PIECES)
assert all(T in TIMES for T in STRIDES + SHOWN + (8,))


def parse_strides(text):
    """ "1,4,8" -> (1, 4, 8): the step lengths to write, each a whole number of fs that the trajectories hold (1 to 64),
    none twice. Raises ValueError with the reason otherwise."""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part.isdigit():
            raise ValueError(f"--strides: '{part}' is not a whole number of fs")
        S = int(part)
        if S not in TIMES or S == 0:
            raise ValueError(f"--strides: {S} fs is not one of the kept times (1 to {LAST_FS} fs)")
        if S in out:
            raise ValueError(f"--strides: {S} fs is given twice")
        out.append(S)
    return tuple(out)


class CheckFailed(Exception):
    """One of the checks described at the top refused to go on. Nothing wrong has been written."""


def masses_from_config(path):
    import yaml
    return {int(k): float(v) for k, v in yaml.safe_load(open(path))["architecture"]["training"]["masses"].items()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_version():
    try:
        v = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        return v + (" with uncommitted changes" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def formula(numbers):
    import ase
    return ase.Atoms(numbers=numbers).get_chemical_formula()


# ---------------------------------------------------------------- reading the 8 fs file
def unscale(atoms, masses_z):
    """A frame of an organic8 file -> (numbers, cell, q, p, future q, future p), targets un-scaled."""
    numbers = atoms.numbers.copy()
    sm = np.sqrt(np.array([masses_z[int(z)] for z in numbers]))[:, None]
    q, p = atoms.get_positions(), atoms.get_momenta()
    fq = q + (atoms.arrays["future_positions"] - q) / sm
    fp = atoms.arrays["future_momenta"] * sm
    return numbers, atoms.cell.array.copy(), q, p, fq, fp


def check_pair(k, a, b, tol=PAIR_TOL):
    """a, b: frames 2k and 2k+1, each (numbers, cell, q, p, fq, fp). Stops unless b is the time-reversed copy of a.
    Returns the largest difference in the positions (A) and in the momenta (ASE units, not relative: a cold frame is a pair too)."""
    na, ca, qa, pa, fqa, fpa = a
    nb, cb, qb, pb, fqb, fpb = b
    assert len(na) == len(nb) and (na == nb).all() and float(np.abs(ca - cb).max()) <= 1e-9, f"frames {2 * k} and {2 * k + 1} are not the same molecule and box"
    dq = max(float(np.abs(qb - fqa).max()), float(np.abs(fqb - qa).max()))
    dp = max(float(np.abs(pb + fpa).max()), float(np.abs(fpb + pa).max()))
    assert dq <= tol["A"] and dp <= tol["momentum"], (f"frame {2 * k + 1} is not the time-reversed copy of frame {2 * k}: positions differ by {dq:.2e} A "
                                                      f"(allowed {tol['A']:.0e}), momenta by {dp:.2e} (allowed {tol['momentum']:.0e})")
    return dq, dp


def iter_pairs(path, masses_z, tol=PAIR_TOL):
    """The pairs of an organic8 file in file order (pair k = frames 2k and 2k+1), each checked, one at a time.
    A pair is a dict: numbers, cell, pbc, q0, p0, q8, p8 (the authors' 8 fs state, un-scaled), pair_dq, pair_dp."""
    import ase.io
    prev = None
    for i, atoms in enumerate(ase.io.iread(path, index=":", format="extxyz")):
        cur = unscale(atoms, masses_z)
        if i % 2 == 0:
            prev = cur + (atoms.pbc.copy(),)
        else:
            dq, dp = check_pair(i // 2, prev[:6], cur, tol)
            numbers, cell, q, p, fq, fp, pbc = prev
            prev = None
            yield {"numbers": numbers, "cell": cell, "pbc": pbc, "q0": q, "p0": p, "q8": fq, "p8": fp, "pair_dq": dq, "pair_dp": dp}
    assert prev is None, f"{path} holds an odd number of frames"


def read_pairs(path, masses_z, first=0, count=None, tol=PAIR_TOL):
    """Pairs first .. first+count-1 of an organic8 file, as a list (count None: to the end)."""
    return list(itertools.islice(iter_pairs(path, masses_z, tol), first, None if count is None else first + count))


def check_input(in_dir, masses_z, tol=PAIR_TOL, log=print):
    """One pass over the three files, before anything is computed. The hashes and frame counts have to be those of the
    input's manifest.json, and every pair has to be a pair. Returns ({split: pairs}, {split: sha256},
    {split: atoms per molecule}, {split: temperature in K of every start})."""
    man_path = os.path.join(in_dir, "manifest.json")
    assert os.path.exists(man_path), f"{man_path} is missing: nothing says what the input files should be"
    man = json.load(open(man_path))
    n_pairs, hashes, atoms, temps = {}, {}, {}, {}
    for split in SPLITS:
        path = os.path.join(in_dir, f"{split}.xyz")
        hashes[split] = sha256(path)
        assert hashes[split] == man["sha256"][f"{split}.xyz"], f"{path} is not the file that {man_path} describes (another sha256)"
        n, dq, dp, n_atoms, T = 0, 0.0, 0.0, 0, []
        for d in iter_pairs(path, masses_z, tol):
            n, dq, dp, n_atoms = n + 1, max(dq, d["pair_dq"]), max(dp, d["pair_dp"]), n_atoms + len(d["numbers"])
            T.append(temperature_K(d["numbers"], d["p0"]))
        assert n > 0 and 2 * n == man["frames"]["written"][split], f"{path} holds {2 * n} frames, its manifest says {man['frames']['written'][split]}"
        n_pairs[split], atoms[split], temps[split] = n, n_atoms / n, np.array(T)
        log(f"input, {split}: {n} pairs, every second frame is the time-reversed copy of the frame before it (largest difference {dq:.1e} A in the positions, "
            f"{dp:.1e} in the momenta; allowed {tol['A']:.0e} and {tol['momentum']:.0e}); {atoms[split]:.1f} atoms per molecule on average; "
            f"temperature of the starts: typical {np.median(T):.0f} K, hottest {max(T):.0f} K; hash as in the manifest", flush=True)
    return n_pairs, hashes, atoms, temps


def spread(n_total, n):
    """n pair numbers spread evenly over 0 .. n_total-1 (all of them if n >= n_total)."""
    return list(range(n_total)) if n >= n_total else [(i * n_total) // n for i in range(n)]


def sample_for_timing(n_pairs, temps, n, hottest):
    """The pairs of the timing sample, {split: sorted pair numbers}: n spread evenly over the three files taken one
    after the other, and the `hottest` hottest starts of the whole input."""
    chosen = {s: set() for s in SPLITS}
    for g in spread(sum(n_pairs[s] for s in SPLITS), n):
        for s in SPLITS:
            if g < n_pairs[s]:
                chosen[s].add(g)
                break
            g -= n_pairs[s]
    if hottest > 0:
        every = sorted(((float(t), s, k) for s in SPLITS for k, t in enumerate(temps[s])), reverse=True)
        for _, s, k in every[:hottest]:
            chosen[s].add(k)
    return {s: sorted(v) for s, v in chosen.items()}


def estimate_hours(n_pairs_total, steps_a_second):
    return n_pairs_total * STEPS_PER_PAIR / steps_a_second / 3600.0


def half_height(cell):
    """Half the shortest height of the box (A)."""
    cell = np.asarray(cell, float)
    faces = [np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]
    return 0.5 * abs(float(np.linalg.det(cell))) / max(faces)


# ---------------------------------------------------------------- the exact dynamics
def kinetic_eV(numbers, p):
    """Kinetic energy (eV) of momenta in ASE units, with ASE's standard masses, which the dynamics uses."""
    import ase.data
    return float((0.5 * (np.asarray(p, float) ** 2).sum(-1) / ase.data.atomic_masses[numbers]).sum())


def temperature_K(numbers, p):
    """The temperature of a state: its kinetic energy as 1.5 kB T per atom."""
    import ase.units
    return 2.0 * kinetic_eV(numbers, p) / (3.0 * len(numbers) * ase.units.kB)


def advance(exact, pairs):
    """One exact trajectory per pair, started from (q0, p0). exact(states, n) advances every state by n steps of 0.25 fs
    and leaves the potential energy of every end state in exact.last_energies. Returns a dict:
      states      {time in fs: (list of q, list of p)} for 1, 2, ..., 64 fs
      e_pot, e_kin  (pairs, 65) eV at 0, 1, 2, ..., 64 fs
      failed_at   (pairs,) -1, or the time in fs by which a value was not a number. Such a pair is not advanced further
                  and its later states are not-a-number."""
    n = len(pairs)
    starts = [{"numbers": d["numbers"], "masses": np.full(len(d["numbers"]), np.nan), "cell": d["cell"]} for d in pairs]
    q, p = [np.array(d["q0"], float) for d in pairs], [np.array(d["p0"], float) for d in pairs]
    e_pot, e_kin, failed_at = np.full((n, len(TIMES)), np.nan), np.full((n, len(TIMES)), np.nan), np.full(n, -1)
    back_q, back_p = exact([(s, a, b) for s, a, b in zip(starts, q, p)], 0)       # no step: the potential energy of the start
    e = np.asarray(exact.last_energies, float)
    assert e.shape == (n,), "the workers returned a different number of energies than states sent"
    assert all(np.array_equal(a, b) for a, b in zip(q, back_q)) and all(np.array_equal(a, b) for a, b in zip(p, back_p)), "a state came back changed after no step"
    e_pot[:, 0], e_kin[:, 0] = e, [kinetic_eV(d["numbers"], b) for d, b in zip(pairs, p)]
    failed_at[~np.isfinite(e)] = 0
    states = {}
    for j, (t_fs, n_raw) in enumerate(PIECES, start=1):
        alive = [i for i in range(n) if failed_at[i] < 0]
        Q, P = [np.full_like(a, np.nan) for a in q], [np.full_like(b, np.nan) for b in p]
        if alive:
            got_q, got_p = exact([(starts[i], q[i], p[i]) for i in alive], n_raw)
            e = np.asarray(exact.last_energies, float)
            assert len(got_q) == len(got_p) == len(alive) and e.shape == (len(alive),), "the workers returned a different number of states than sent"
            for i, a, b, en in zip(alive, got_q, got_p, e):
                a, b = np.asarray(a, float), np.asarray(b, float)
                assert a.shape == q[i].shape and b.shape == p[i].shape, "the workers returned a state of another size"
                if np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(en):
                    Q[i], P[i], e_pot[i, j], e_kin[i, j] = a, b, en, kinetic_eV(pairs[i]["numbers"], b)
                else:
                    failed_at[i] = t_fs
        q, p = Q, P
        states[t_fs] = (Q, P)
    return {"states": states, "e_pot": e_pot, "e_kin": e_kin, "failed_at": failed_at}


def compare_8fs(pairs, states):
    """Look 1. The computed state at 8 fs against the authors' 8 fs target, per pair: root mean square difference of the
    positions (A), how far the atoms moved in the 8 fs (A), and the difference of the momenta relative to their size.
    Not-a-number for a pair whose trajectory failed before 8 fs."""
    q8, p8 = states[8]
    dq = np.array([np.sqrt(((a - d["q8"]) ** 2).sum(-1).mean()) for a, d in zip(q8, pairs)])
    moved = np.array([np.sqrt(((d["q8"] - d["q0"]) ** 2).sum(-1).mean()) for d in pairs])
    dp = np.array([np.sqrt(((b - d["p8"]) ** 2).sum(-1).mean()) / max(np.sqrt((d["p8"] ** 2).sum(-1).mean()), 1e-12) for b, d in zip(p8, pairs)])
    return dq, moved, dp


def movement(pairs, states):
    """Look 2. (pairs, 64): how far the atom that moved furthest is from its start at 1, 2, ..., 64 fs (A)."""
    return np.array([[np.sqrt(((states[t][0][i] - d["q0"]) ** 2).sum(-1)).max() for t, _ in PIECES] for i, d in enumerate(pairs)]).reshape(len(pairs), len(PIECES))


def energy_change(e_pot, e_kin, counts):
    """Look 3. (pairs, 64): kinetic plus potential energy at 1, 2, ..., 64 fs minus that of the start, meV per atom."""
    total = e_pot + e_kin
    return (total[:, 1:] - total[:, :1]) / np.asarray(counts, float)[:, None] * 1000.0


def judge(dq, dp, failed_at, limits=LIMITS):
    """Look 1 for a set of pairs (a block, a split, the timing sample). Returns (reasons to stop, pair indices above
    the single-pair limit). What stops: the typical pair (the median) outside its limits, or more than half of the
    trajectories not a number. A wrong dynamics moves the typical pair; a few hot reference runs do not, and their
    pairs are flagged instead (flag_pairs). Pairs whose trajectory failed before 8 fs have no 8 fs state and are not in
    the median; they are left to failed_at."""
    dq, dp, failed_at = np.asarray(dq, float), np.asarray(dp, float), np.asarray(failed_at)
    ok = np.isfinite(dq) & np.isfinite(dp)
    above = np.flatnonzero(ok & (dq > limits["largest_A"]))
    n_failed = int((failed_at >= 0).sum())
    why = []
    if 2 * n_failed > len(dq):
        why.append(f"{n_failed} of {len(dq)} trajectories gave a value that is not a number (more than half)")
    if ok.any():
        if np.median(dq[ok]) > limits["typical_A"]:
            why.append(f"the typical pair differs from the authors' 8 fs target by {np.median(dq[ok]):.2e} A (limit {limits['typical_A']:.0e})")
        if np.median(dp[ok]) > limits["typical_momentum"]:
            why.append(f"the momenta of the typical pair differ from the authors' by {np.median(dp[ok]):.2e} of their size (limit {limits['typical_momentum']:.0e})")
    elif not why:
        why.append("no pair has a state at 8 fs")
    return why, above


# ---------------------------------------------------------------- the saved blocks
def block_path(work, split, b):
    return os.path.join(work, f"{split}_{b:05d}.npz")


def save_block(path, pairs, res, looks, meta):
    """All atoms of the block end to end, with the number of atoms of every pair, so that nothing depends on padding.
    looks: dq, moved, dp (look 1), movement (look 2). meta: first_pair, block, input_sha256, made_with, limits."""
    arrays = {"counts": np.array([len(d["numbers"]) for d in pairs]), "numbers": np.concatenate([d["numbers"] for d in pairs]),
              "cells": np.stack([d["cell"] for d in pairs]), "q0": np.concatenate([d["q0"] for d in pairs]), "p0": np.concatenate([d["p0"] for d in pairs]),
              "half_height_A": np.array([half_height(d["cell"]) for d in pairs]),
              "check_dq_A": looks["dq"], "check_moved_A": looks["moved"], "check_dp_relative": looks["dp"], "movement_A": looks["movement"],
              "e_pot_eV": res["e_pot"], "e_kin_eV": res["e_kin"], "failed_at_fs": res["failed_at"],
              "first_pair": np.array(meta["first_pair"]), "block": np.array(meta["block"]), "pieces": np.array(PIECES),
              "limits": np.array([float(meta["limits"][k]) for k in sorted(LIMITS)]),
              "input_sha256": np.array(meta["input_sha256"]), "made_with": np.array(meta["made_with"]), "code_version": np.array(code_version())}
    for t_fs, (q, p) in res["states"].items():
        arrays[f"q{t_fs}"], arrays[f"p{t_fs}"] = np.concatenate(q), np.concatenate(p)
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)                       # a block file that exists is complete


def load_block(path):
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    off = np.concatenate([[0], np.cumsum(z["counts"])])
    cut = lambda a: [a[off[i]:off[i + 1]] for i in range(len(z["counts"]))]   # noqa: E731
    out = {"numbers": cut(z["numbers"]), "cells": z["cells"], "q0": cut(z["q0"]), "p0": cut(z["p0"]),
           "states": {t: (cut(z[f"q{t}"]), cut(z[f"p{t}"])) for t, _ in PIECES},
           "first_pair": int(z["first_pair"]), "block": int(z["block"]), "pieces": [tuple(int(x) for x in row) for row in z["pieces"]],
           "input_sha256": str(z["input_sha256"]), "made_with": str(z["made_with"]), "code_version": str(z["code_version"]),
           "limits": {k: float(v) for k, v in zip(sorted(LIMITS), z["limits"])}}
    for k in ("counts", "half_height_A", "check_dq_A", "check_moved_A", "check_dp_relative", "movement_A", "e_pot_eV", "e_kin_eV", "failed_at_fs"):
        out[k] = z[k]
    return out


def verify_block(z, pairs, first, block, input_sha, made_with, path):
    """Stops unless the saved block z was computed from exactly these pairs of this input, in blocks of this size, with this dynamics."""
    why = None
    if z["first_pair"] != first or z["block"] != block:
        why = f"it starts at pair {z['first_pair']} in blocks of {z['block']}, expected pair {first} in blocks of {block}"
    elif z["pieces"] != [tuple(x) for x in PIECES]:
        why = "it was computed in other pieces (a block of the earlier version of this script does not hold the state every 1 fs)"
    elif z["input_sha256"] != input_sha:
        why = "it was computed from another input file"
    elif z["made_with"] != made_with:
        why = f"it was computed with '{z['made_with']}', not with '{made_with}'"
    elif len(z["numbers"]) != len(pairs):
        why = f"it holds {len(z['numbers'])} pairs, expected {len(pairs)}"
    else:
        for j, d in enumerate(pairs):
            if not (len(d["numbers"]) == len(z["numbers"][j]) and (d["numbers"] == z["numbers"][j]).all() and np.array_equal(d["q0"], z["q0"][j])
                    and np.array_equal(d["p0"], z["p0"][j]) and np.array_equal(d["cell"], z["cells"][j])):
                why = f"its pair {first + j} is not pair {first + j} of the input file"
                break
    assert why is None, f"{path} does not belong to this run: {why}. Nothing is overwritten: use another --work folder, or move the file away"


def block_line(z):
    """One line of numbers for a block (or the timing sample), from the arrays that save_block stores."""
    ok = np.isfinite(z["check_dq_A"])
    if not ok.any():
        return "no pair has a state at 8 fs"
    change = np.abs(energy_change(z["e_pot_eV"], z["e_kin_eV"], z["counts"]))
    with np.errstate(invalid="ignore"):
        far = z["movement_A"] / z["half_height_A"][:, None]
    return (f"at 8 fs against the authors' target: typical {np.median(z['check_dq_A'][ok]):.2e} A, largest {z['check_dq_A'][ok].max():.2e} A "
            f"(the atoms moved {np.median(z['check_moved_A'][ok]):.3f} A), momenta typical {np.median(z['check_dp_relative'][ok]):.2e} of their size; "
            f"furthest atom at 64 fs: typical {np.nanmedian(z['movement_A'][:, -1]):.2f} A, largest {np.nanmax(z['movement_A'][:, -1]):.2f} A "
            f"({np.nanmax(far):.2f} of half the box height at most); total energy at 64 fs against the start: typical {np.nanmedian(change[:, -1]):.3f}, "
            f"largest {np.nanmax(change[:, -1]):.3f} meV per atom; not a number: {int((z['failed_at_fs'] >= 0).sum())}")


def compute(exact, in_dir, work, masses_z, block, n_pairs, hashes, limits=LIMITS, made_with=MADE_WITH, tol=PAIR_TOL, splits=SPLITS, log=print):
    """Every missing block of every split. Each file is read once, from its start; a block that exists is compared with
    the pairs just read and not computed again. exact may be None if no block is missing."""
    for split in splits:
        path = os.path.join(in_dir, f"{split}.xyz")
        n = n_pairs[split]
        stream = iter_pairs(path, masses_z, tol)
        for b in range(0, n, block):
            pairs = list(itertools.islice(stream, min(block, n - b)))       # read also for a finished block: the file is read in order
            assert len(pairs) == min(block, n - b), f"{path} ended before pair {b + len(pairs)}"
            out = block_path(work, split, b // block)
            where = f"{split}, pairs {b} to {b + len(pairs) - 1}"
            if os.path.exists(out):
                verify_block(load_block(out), pairs, b, block, hashes[split], made_with, out)
                log(f"{where}: block exists and was computed from these frames, not computed again", flush=True)
                continue
            assert exact is not None, f"{out} is missing and no worker was started"
            t0 = time.time()
            try:
                res = advance(exact, pairs)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"{where}: the exact dynamics stopped ({e}); the block is not saved, earlier blocks are kept") from e
            dq, moved, dp = compare_8fs(pairs, res["states"])
            looks = {"dq": dq, "moved": moved, "dp": dp, "movement": movement(pairs, res["states"])}
            meta = {"first_pair": b, "block": block, "input_sha256": hashes[split], "made_with": made_with, "limits": limits}
            why, _ = judge(dq, dp, res["failed_at"], limits)
            if why:
                rejected = os.path.join(work, f"rejected_{split}_{b // block:05d}_{time.strftime('%Y%m%d_%H%M%S')}.npz")
                save_block(rejected, pairs, res, looks, meta)
                raise CheckFailed(f"{where}: " + "; ".join(why) + f". The computing stops here; this block is kept for inspection as {rejected}, not as a block")
            save_block(out, pairs, res, looks, meta)
            steps = len(pairs) * STEPS_PER_PAIR
            r = {"dq": dq, "failed_at": res["failed_at"], "move": looks["movement"], "half": np.array([half_height(d["cell"]) for d in pairs]),
                 "counts": [len(d["numbers"]) for d in pairs], "formula": [formula(d["numbers"]) for d in pairs]}
            odd = [f"pair {b + f['pair']} ({f['formula']}): {f['reason']}" for f in flag_pairs(split, r, limits)]
            log(f"{where}: {steps} steps of exact dynamics in {time.time() - t0:.0f} s ({steps / max(time.time() - t0, 1e-9):.0f} a second); {block_line(load_block(out))}"
                + (f"; FLAGGED ({len(odd)}): " + "; ".join(odd) if odd else ""), flush=True)


def verify_existing(in_dir, work, masses_z, block, n_pairs, hashes, made_with=MADE_WITH, tol=PAIR_TOL, log=print):
    """Before any worker is started: every block file that is already there has to belong to this run. Returns their number."""
    n_checked = 0
    for split in SPLITS:
        there = [b for b in range(0, n_pairs[split], block) if os.path.exists(block_path(work, split, b // block))]
        if not there:
            continue
        stream = iter_pairs(os.path.join(in_dir, f"{split}.xyz"), masses_z, tol)
        for b in range(0, max(there) + 1, block):
            pairs = list(itertools.islice(stream, min(block, n_pairs[split] - b)))
            path = block_path(work, split, b // block)
            if os.path.exists(path):
                verify_block(load_block(path), pairs, b, block, hashes[split], made_with, path)
                n_checked += 1
    log(f"{n_checked} block(s) are already there; all were computed from these frames", flush=True)
    return n_checked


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


def first_frame_text(path):
    """The first frame of an extended xyz file as text: the atom-count line, the header line and, per atom, the species,
    position and momentum columns (the input of the frame)."""
    with open(path) as f:
        count, head = f.readline(), f.readline()
        return count, head, [f.readline().split()[:7] for _ in range(int(count))]


def flag_pairs(split, r, limits):
    """The pairs of a split that cannot go into the data sets as they are, each with the reason (see the top)."""
    out = []
    for k in range(len(r["dq"])):
        why = None
        over = np.flatnonzero(r["move"][k] > r["half"][k])
        if r["failed_at"][k] >= 0:
            why = f"the exact trajectory gave a value that is not a number by {int(r['failed_at'][k])} fs"
        elif r["dq"][k] > limits["largest_A"]:
            why = f"its computed 8 fs state is {r['dq'][k]:.2e} A from the authors' 8 fs target (limit {limits['largest_A']:.0e})"
        elif len(over):
            why = f"an atom is {r['move'][k][over[0]]:.2f} A from its start at {PIECES[over[0]][0]} fs, more than half the box height ({r['half'][k]:.2f} A)"
        if why:
            out.append({"split": split, "pair": int(k), "formula": r["formula"][k], "atoms": int(r["counts"][k]), "reason": why})
    return out


def typical_largest(values):
    """Typical and largest of per-pair numbers (not-a-number left out), with the pair of the largest."""
    v = np.asarray(values, float)
    if not np.isfinite(v).any():
        return {"typical": None, "largest": None, "pair_of_largest": None}
    return {"typical": float(np.nanmedian(v)), "largest": float(np.nanmax(v)), "pair_of_largest": int(np.nanargmax(v))}


def write_all(in_dir, work, out_root, masses_z, block, n_pairs, hashes, limits=LIMITS, made_with=MADE_WITH, leave_out_at_most=0, tol=PAIR_TOL, log=print,
              strides=STRIDES):
    """One folder per step length of `strides`. Reads the 8 fs file for the boxes and the unchanged inputs. Raises
    CheckFailed, with nothing written, if look 1 fails for the typical pair of a block or of a split under THESE limits
    (whatever limits the blocks were computed with), or if there are more flagged pairs than leave_out_at_most."""
    import ase.io
    strides = tuple(strides)
    assert strides and len(set(strides)) == len(strides) and all(S in STRIDES_AT for S in strides), f"step lengths {strides}: each once, each one of the kept times"
    folders = {S: os.path.join(out_root, f"organic{S}") for S in strides}
    for d in folders.values():
        assert os.path.realpath(d) != os.path.realpath(in_dir), f"{d} is the input folder: give another output folder"
        assert not os.path.exists(d), f"{d} exists; nothing is overwritten"
    # every block has to be there, has to belong to these frames and has to pass look 1; the numbers of every pair are collected
    per, loosest = {}, dict(limits)
    for split in SPLITS:
        src = os.path.join(in_dir, f"{split}.xyz")
        stream = iter_pairs(src, masses_z, tol)
        r = {k: [] for k in ("dq", "moved", "dp", "failed_at", "move", "half", "change", "counts", "formula")}
        for b in range(0, n_pairs[split], block):
            path = block_path(work, split, b // block)
            assert os.path.exists(path), f"{path} is missing: the blocks are not complete"
            z = load_block(path)
            pairs = list(itertools.islice(stream, min(block, n_pairs[split] - b)))
            verify_block(z, pairs, b, block, hashes[split], made_with, path)
            why, _ = judge(z["check_dq_A"], z["check_dp_relative"], z["failed_at_fs"], limits)
            if why:
                raise CheckFailed(f"8 fs check, {split}, pairs {b} to {b + len(pairs) - 1} ({path}, computed with the limits {z['limits']}): " + "; ".join(why) + ". Nothing is written")
            loosest = {k: max(loosest[k], z["limits"][k]) for k in loosest}
            r["dq"].append(z["check_dq_A"]); r["moved"].append(z["check_moved_A"]); r["dp"].append(z["check_dp_relative"]); r["failed_at"].append(z["failed_at_fs"])
            r["move"].append(z["movement_A"]); r["half"].append(z["half_height_A"]); r["counts"].append(z["counts"])
            r["change"].append(energy_change(z["e_pot_eV"], z["e_kin_eV"], z["counts"]))
            r["formula"].append(np.array([formula(x) for x in z["numbers"]]))
        per[split] = {k: np.concatenate(v) for k, v in r.items()}
        assert len(per[split]["dq"]) == n_pairs[split]
    check, flagged = {}, []
    for split in SPLITS:
        r = per[split]
        why, above = judge(r["dq"], r["dp"], r["failed_at"], limits)
        ok = np.isfinite(r["dq"])
        check[split] = {"pairs": int(len(r["dq"])),
                        "position_difference_typical_A": float(np.median(r["dq"][ok])) if ok.any() else None,
                        "position_difference_largest_A": float(r["dq"][ok].max()) if ok.any() else None,
                        "movement_in_8_fs_typical_A": float(np.median(r["moved"][ok])) if ok.any() else None,
                        "momentum_difference_typical_relative": float(np.median(r["dp"][ok])) if ok.any() else None,
                        "momentum_difference_largest_relative": float(r["dp"][ok].max()) if ok.any() else None,
                        "pairs_above_the_single_pair_limit": [int(i) for i in above],
                        "pairs_not_a_number": [int(i) for i in np.flatnonzero(r["failed_at"] >= 0)]}
        log(f"8 fs check, {split}: {check[split]}", flush=True)
        if why:
            raise CheckFailed(f"8 fs check, {split}: " + "; ".join(why) + ". Nothing is written")
        flagged += flag_pairs(split, r, limits)
    if len(flagged) > leave_out_at_most:
        lines = "\n".join(f"  {f['split']}, pair {f['pair']} ({f['formula']}, {f['atoms']} atoms): {f['reason']}" for f in flagged[:50])
        raise CheckFailed(f"{len(flagged)} pair(s) cannot go into the data sets as they are (--leave_out_at_most is {leave_out_at_most}); nothing is written:\n{lines}"
                          + ("\n  ..." if len(flagged) > 50 else ""))
    left = {(f["split"], f["pair"]) for f in flagged}
    for f in flagged:
        log(f"left out of every data set: {f['split']}, pair {f['pair']} ({f['formula']}): {f['reason']}", flush=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    partial = {S: os.path.join(out_root, f"organic{S}.partial_{stamp}") for S in strides}
    for d in partial.values():
        os.makedirs(d)                                      # an older partial folder (a writing that was stopped) is left alone
    kept = {split: np.array([(split, k) not in left for k in range(n_pairs[split])]) for split in SPLITS}
    manifest = {S: {"step_fs": S, "written_together_with_the_step_lengths_fs": list(strides),
                    "trajectories": f"one exact trajectory per pair, its state kept every 1 fs up to {LAST_FS} fs", "made_from": os.path.abspath(in_dir), "input_sha256": {f"{s}.xyz": hashes[s] for s in SPLITS}, "exact_dynamics": made_with,
                    "code_version": code_version(), "targets": "mass-scaled with the masses below, as in data/organic8", "masses": {str(k): v for k, v in masses_z.items()},
                    "limits_of_the_8_fs_check": limits, "loosest_limits_any_block_was_computed_with": loosest, "check_8_fs_against_the_authors_target": check,
                    "furthest_atom_from_its_start_A": {s: typical_largest(np.where(kept[s], per[s]["move"][:, STRIDES_AT[S]], np.nan)) for s in SPLITS},
                    "total_energy_against_the_start_meV_per_atom": {s: typical_largest(np.where(kept[s], np.abs(per[s]["change"][:, STRIDES_AT[S]]), np.nan)) for s in SPLITS},
                    "left_out": flagged, "pairs": {}, "frames": {}, "sha256": {}} for S in strides}
    for split in SPLITS:
        src = os.path.join(in_dir, f"{split}.xyz")
        files = {S: open(os.path.join(partial[S], f"{split}.xyz"), "w") for S in strides}
        k = written = 0
        try:
            stream = iter_pairs(src, masses_z, tol)
            for b in range(0, n_pairs[split], block):
                path = block_path(work, split, b // block)
                z = load_block(path)
                pairs = list(itertools.islice(stream, len(z["numbers"])))
                verify_block(z, pairs, b, block, hashes[split], made_with, path)       # again, at the moment of writing
                for j, d in enumerate(pairs):
                    if (split, k) not in left:
                        for S in strides:
                            qS, pS = z["states"][S]
                            assert np.isfinite(qS[j]).all() and np.isfinite(pS[j]).all(), f"pair {k} of {split}: a state that is not a number would be written"
                            for a in frames_for(d["numbers"], d["cell"], d["pbc"], d["q0"], d["p0"], qS[j], pS[j], masses_z):
                                ase.io.write(files[S], a, format="extxyz")
                        written += 1
                    k += 1
        finally:
            for f in files.values():
                f.close()
        assert k == n_pairs[split] and written == int(kept[split].sum())
        for S in strides:
            final = os.path.join(partial[S], f"{split}.xyz")
            if kept[split][0]:                              # the first frame is the authors' first frame with another target: same text up to the targets
                want, got = first_frame_text(src), first_frame_text(final)
                assert want == got, (f"{final}: the first frame does not have the layout of {src}.\n  input:   {want[0].strip()} | {want[1].strip()} | {want[2][0]}\n"
                                     f"  written: {got[0].strip()} | {got[1].strip()} | {got[2][0]}\nThe folders {list(partial.values())} are left as they are")
            manifest[S]["pairs"][split], manifest[S]["frames"][split] = written, 2 * written
            manifest[S]["sha256"][f"{split}.xyz"] = sha256(final)
        log(f"{split}: {2 * written} frames written for each of {list(strides)} fs", flush=True)
    for S in strides:
        with open(os.path.join(partial[S], "manifest.json"), "w") as f:
            json.dump(manifest[S], f, indent=1, allow_nan=False)
    for S in strides:
        os.rename(partial[S], folders[S])                   # only now does organic<S> exist, and it is complete
    for S in strides:
        m = manifest[S]
        log(f"{S} fs: furthest atom from its start {m['furthest_atom_from_its_start_A']}; total energy against the start, meV per atom "
            f"{m['total_energy_against_the_start_meV_per_atom']}", flush=True)
    return check


STRIDES_AT = {t: j for j, (t, _) in enumerate(PIECES)}     # column of a time in the (pairs, 64) arrays


# ---------------------------------------------------------------- built-in tests
def selftest():
    import ase
    import ase.io
    import ase.units
    from eval.petmad_worker import stub_energy, stub_forces, verlet
    ok = True

    def report(name, good):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  {name}: {'PASS' if good else 'FAIL'}")

    def refuses(fn, text, kind=AssertionError):
        try:
            fn()
        except kind as e:
            return text in str(e)
        return False
    dt = RAW_FS * ase.units.fs
    rng = np.random.default_rng(0)
    masses_z = {1: 1.00794, 6: 12.0107, 7: 14.00674, 8: 15.9994}
    made = "stand-in springs"

    def a_kinetic(numbers, p):
        """ASE's own kinetic energy for these momenta (independent of kinetic_eV)."""
        a = ase.Atoms(numbers=numbers, positions=np.zeros((len(numbers), 3)))
        a.set_momenta(p)
        return float(a.get_kinetic_energy())

    class Fake:
        """Stands in for the worker pool: velocity Verlet with the worker's made-up forces and ASE's standard masses."""

        def __init__(self, spoil=None):
            self.calls, self.steps, self.states, self.spoil, self.last_energies = 0, 0, 0, spoil, None

        def __call__(self, states, n_raw):
            self.calls += 1
            Q, P, E = [], [], []
            for s, q, p in states:
                assert np.isnan(s["masses"]).all(), "the dynamics has to be asked for ASE's standard masses"
                assert np.isfinite(q).all() and np.isfinite(p).all(), "a state that is not a number was sent to the dynamics"
                m = ase.Atoms(numbers=s["numbers"]).get_masses()
                q1, p1 = verlet(stub_forces, np.array(q, float), np.array(p, float), m, n_raw, dt)
                self.steps += n_raw
                self.states += 1
                Q.append(q1); P.append(p1); E.append(stub_energy(q1))
            if self.spoil:
                Q, P, E = self.spoil(self, states, n_raw, Q, P, E)
            self.last_energies = E
            return Q, P

    def made_up(folder, n_of, box=lambda k: np.diag([200.0 + k, 201.0, 202.0])):
        """A made-up 8 fs input: molecules of different sizes, pairs (forward, reversed), mass-scaled targets, a manifest.
        The stand-in springs pull the atoms together hard (they move by tens of A), so the boxes are very large."""
        os.makedirs(folder)
        mols = ([6, 1, 1, 1, 1], [6, 6, 8, 1, 1, 1, 1, 1, 1], [7, 1, 1, 1], [6, 8, 8])
        truth, man = {}, {"sha256": {}, "frames": {"written": {}}}
        for split in SPLITS:
            frames, truth[split] = [], []
            for k in range(n_of[split]):
                numbers = np.array(mols[(k + len(split)) % len(mols)])
                m = ase.Atoms(numbers=numbers).get_masses()
                q0 = rng.normal(size=(len(numbers), 3)) + 1.5 * np.arange(len(numbers))[:, None]
                p0 = rng.normal(size=(len(numbers), 3)) * np.sqrt(m)[:, None] * 0.05
                cell = box(k)
                q8, p8 = verlet(stub_forces, q0, p0, m, 32, dt)
                at = {T: verlet(stub_forces, q0, p0, m, int(T / RAW_FS), dt) for T in (1, 4, 8, 9, 11, 16, 32, 64)}   # each in ONE uninterrupted run
                energy = lambda q, p: stub_energy(q) + a_kinetic(numbers, p)   # noqa: E731
                truth[split].append({"numbers": numbers, "cell": cell, "q0": q0, "p0": p0, "q8": q8, "p8": p8, **{f"s{T}": at[T] for T in at},
                                     "change": {T: (energy(*at[T]) - energy(q0, p0)) / len(numbers) * 1000.0 for T in at}})
                frames += frames_for(numbers, cell, [True] * 3, q0, p0, q8, p8, masses_z)
            ase.io.write(os.path.join(folder, f"{split}.xyz"), frames, format="extxyz")
            man["sha256"][f"{split}.xyz"], man["frames"]["written"][split] = sha256(os.path.join(folder, f"{split}.xyz")), 2 * n_of[split]
        json.dump(man, open(os.path.join(folder, "manifest.json"), "w"))
        return truth

    quiet = []
    log = lambda *a, **k: quiet.append(" ".join(str(x) for x in a))   # noqa: E731

    # ---- small things
    report("the 64 pieces of 4 steps add up to 1, 2, ..., 64 fs, 256 steps in all; energies are kept at 0 to 64 fs",
           [sum(n for t, n in PIECES if t <= T) * RAW_FS for T, _ in PIECES] == [float(t) for t in range(1, 65)] and STEPS_PER_PAIR == 256
           and TIMES == tuple(range(65)) and len(PIECES) == 64 and all(n == 4 for _, n in PIECES) and STRIDES_AT[1] == 0 and STRIDES_AT[64] == 63)
    bad = 0
    for text in ("4,,8", "0", "65", "4,4", "4.5", "-4", "", "four"):
        try:
            parse_strides(text)
        except ValueError:
            bad += 1
    report("the step lengths to write: read from a list; zero, above 64, twice, not whole or not a number are refused",
           parse_strides("1,4, 8,9,11,12,15,16,32,64") == (1, 4, 8, 9, 11, 12, 15, 16, 32, 64) and parse_strides("64") == (64,) and bad == 8)
    report("the masses come from the training config's entry architecture.training.masses (H, C, N, O)",
           masses_from_config(os.path.join(ROOT, "configs", "flashmd_organic8_scratch.yaml")) == masses_z)
    chosen = spread(5250, 240)
    per_molecule = np.bincount(np.array(chosen) // 250, minlength=21)
    report("spreading: 240 different pair numbers over 5,250 (11 or 12 in each stretch of 250), all of them if more are asked for than there are",
           len(set(chosen)) == 240 and chosen[0] == 0 and chosen[-1] < 5250 and set(per_molecule) <= {11, 12} and spread(7, 9) == list(range(7)))
    sizes = {"train": 42000, "val": 5250, "test": 5250}
    made_temps = {k: np.full(n, 300.0) for k, n in sizes.items()}
    made_temps["val"][17], made_temps["train"][41999] = 5000.0, 4000.0
    sm = sample_for_timing(sizes, made_temps, 240, 2)
    report("the sample: 240 pairs spread over the three files meet all 210 molecules (250 pairs each), and the two hottest starts of the input are added",
           sum(len(set(k // 250 for k in v)) for v in sm.values()) == 210 and sum(len(v) for v in sm.values()) == 242 and 17 in sm["val"] and 41999 in sm["train"]
           and all(v == sorted(set(v)) and v[-1] < sizes[k] for k, v in sm.items()) and sum(len(v) for v in sample_for_timing(sizes, made_temps, 240, 0).values()) == 240)
    report("the time estimate: 52,500 pairs at 630 steps a second are 5.9 hours", abs(estimate_hours(52500, 630.0) - 52500 * 256 / 630 / 3600) < 1e-12 and abs(estimate_hours(52500, 630.0) - 5.926) < 1e-3)
    sheared = np.array([[10.0, 0.0, 0.0], [5.0, 8.0, 0.0], [0.0, 0.0, 30.0]])
    report("half the box height: 5 A for a box of 10 x 20 x 30 A, 4 A for a sheared box whose shortest height is 8 A",
           abs(half_height(np.diag([10.0, 20.0, 30.0])) - 5.0) < 1e-12 and abs(half_height(sheared) - 4.0) < 1e-12)
    a = ase.Atoms(numbers=[6, 1, 8], positions=rng.normal(size=(3, 3)))
    a.set_momenta(rng.normal(size=(3, 3)))
    report("the kinetic energy and the temperature are ASE's own for the same momenta",
           abs(kinetic_eV(a.numbers, a.get_momenta()) - a.get_kinetic_energy()) < 1e-12 and abs(temperature_K(a.numbers, a.get_momenta()) - a.get_temperature()) < 1e-9)
    r = {"dq": np.array([4e-9, 4e-9, 2e-4, np.nan]), "failed_at": np.array([-1, -1, -1, 4]), "half": np.full(4, 5.0), "counts": [3] * 4, "formula": list("abcd"),
         "move": np.array([[1.0] * 63 + [4.9], [1.0] * 31 + [5.1] + [6.0] * 32, [1.0] * 64, [np.nan] * 64])}     # one column per fs; column 31 is 32 fs
    fl = flag_pairs("x", r, LIMITS)
    report("flagging: an atom 4.9 A from its start where half the box height is 5 A is not flagged, one 5.1 A away is (with the time, 32 fs); a pair 2e-4 A off "
           "at 8 fs is; a trajectory that is not a number is", [f["pair"] for f in fl] == [1, 2, 3] and "at 32 fs" in fl[0]["reason"] and "8 fs target" in fl[1]["reason"]
           and "not a number by 4 fs" in fl[2]["reason"])

    # ---- the real first pair of the authors' file (independent of this script's own writer)
    if not os.path.exists(FIXTURE):
        report(f"the real first pair is in the repository ({FIXTURE})", False)
    else:
        real = read_pairs(FIXTURE, masses_z)
        d = real[0]
        report("the real first two frames of data/organic8/train.xyz are a pair of 17 atoms, to the rounding of the file "
               f"(positions {d['pair_dq']:.1e} A, momenta {d['pair_dp']:.1e})", len(real) == 1 and len(d["numbers"]) == 17 and d["pair_dq"] < 3e-8 and d["pair_dp"] < 5e-8)
        report("un-scaling the real pair with the mass instead of its square root, or with ASE's standard masses instead of the config's, is refused",
               refuses(lambda: read_pairs(FIXTURE, {z: m ** 2 for z, m in masses_z.items()}), "is not the time-reversed copy")
               and refuses(lambda: read_pairs(FIXTURE, {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}), "is not the time-reversed copy"))
        text = open(FIXTURE).read().splitlines(keepends=True)
        fr = frames_for(d["numbers"], d["cell"], d["pbc"], d["q0"], d["p0"], d["q8"], d["p8"], masses_z)
        buf = [io.StringIO(), io.StringIO()]
        for b, f in zip(buf, fr):
            ase.io.write(b, f, format="extxyz")
        mine = [b.getvalue().splitlines(keepends=True) for b in buf]
        num = lambda lines: np.array([[float(x) for x in l.split()[1:]] for l in lines[2:]])   # noqa: E731
        report("given the authors' own 8 fs state, the writer reproduces the real forward frame byte for byte (header included) "
               "and the real reversed frame to the last decimal", mine[0] == text[:19] and mine[1][:2] == text[19:21]
               and [l.split()[0] for l in mine[1]] == [l.split()[0] for l in text[19:38]] and np.abs(num(mine[1]) - num(text[19:38])).max() < 5e-8)

    with tempfile.TemporaryDirectory() as tmp:
        in_dir, work, out_root = os.path.join(tmp, "organic8"), os.path.join(tmp, "work"), os.path.join(tmp, "out")
        os.makedirs(work); os.makedirs(out_root)
        n_of = {"train": 7, "val": 3, "test": 5}
        truth = made_up(in_dir, n_of)

        # ---- the input
        n_pairs, hashes, atoms, temps = check_input(in_dir, masses_z, log=log)
        t3 = ase.Atoms(numbers=truth["val"][2]["numbers"], positions=truth["val"][2]["q0"])
        t3.set_momenta(truth["val"][2]["p0"])
        report("the pass over the input counts 7, 3 and 5 pairs and returns the hashes of the three files and the temperature of every start",
               n_pairs == n_of and hashes == {s: sha256(os.path.join(in_dir, f"{s}.xyz")) for s in SPLITS} and 3 < atoms["train"] < 9
               and [len(temps[s]) for s in SPLITS] == [7, 3, 5] and abs(temps["val"][2] / t3.get_temperature() - 1) < 1e-5)
        pairs = read_pairs(os.path.join(in_dir, "train.xyz"), masses_z)
        t0 = truth["train"]
        report("read_pairs gives every pair with its un-scaled 8 fs state, in file order",
               len(pairs) == 7 and all((d["numbers"] == t["numbers"]).all() and np.allclose(d["q0"], t["q0"], atol=1e-9) and np.allclose(d["q8"], t["q8"], atol=1e-7)
                                       and np.allclose(d["p8"], t["p8"], atol=1e-7) and np.allclose(d["cell"], t["cell"]) for d, t in zip(pairs, t0)))
        part = read_pairs(os.path.join(in_dir, "train.xyz"), masses_z, 2, 3)
        report("read_pairs with a first pair and a count gives exactly those pairs", len(part) == 3 and all(np.array_equal(a["q0"], b["q0"]) for a, b in zip(part, pairs[2:5])))
        frames = list(ase.io.iread(os.path.join(in_dir, "val.xyz"), index=":", format="extxyz"))

        def changed(name, change):
            """A copy of the made-up input in which val.xyz is changed (its manifest is brought up to date unless told otherwise)."""
            folder = os.path.join(tmp, name)
            os.makedirs(folder)
            for s in ("train", "test"):
                with open(os.path.join(in_dir, f"{s}.xyz")) as f, open(os.path.join(folder, f"{s}.xyz"), "w") as g:
                    g.write(f.read())
            fr = [f.copy() for f in frames]
            keep_manifest = change(fr)
            ase.io.write(os.path.join(folder, "val.xyz"), fr, format="extxyz")
            man = json.load(open(os.path.join(in_dir, "manifest.json")))
            if not keep_manifest:
                man["sha256"]["val.xyz"], man["frames"]["written"]["val"] = sha256(os.path.join(folder, "val.xyz")), len(fr)
            json.dump(man, open(os.path.join(folder, "manifest.json"), "w"))
            return folder

        def flip(fr):
            fr[5].set_momenta(-fr[5].get_momenta())

        def other_molecule(fr):
            fr[3].numbers[0] = 8

        def cold(fr):                                       # a pair that hardly moves: still a pair (the momentum tolerance is not relative)
            for f in fr[:2]:
                f.set_momenta(f.get_momenta() * 1e-6)
                f.arrays["future_momenta"] = f.arrays["future_momenta"] * 1e-6

        def nudged(fr):                                     # one coordinate of one input moved by 1e-6 A, the manifest left as it was
            pos = fr[0].get_positions(); pos[0, 0] += 1e-6; fr[0].set_positions(pos)
            return True
        report("a pair whose second frame is not the time-reversed copy stops the pass over the input, wherever it is in the file (here the last pair)",
               refuses(lambda: check_input(changed("bad1", flip), masses_z, log=log), "frame 5 is not the time-reversed copy of frame 4"))
        report("a pair whose two frames are not the same molecule stops it", refuses(lambda: check_input(changed("bad2", other_molecule), masses_z, log=log), "not the same molecule and box"))
        report("an odd number of frames stops it", refuses(lambda: check_input(changed("bad3", lambda fr: fr.pop() and None), masses_z, log=log), "odd number of frames"))
        report("an input file that is not the one its manifest describes stops it", refuses(lambda: check_input(changed("bad4", nudged), masses_z, log=log), "another sha256"))
        try:
            cold_ok = check_input(changed("cold", cold), masses_z, log=log)[0]["val"] == 3
        except AssertionError:
            cold_ok = False
        report("a pair that hardly moves (momenta a million times smaller) is accepted as a pair", cold_ok)

        # ---- look 1 on made-up numbers
        fine, none = np.full(100, 4e-9), np.full(100, -1)
        one = fine.copy(); one[7] = 0.4
        run25 = fine.copy(); run25[:25] = 0.4               # a hot reference run: 25 pairs in a row far off
        near = fine.copy(); near[3], near[4] = 9e-5, 1.1e-4
        dead = none.copy(); dead[:25] = 16
        most = none.copy(); most[:51] = 0
        gone = np.where(most >= 0, np.nan, fine)
        report("the 8 fs check: agreement to the rounding passes; a typical pair 2e-5 A off stops; momenta 2e-4 off stop; one pair, or a run of 25 pairs, in 100 far "
               "off is named and does not stop; a pair 1.1e-4 A off is above the single-pair limit and one 9e-5 A off is not; 25 trajectories in 100 that are not a "
               "number do not stop, 51 do",
               judge(fine, fine, none)[0] == [] and len(judge(fine + 2e-5, fine, none)[0]) == 1 and len(judge(fine, fine + 2e-4, none)[0]) == 1
               and judge(one, fine, none)[0] == [] and list(judge(one, fine, none)[1]) == [7] and judge(run25, fine, none)[0] == [] and list(judge(run25, fine, none)[1]) == list(range(25))
               and list(judge(near, fine, none)[1]) == [4] and judge(fine, fine, dead)[0] == [] and len(judge(gone, gone, most)[0]) == 1 and "more than half" in judge(gone, gone, most)[0][0])

        # ---- compute in blocks of 3 pairs; a start that was stopped inside a split, then started again
        fake = Fake()
        compute(fake, in_dir, work, masses_z, 3, {"train": 3}, hashes, made_with=made, splits=("train",), log=log)
        report("a first start that got as far as one block: one block file, 65 calls of the pool (the energy of the start, then 64 pieces)",
               sorted(os.listdir(work)) == ["train_00000.npz"] and fake.calls == 65 and fake.steps == 3 * 256 and fake.states == 3 * 65)
        compute(fake, in_dir, work, masses_z, 3, n_pairs, hashes, made_with=made, log=log)
        report("the second start computes only what is missing (5 more blocks) and leaves the finished block alone",
               fake.calls == 6 * 65 and fake.steps == 256 * 15 and sum("not computed again" in l for l in quiet) == 1 and len(os.listdir(work)) == 6)
        z = load_block(block_path(work, "train", 1))
        report("the block after the one that was skipped holds the right pairs and states (pair 4 of train at 4, 16, 32 and 64 fs), and its 8 fs check is zero "
               "up to the rounding of the file", len(z["numbers"]) == 3 and (z["numbers"][1] == t0[4]["numbers"]).all() and z["first_pair"] == 3
               and all(np.allclose(z["states"][T][0][1], t0[4][f"s{T}"][0], atol=1e-7) and np.allclose(z["states"][T][1][1], t0[4][f"s{T}"][1], atol=1e-7) for T in (4, 16, 32, 64))
               and z["check_dq_A"].max() < 1e-7 and z["check_dp_relative"].max() < 1e-6 and np.median(z["check_moved_A"]) > 0.01)
        m4 = ase.Atoms(numbers=t0[4]["numbers"]).get_masses()
        e_true = [stub_energy(t0[4]["q0"])] + [stub_energy(verlet(stub_forces, t0[4]["q0"], t0[4]["p0"], m4, int(T / RAW_FS), dt)[0]) for T in (4, 8, 16, 32, 64)]
        change = energy_change(z["e_pot_eV"], z["e_kin_eV"], z["counts"])
        far = np.sqrt(((t0[4]["s64"][0] - t0[4]["q0"]) ** 2).sum(-1)).max()
        report("the block holds the potential energy at every fs from 0 to 64 (looked at 0, 4, 8, 16, 32 and 64 fs), the change of the total energy since the start "
               "(against a separate calculation), the furthest atom's distance from its start and half the box height",
               z["e_pot_eV"].shape == (3, 65) and z["movement_A"].shape == (3, 64) and change.shape == (3, 64)
               and np.allclose(z["e_pot_eV"][1][[0, 4, 8, 16, 32, 64]], e_true, atol=1e-6) and abs(z["e_kin_eV"][1, 0] - a_kinetic(t0[4]["numbers"], t0[4]["p0"])) < 1e-6
               and np.allclose(change[1][[3, 7, 15, 31, 63]], [t0[4]["change"][T] for T in (4, 8, 16, 32, 64)], atol=1e-4)
               and abs(change[1][STRIDES_AT[9]] - t0[4]["change"][9]) < 1e-4 and abs(z["movement_A"][1, -1] - far) < 1e-7
               and abs(z["half_height_A"][1] - 100.5) < 1e-9 and (z["failed_at_fs"] == -1).all())
        report("the change of the total energy: 0.03 eV more in a molecule of 3 atoms is 10 meV per atom",
               np.allclose(energy_change(np.array([[1.0, 1, 1, 1, 1, 1.02]]), np.array([[2.0, 2, 2, 2, 2, 2.01]]), [3]), [[0, 0, 0, 0, 10.0]]))

        # ---- blocks that do not belong to the run are refused when they would be skipped
        def again(**kw):
            a = dict(exact=Fake(), in_dir=in_dir, work=work, masses_z=masses_z, block=3, n_pairs=n_pairs, hashes=hashes, made_with=made, log=log)
            a.update(kw)
            compute(**a)
        report("existing blocks are refused if the block size is another one, if the input file is another one, or if they were made with another dynamics",
               refuses(lambda: again(block=4), "does not belong to this run") and refuses(lambda: again(hashes={s: "0" * 64 for s in SPLITS}), "another input file")
               and refuses(lambda: again(made_with=MADE_WITH), "not with"))
        report("the look at existing blocks before any worker is started: the six blocks belong to the run; with another block size it refuses",
               verify_existing(in_dir, work, masses_z, 3, n_pairs, hashes, made_with=made, log=log) == 6
               and refuses(lambda: verify_existing(in_dir, work, masses_z, 4, n_pairs, hashes, made_with=made, log=log), "does not belong to this run")
               and load_block(block_path(work, "val", 0))["limits"] == LIMITS)

        # ---- the data sets
        check = write_all(in_dir, work, out_root, masses_z, 3, n_pairs, hashes, made_with=made, log=log)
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
            good &= man["left_out"] == [] and man["input_sha256"]["val.xyz"] == hashes["val"] and man["exact_dynamics"] == made and man["pairs"] == n_of
            good &= man["limits_of_the_8_fs_check"] == LIMITS and man["loosest_limits_any_block_was_computed_with"] == LIMITS
            far = max(np.sqrt(((t[f"s{S}"][0] - t["q0"]) ** 2).sum(-1)).max() for t in truth["train"])
            good &= abs(man["furthest_atom_from_its_start_A"]["train"]["largest"] - far) < 1e-7
            good &= abs(man["total_energy_against_the_start_meV_per_atom"]["val"]["largest"] - max(abs(t["change"][S]) for t in truth["val"])) < 1e-4
        report("the four data sets: same molecules, boxes, order and arrays as the 8 fs file; forward frames keep the authors' input and get the exact state at "
               "their step length as target; reversed frames start from that state with reversed momenta and exact dynamics takes them to their target; manifest with "
               "hashes, the furthest atom and the energy at its own step length; no partial folder is left", good)
        report("the forward frames of every step length start from the same states as text (species, position and momentum columns of the first frame of every file)",
               all(first_frame_text(os.path.join(out_root, f"organic{S}", f"{s}.xyz")) == first_frame_text(os.path.join(in_dir, f"{s}.xyz")) for S in STRIDES for s in SPLITS))
        report("a second call refuses to write over the data sets", refuses(lambda: write_all(in_dir, work, out_root, masses_z, 3, n_pairs, hashes, made_with=made, log=log), "nothing is overwritten"))

        # ---- the state every 1 fs: any step length can be written later from the same blocks, with no new dynamics
        z = load_block(block_path(work, "train", 1))
        report("a block holds the state at every fs from 1 to 64, and the states at 1, 9 and 11 fs are those of one uninterrupted run",
               sorted(z["states"]) == list(range(1, 65))
               and all(np.allclose(z["states"][T][0][1], t0[4][f"s{T}"][0], atol=1e-7) and np.allclose(z["states"][T][1][1], t0[4][f"s{T}"][1], atol=1e-7) for T in (1, 9, 11)))
        calls_before, more = fake.calls, os.path.join(tmp, "more_steps")
        os.makedirs(more)
        write_all(in_dir, work, more, masses_z, 3, n_pairs, hashes, made_with=made, log=log, strides=(1, 9, 64))
        good = sorted(os.listdir(more)) == ["organic1", "organic64", "organic9"] and fake.calls == calls_before
        for S in (1, 9, 64):
            man = json.load(open(os.path.join(more, f"organic{S}", "manifest.json")))
            good &= man["step_fs"] == S and man["written_together_with_the_step_lengths_fs"] == [1, 9, 64] and man["frames"] == {s_: 2 * n_of[s_] for s_ in SPLITS}
            for split in SPLITS:
                fr = list(ase.io.iread(os.path.join(more, f"organic{S}", f"{split}.xyz"), index=":", format="extxyz"))
                good &= len(fr) == 2 * n_of[split]
                for k, t in enumerate(truth[split]):
                    a, b = unscale(fr[2 * k], masses_z), unscale(fr[2 * k + 1], masses_z)
                    good &= np.allclose(a[4], t[f"s{S}"][0], atol=1e-7) and np.allclose(a[5], t[f"s{S}"][1], atol=1e-7) and np.array_equal(a[2], t["q0"].round(8))
                    good &= np.allclose(b[2], t[f"s{S}"][0], atol=1e-7) and np.allclose(b[3], -t[f"s{S}"][1], atol=1e-7) and np.allclose(b[4], t["q0"], atol=1e-7)
        s1 = unscale(next(ase.io.iread(os.path.join(more, "organic1", "train.xyz"), index=":1", format="extxyz")), masses_z)
        s64 = unscale(next(ase.io.iread(os.path.join(more, "organic64", "train.xyz"), index=":1", format="extxyz")), masses_z)
        report("other step lengths (1, 9 and 64 fs) written afterwards into another folder from the same blocks: no call of the dynamics, the targets are the "
               "states of one uninterrupted run at each step length, the three sets differ, and each manifest names its step length",
               good and not np.allclose(s1[4], s64[4], atol=1e-3) and np.array_equal(s1[2], s64[2]))
        report("writing refuses a step length that is not kept, one given twice, none at all, and an output folder that is the input folder",
               refuses(lambda: write_all(in_dir, work, os.path.join(tmp, "x1"), masses_z, 3, n_pairs, hashes, made_with=made, log=log, strides=(4, 65)), "each one of the kept times")
               and refuses(lambda: write_all(in_dir, work, os.path.join(tmp, "x1"), masses_z, 3, n_pairs, hashes, made_with=made, log=log, strides=(4, 4)), "each once")
               and refuses(lambda: write_all(in_dir, work, os.path.join(tmp, "x1"), masses_z, 3, n_pairs, hashes, made_with=made, log=log, strides=()), "each once")
               and refuses(lambda: write_all(os.path.join(more, "organic8"), work, more, masses_z, 3, n_pairs, hashes, made_with=made, log=log, strides=(8,)), "is the input folder")
               and not os.path.exists(os.path.join(tmp, "x1")))
        old_w = os.path.join(tmp, "old_version_work")
        os.makedirs(old_w)
        with np.load(block_path(work, "train", 0)) as f:
            arrays = {k: f[k] for k in f.files}
        arrays["pieces"] = np.array(((4, 16), (8, 16), (16, 32), (32, 64), (64, 128)))
        np.savez(block_path(old_w, "train", 0), **arrays)
        report("a block computed in the five pieces of the earlier version is refused before anything is computed or written",
               refuses(lambda: verify_existing(in_dir, old_w, masses_z, 3, n_pairs, hashes, made_with=made, log=log), "other pieces"))

        # ---- a block that was changed after it was computed is refused at writing; so is a missing block
        def new_run(name, exact, block=4, limits=LIMITS, n=None, source=None):
            w, o = os.path.join(tmp, name + "_work"), os.path.join(tmp, name + "_out")
            os.makedirs(w); os.makedirs(o)
            compute(exact, source or in_dir, w, masses_z, block, n or n_pairs, hashes if source is None else check_input(source, masses_z, log=log)[1], limits=limits, made_with=made, log=log)
            return w, o
        w5, o5 = new_run("tamper", Fake())
        with np.load(block_path(w5, "val", 0)) as f:
            arrays = {k: f[k] for k in f.files}
        arrays["q0"] = arrays["q0"] + 1e-8
        np.savez(block_path(w5, "val", 0), **arrays)
        report("a block whose stored start is not the frame of the input (changed by 1e-8 A) stops the writing before any folder is made",
               refuses(lambda: write_all(in_dir, w5, o5, masses_z, 4, n_pairs, hashes, made_with=made, log=log), "is not pair 0 of the input file") and os.listdir(o5) == [])
        os.rename(block_path(w5, "val", 0), block_path(w5, "val", 0) + ".away")
        report("a missing block stops the writing before any folder is made",
               refuses(lambda: write_all(in_dir, w5, o5, masses_z, 4, n_pairs, hashes, made_with=made, log=log), "the blocks are not complete") and os.listdir(o5) == [])

        # ---- a dynamics that is not the authors'
        def off(by):
            return lambda self, states, n_raw, Q, P, E: ([q + by for q in Q], P, E) if n_raw else (Q, P, E)
        w2 = os.path.join(tmp, "off_work")
        os.makedirs(w2)
        stopped = refuses(lambda: compute(Fake(off(1e-4)), in_dir, w2, masses_z, 4, n_pairs, hashes, made_with=made, log=log), "The computing stops here", CheckFailed)
        left = sorted(os.listdir(w2))
        report("a dynamics whose 8 fs state is 0.0002 A per coordinate off the authors' target stops the computing at the first block: no block file, the numbers "
               "kept under a name starting with rejected_", stopped and len(left) == 1 and left[0].startswith("rejected_train_00000_") and left[0].endswith(".npz"))
        loose = {"typical_A": 1.0, "largest_A": 1.0, "typical_momentum": 1.0}

        def val_only(self, states, n_raw, Q, P, E):         # every state of the validation split is off (its 3 pairs are the only call of 3 states in blocks of 5)
            return ([q + 1e-3 for q in Q], P, E) if len(states) == 3 and n_raw else (Q, P, E)
        w3, o3 = new_run("valoff", Fake(val_only), block=5, limits=loose)
        report("a dynamics that is wrong for the validation split only, computed with loose limits, is refused at writing with the usual limits, and the message "
               "names the split", refuses(lambda: write_all(in_dir, w3, o3, masses_z, 5, n_pairs, hashes, made_with=made, log=log), "8 fs check, val", CheckFailed) and os.listdir(o3) == [])

        def one_block(self, states, n_raw, Q, P, E):        # the second block of train (its 2 pairs are the only call of 2 states in blocks of 5) is 5e-5 A off:
            return ([q + 5e-5 / np.sqrt(3) for q in Q], P, E) if len(states) == 2 and n_raw else (Q, P, E)   # above the typical limit, below the single-pair limit
        w4, o4 = new_run("oneblock", Fake(one_block), block=5, limits=loose)
        refused = refuses(lambda: write_all(in_dir, w4, o4, masses_z, 5, n_pairs, hashes, made_with=made, log=log), "8 fs check, train, pairs 5 to 6", CheckFailed) and os.listdir(o4) == []
        write_all(in_dir, w4, o4, masses_z, 5, n_pairs, hashes, limits=loose, made_with=made, log=log)
        man = json.load(open(os.path.join(o4, "organic4", "manifest.json")))
        report("one block 5e-5 A off (its typical pair above the limit, no single pair above the single-pair limit, the split's typical pair fine), computed with loose "
               "limits: refused at writing with the usual limits, and the message names the block; written only with the loose limits, which the manifest then shows",
               refused and load_block(block_path(w4, "train", 1))["limits"] == loose and man["limits_of_the_8_fs_check"] == loose
               and man["loosest_limits_any_block_was_computed_with"] == loose)

        # ---- single odd pairs: flagged, the computing goes on, the writing waits for a person
        big = {"train": 60, "val": 2, "test": 2}
        big_dir = os.path.join(tmp, "big")
        big_truth = made_up(big_dir, big)

        def one_far(self, states, n_raw, Q, P, E):          # pair 10 of the 60 training pairs lands 0.4 A off at every time
            if len(states) == 60 and n_raw:
                Q[10] = Q[10] + 0.4 / np.sqrt(3)
            return Q, P, E
        w6, o6 = new_run("far", Fake(one_far), block=60, n=big, source=big_dir)
        h6 = check_input(big_dir, masses_z, log=log)[1]
        refused = refuses(lambda: write_all(big_dir, w6, o6, masses_z, 60, big, h6, made_with=made, log=log), "train, pair 10", CheckFailed) and os.listdir(o6) == []
        write_all(big_dir, w6, o6, masses_z, 60, big, h6, made_with=made, leave_out_at_most=1, log=log)
        man = json.load(open(os.path.join(o6, "organic16", "manifest.json")))
        fr = list(ase.io.iread(os.path.join(o6, "organic64", "train.xyz"), index=":", format="extxyz"))
        report("one pair in 60 whose 8 fs state is 0.4 A off: the block is computed and saved, the writing is refused and names the pair; with --leave_out_at_most 1 "
               "the pair is left out of all four data sets (118 instead of 120 frames), listed in the manifest, and the pair after it follows the pair before it",
               refused and all(json.load(open(os.path.join(o6, f"organic{S}", "manifest.json")))["frames"]["train"] == 118 for S in STRIDES) and len(fr) == 118
               and len(man["left_out"]) == 1 and man["left_out"][0]["pair"] == 10 and man["left_out"][0]["split"] == "train" and man["pairs"]["train"] == 59
               and man["check_8_fs_against_the_authors_target"]["train"]["pairs_above_the_single_pair_limit"] == [10]
               and np.array_equal(fr[18].get_positions(), list(ase.io.iread(os.path.join(big_dir, "train.xyz"), index=":", format="extxyz"))[18].get_positions())
               and np.allclose(fr[20].get_positions(), big_truth["train"][11]["q0"], atol=1e-7) and np.allclose(unscale(fr[20], masses_z)[4], big_truth["train"][11]["s64"][0], atol=1e-7))

        def nan_at_16(self, states, n_raw, Q, P, E):        # pair 5 of the 60 gives a value that is not a number in the piece that ends at 16 fs
            if len(states) == 60 and self.calls == 17:      # call 1 is the energy of the start, call 1 + t the piece that ends at t fs
                Q[5] = Q[5] * np.nan
            return Q, P, E
        nan_fake = Fake(nan_at_16)
        w7, o7 = new_run("nan", nan_fake, block=60, n=big, source=big_dir)
        z = load_block(block_path(w7, "train", 0))
        refused = refuses(lambda: write_all(big_dir, w7, o7, masses_z, 60, big, h6, made_with=made, log=log), "not a number by 16 fs", CheckFailed) and os.listdir(o7) == []
        write_all(big_dir, w7, o7, masses_z, 60, big, h6, made_with=made, leave_out_at_most=1, log=log)
        man = json.load(open(os.path.join(o7, "organic4", "manifest.json")))
        report("one trajectory in 60 that gives a value that is not a number by 16 fs: it is not sent to the dynamics again (59 states in the 48 pieces after it), "
               "the block is saved with the time, the writing is refused and names the pair; with --leave_out_at_most 1 it is left out of all four data sets, "
               "the 4 fs set included", z["failed_at_fs"][5] == 16 and (np.delete(z["failed_at_fs"], 5) == -1).all() and np.isfinite(z["states"][15][0][5]).all()
               and np.isnan(z["states"][16][0][5]).all() and np.isnan(z["states"][17][0][5]).all() and np.isnan(z["states"][64][1][5]).all()
               and nan_fake.states == 60 * 17 + 59 * 48 + (2 + 2) * 65 and refused
               and man["frames"]["train"] == 118 and man["left_out"][0]["pair"] == 5 and "not a number by 16 fs" in man["left_out"][0]["reason"])

        def many_nan(self, states, n_raw, Q, P, E):
            if len(states) == 60 and n_raw:
                for i in range(31):
                    P[i] = P[i] * np.nan
            return Q, P, E

        def no_start_energy(self, states, n_raw, Q, P, E):  # the potential energy of start 7 of the 60 is not a number
            if len(states) == 60 and n_raw == 0:
                E[7] = float("nan")
            return Q, P, E
        e0_fake = Fake(no_start_energy)
        w10, o10 = new_run("e0", e0_fake, block=60, n=big, source=big_dir)
        z = load_block(block_path(w10, "train", 0))
        report("a start whose potential energy is not a number is marked at 0 fs, never advanced (59 states in all 64 pieces) and stops the writing",
               z["failed_at_fs"][7] == 0 and np.isnan(z["states"][1][0][7]).all() and np.isnan(z["states"][4][0][7]).all() and e0_fake.states == 60 + 59 * 64 + (2 + 2) * 65
               and refuses(lambda: write_all(big_dir, w10, o10, masses_z, 60, big, h6, made_with=made, log=log), "not a number by 0 fs", CheckFailed) and os.listdir(o10) == [])
        w8 = os.path.join(tmp, "manynan_work")
        os.makedirs(w8)
        report("31 trajectories in 60 that are not a number (more than half) stop the computing at that block",
               refuses(lambda: compute(Fake(many_nan), big_dir, w8, masses_z, 60, big, h6, made_with=made, log=log), "not a number (more than half)", CheckFailed)
               and all(f.startswith("rejected_") for f in os.listdir(w8)))

        # ---- an atom that moves more than half the box height
        tiny = os.path.join(tmp, "tiny")
        made_up(tiny, {"train": 2, "val": 2, "test": 2}, box=lambda k: np.diag([0.2, 201.0, 202.0]) if k == 1 else np.diag([200.0, 201.0, 202.0]))
        n9 = {"train": 2, "val": 2, "test": 2}
        w9, o9 = new_run("tiny", Fake(), block=2, n=n9, source=tiny)
        h9 = check_input(tiny, masses_z, log=log)[1]
        report("a pair in which an atom moves further than half the box height (made up: a box 0.2 A high) is flagged with the time and stops the writing",
               refuses(lambda: write_all(tiny, w9, o9, masses_z, 2, n9, h9, made_with=made, log=log), "more than half the box height (0.10 A)", CheckFailed) and os.listdir(o9) == [])
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/organic8")
    ap.add_argument("--out_root", default="data", help="the data sets are written to <out_root>/organic<step>")
    ap.add_argument("--work", default="data/organic_strides_work", help="the saved blocks and the workers' logs")
    ap.add_argument("--config", default="configs/flashmd_organic8_scratch.yaml", help="the training config whose masses scale the targets")
    ap.add_argument("--block", type=int, default=500, help="pairs per block")
    ap.add_argument("--limit_typical_A", type=float, default=LIMITS["typical_A"], help="8 fs check: largest accepted difference of the typical pair of a block or split")
    ap.add_argument("--limit_largest_A", type=float, default=LIMITS["largest_A"], help="8 fs check: a pair above this is flagged")
    ap.add_argument("--limit_typical_momentum", type=float, default=LIMITS["typical_momentum"], help="8 fs check: the same for the momenta, relative to their size")
    ap.add_argument("--pair_tol_A", type=float, default=PAIR_TOL["A"], help="how well frame 2k+1 has to be the time-reversed copy of frame 2k, positions")
    ap.add_argument("--pair_tol_momentum", type=float, default=PAIR_TOL["momentum"], help="the same for the momenta (ASE units)")
    ap.add_argument("--leave_out_at_most", type=int, default=0, help="write the data sets without the flagged pairs if there are at most this many")
    ap.add_argument("--strides", default=",".join(str(S) for S in STRIDES), help="the step lengths to write, whole fs from 1 to 64, for example 1,4,8,9")
    ap.add_argument("--worker_python", default="/storage3/lauren/code/flashmd/.venv/bin/python")
    ap.add_argument("--worker_gpus", default="", help="the graphics cards for the workers, for example 0,1,2,3,4 (no default: other people use the nodes)")
    ap.add_argument("--workers_per_gpu", type=int, default=3)
    ap.add_argument("--timing", type=int, default=0, help="a sample of this many pairs spread over the three files: print the rate and the three looks, write nothing")
    ap.add_argument("--timing_hottest", type=int, default=0, help="with --timing: also this many of the hottest starts of the whole input")
    ap.add_argument("--compute_only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    assert args.block > 0 and args.timing >= 0 and args.timing_hottest >= 0 and args.leave_out_at_most >= 0
    if args.timing_hottest and not args.timing:
        sys.exit("--timing_hottest is an addition to --timing")
    masses_z = masses_from_config(args.config)
    limits = {"typical_A": args.limit_typical_A, "largest_A": args.limit_largest_A, "typical_momentum": args.limit_typical_momentum}
    tol = {"A": args.pair_tol_A, "momentum": args.pair_tol_momentum}
    try:
        strides = parse_strides(args.strides)
    except ValueError as e:
        ap.error(str(e))
    if not args.timing and not args.compute_only:
        finals = [os.path.join(args.out_root, f"organic{S}") for S in strides]
        if any(os.path.realpath(d) == os.path.realpath(args.in_dir) for d in finals):
            sys.exit(f"--strides holds a step length whose folder in {args.out_root} is the input folder {args.in_dir}: give another --out_root. Nothing is written")
        if any(os.path.exists(d) for d in finals):
            partial = sorted(d for d in os.listdir(args.out_root) if ".partial_" in d and d.startswith("organic"))
            sys.exit("nothing is overwritten. Of the data sets asked for these exist: " + ", ".join(d for d in finals if os.path.exists(d))
                     + "; these do not: " + (", ".join(d for d in finals if not os.path.exists(d)) or "none")
                     + ("; folders of a writing that did not finish its renames or was stopped: " + ", ".join(partial) if partial else ""))
    print(f"limits of the 8 fs check: {limits}; pairs have to be pairs to {tol}; code version {code_version()}", flush=True)
    n_pairs, hashes, atoms, temps = check_input(args.in_dir, masses_z, tol)          # before anything is computed
    os.makedirs(args.work, exist_ok=True)
    missing = [(s, b) for s in SPLITS for b in range(0, n_pairs[s], args.block) if not os.path.exists(block_path(args.work, s, b // args.block))]
    if not args.timing:
        verify_existing(args.in_dir, args.work, masses_z, args.block, n_pairs, hashes, MADE_WITH, tol)   # before any worker is started
    exact = None
    if args.timing or missing:
        if not args.worker_gpus:
            sys.exit(f"{len(missing)} block(s) are still to be computed: name the graphics cards for the workers with --worker_gpus (for example 0,1,2,3,4)")
        from eval.rollout_error_organic import Exact
        gpus = [int(g) for g in args.worker_gpus.split(",")]
        logs = os.path.join(args.work, f"workers_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(logs)                                   # one folder of worker logs per start of the script
        # one state per job (the worker takes its states one after the other anyway): no worker waits while another holds several states
        exact = Exact(args.worker_python, gpus, args.workers_per_gpu, logs, chunk=1, timeout=3600.0)
    else:
        print("every block is there: no worker is started", flush=True)
    try:
        if args.timing:
            chosen = sample_for_timing(n_pairs, temps, args.timing, args.timing_hottest)
            pairs, where = [], []
            for split in SPLITS:
                want = set(chosen[split])
                if not want:
                    continue
                for k, d in enumerate(iter_pairs(os.path.join(args.in_dir, f"{split}.xyz"), masses_z, tol)):
                    if k in want:
                        pairs.append(d)
                        where.append((split, k))
                    if k >= chosen[split][-1]:
                        break
            T = np.array([temps[split][k] for split, k in where])
            t0 = time.time()
            res = advance(exact, pairs)
            seconds = time.time() - t0
            dq, moved, dp = compare_8fs(pairs, res["states"])
            z = {"check_dq_A": dq, "check_moved_A": moved, "check_dp_relative": dp, "movement_A": movement(pairs, res["states"]), "e_pot_eV": res["e_pot"], "e_kin_eV": res["e_kin"],
                 "counts": np.array([len(d["numbers"]) for d in pairs]), "half_height_A": np.array([half_height(d["cell"]) for d in pairs]), "failed_at_fs": res["failed_at"]}
            steps, total = len(pairs) * STEPS_PER_PAIR, sum(n_pairs.values())
            print(f"timing: {len(pairs)} pairs: {args.timing} spread over the three files and the {args.timing_hottest} hottest starts of the input "
                  f"({z['counts'].mean():.1f} atoms per molecule; the training file has {atoms['train']:.1f}); temperatures of the sample from {T.min():.0f} to {T.max():.0f} K, "
                  f"typical {np.median(T):.0f} K", flush=True)
            print(f"timing: {steps} steps of exact dynamics in {seconds:.0f} s: {steps / seconds:.0f} a second on cards {args.worker_gpus}", flush=True)
            print(f"timing: {block_line(z)}", flush=True)
            change, far = np.abs(energy_change(z["e_pot_eV"], z["e_kin_eV"], z["counts"])), z["movement_A"]
            for t_fs in SHOWN:
                j = STRIDES_AT[t_fs]
                print(f"timing: at {t_fs} fs: furthest atom from its start typical {np.nanmedian(far[:, j]):.3f} A, largest {np.nanmax(far[:, j]):.3f} A; "
                      f"total energy against the start typical {np.nanmedian(change[:, j]):.4f}, largest {np.nanmax(change[:, j]):.4f} meV per atom", flush=True)
            hot = np.argsort(-T)[:10]                       # the ten hottest of the sample, one line each: the raw numbers where things are most likely to go wrong
            for i in hot:
                print(f"timing: {where[i][0]}, pair {where[i][1]} ({formula(pairs[i]['numbers'])}, {T[i]:.0f} K): 8 fs state {dq[i]:.2e} A from the authors' target; "
                      f"at 64 fs the furthest atom is {far[i, -1]:.2f} A from its start and the total energy differs by {change[i, -1]:.3f} meV per atom", flush=True)
            print(f"timing: all {total} pairs need {total * STEPS_PER_PAIR} steps: about {estimate_hours(total, steps / seconds):.1f} hours at this rate", flush=True)
            why, _ = judge(dq, dp, res["failed_at"], limits)
            r = {"dq": dq, "failed_at": res["failed_at"], "move": z["movement_A"], "half": z["half_height_A"], "counts": z["counts"], "formula": [formula(d["numbers"]) for d in pairs]}
            flagged = flag_pairs("the sample", r, limits)
            for f in flagged:
                print(f"timing: FLAGGED {where[f['pair']][0]}, pair {where[f['pair']][1]} ({f['formula']}, {T[f['pair']]:.0f} K): {f['reason']}", flush=True)
            if why or flagged:
                print("timing: NOT as expected: " + ("; ".join(why) if why else f"{len(flagged)} pair(s) flagged") + ". To be understood before the long run is started", flush=True)
                sys.exit(3)
            print("timing: the 8 fs states agree with the authors' targets within the limits and no pair is flagged", flush=True)
            return
        compute(exact, args.in_dir, args.work, masses_z, args.block, n_pairs, hashes, limits, MADE_WITH, tol)
    except CheckFailed as e:
        print(f"STOPPED BY A CHECK: {e}", flush=True)
        sys.exit(3)
    finally:
        if exact is not None:
            exact.close()
    if args.compute_only:
        print("every block is computed; nothing is written (--compute_only)", flush=True)
        return
    try:
        write_all(args.in_dir, args.work, args.out_root, masses_z, args.block, n_pairs, hashes, limits, MADE_WITH, args.leave_out_at_most, tol, strides=strides)
    except CheckFailed as e:
        print(f"STOPPED BY A CHECK: {e}", flush=True)
        sys.exit(3)
    print(f"the data sets for {list(strides)} fs are written in {args.out_root}", flush=True)


if __name__ == "__main__":
    main()
