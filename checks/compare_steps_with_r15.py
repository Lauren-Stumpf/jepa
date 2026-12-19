"""
The check "that costs nothing" of the one set of organic models (experiments/R12/card.md): the 1, 8, 9, 11, 12 and
15 fs sets written from the single run of 19 Dec (data/organic_steps/organic<S>) against the sets the vibration chat
wrote on 11 Dec from a separate run of the same dynamics (data/r15/organic<S>). Reads only; writes nothing.

Every pair is stored as two frames: the forward frame (input: the authors' starting state; target: the computed state
one step later) and its time-reversed copy (input: that computed state with the momenta turned round; target: the
starting state with the momenta turned round). So between two runs of the dynamics:
  - the forward frames' inputs and the reversed copies' targets hold the authors' numbers and must be the same in both
    files (the inputs exactly; the targets to the rounding of the files, 1e-7 A and 1e-7 of the momenta's size here,
    because a target is stored as a mass-scaled difference from the frame's own input);
  - the forward frames' targets and the reversed copies' inputs hold the computed state, and differ by what the two
    runs differ by. This is measured as the data script measures a pair against the authors' 8 fs target: per frame,
    the root mean square over the atoms of how far apart the positions are (A), and the same for the momenta as a part
    of the root mean square momentum. Reported: the typical frame (the median), the largest, and the frames over the
    single-frame limit with their pair numbers (as counted in the 11 Dec file, from 0).
For every split and step it goes through the two files frame by frame (the 11 Dec files hold every pair; pairs left
out of the new sets are skipped there, by the list in the new manifest). It reads the data files and the manifests and
writes nothing.
Limits, those of the data script's 8 fs check against the authors: the typical frame at most 1e-5 A and 1e-4 of the
momenta's size (--limit_typical_A, --limit_typical_momenta), a single frame at most 1e-4 A (--limit_largest_A).
Exit code 0 when the authors' numbers are the same in both files, no value is not a number, and the limits hold in
every set; 1 otherwise.
  python checks/compare_steps_with_r15.py                       # on the cluster, from the repository root
  python checks/compare_steps_with_r15.py --selftest
"""
import argparse
import json
import os
import sys

import numpy as np

STEPS = (1, 8, 9, 11, 12, 15)
SPLITS = ("train", "val", "test")


def left_out_pairs(manifest, split):
    return sorted(int(e["pair"]) for e in manifest.get("left_out", []) if e["split"] == split)


ROUNDING_A, ROUNDING_P = 1e-7, 1e-7      # what the authors' numbers may differ by after going through a stored target


def states(frame, sm):
    """The plain state a frame starts from and the plain state its target stands for: (q, p), (q', p')."""
    q, p = frame.positions, frame.get_momenta()
    return (q, p), (q + (frame.arrays["future_positions"] - q) / sm, frame.arrays["future_momenta"] * sm)


def apart(a, b):
    """How far two states are apart, as data/make_organic_strides.py measures a pair (compare_8fs): the root mean
    square over the atoms of the distance between the positions (A), and that of the momenta divided by the root mean
    square momentum of the second state."""
    (qa, pa), (qb, pb) = a, b
    dq = np.sqrt(((qa - qb) ** 2).sum(-1).mean())
    dp = np.sqrt(((pa - pb) ** 2).sum(-1).mean()) / max(np.sqrt((pb ** 2).sum(-1).mean()), 1e-12)
    return float(dq), float(dp)


def compare_split(new_path, old_path, skip_pairs, sqrt_m_of, limits):
    """Goes through the two files together. Frames 2k and 2k+1 of the old file are pair k (forward, reversed); pairs in
    skip_pairs are not in the new file. Returns a dict of numbers, or raises ValueError when the files cannot be
    lined up or hold a value that is not a number."""
    import ase.io
    new_it = ase.io.iread(new_path, index=":", format="extxyz")
    old_it = ase.io.iread(old_path, index=":", format="extxyz")
    skip = set(skip_pairs)
    n = 0
    exact_in = 0.0                       # forward inputs: must be exactly the same numbers
    same_A = same_p = 0.0                # reversed targets: the authors' start, to the rounding
    dq_all, dp_all, pair_of = [], [], [] # the computed state, per frame, and the pair each frame belongs to
    for k_old, old in enumerate(old_it):
        if k_old // 2 in skip:
            continue
        new = next(new_it, None)
        if new is None:
            raise ValueError(f"{new_path} ends at frame {n}, before the 11 Dec file does (its frame {k_old})")
        if len(new) != len(old) or not np.array_equal(new.numbers, old.numbers) or not np.array_equal(np.asarray(new.cell), np.asarray(old.cell)):
            raise ValueError(f"frame {n} of {new_path} and frame {k_old} of {old_path} are not the same molecule in the same box")
        sm = sqrt_m_of(new.numbers)[:, None]
        (start_n, end_n), (start_o, end_o) = states(new, sm), states(old, sm)
        if not all(np.isfinite(x).all() for x in (*start_n, *end_n, *start_o, *end_o)):
            raise ValueError(f"frame {n} of {new_path} or frame {k_old} of {old_path} holds a value that is not a number")
        if k_old % 2 == 0:               # forward: input from the authors, target computed
            exact_in = max(exact_in, float(np.abs(start_n[0] - start_o[0]).max()), float(np.abs(start_n[1] - start_o[1]).max()))
            dq, dp = apart(end_n, end_o)
        else:                            # reversed: input computed, target from the authors
            dq, dp = apart(start_n, start_o)
            same_A = max(same_A, float(np.linalg.norm(end_n[0] - end_o[0], axis=1).max()))
            same_p = max(same_p, apart(end_n, end_o)[1])
        dq_all.append(dq); dp_all.append(dp); pair_of.append(k_old // 2)
        n += 1
    if next(new_it, None) is not None:
        raise ValueError(f"{new_path} has more frames than the 11 Dec file has after leaving out {len(skip)} pair(s)")
    if n == 0:
        raise ValueError(f"{new_path}: no frame to compare")
    dq_all, dp_all, pair_of = np.array(dq_all), np.array(dp_all), np.array(pair_of)
    over = np.flatnonzero(dq_all > limits["largest_A"])
    return {"frames": n, "authors_inputs_largest_difference": exact_in, "authors_targets_A": same_A, "authors_targets_p": same_p,
            "A_typical": float(np.median(dq_all)), "A_largest": float(dq_all.max()), "A_largest_pair": int(pair_of[dq_all.argmax()]),
            "p_typical": float(np.median(dp_all)), "p_largest": float(dp_all.max()), "p_largest_pair": int(pair_of[dp_all.argmax()]),
            "pairs_over": sorted({int(k) for k in pair_of[over]}), "frames_over": int(len(over)),
            "frames_over_typical_limit": int((dq_all > limits["typical_A"]).sum())}


LIMITS = {"typical_A": 1e-5, "largest_A": 1e-4, "typical_momentum": 1e-4}      # those of data/make_organic_strides.py


def run(new_root, old_root, steps, limits=LIMITS, log=print):
    ok = True
    for S in steps:
        nd, od = os.path.join(new_root, f"organic{S}"), os.path.join(old_root, f"organic{S}")
        try:
            nm, om = json.load(open(os.path.join(nd, "manifest.json"))), json.load(open(os.path.join(od, "manifest.json")))
            masses = {int(z): float(m) for z, m in nm["masses"].items()}
            old_masses = {int(z): float(m) for z, m in om["masses"].items()}
        except (OSError, KeyError, ValueError) as e:
            log(f"{S} fs: a manifest cannot be read ({type(e).__name__}: {e}); not compared   <-- NOT AS EXPECTED"); ok = False
            continue
        if old_masses != masses:
            log(f"{S} fs: the two sets were written with different masses; not compared   <-- NOT AS EXPECTED"); ok = False
            continue
        table = np.zeros(max(masses) + 1); table[list(masses)] = np.sqrt([masses[z] for z in masses])
        for split in SPLITS:
            try:
                r = compare_split(os.path.join(nd, f"{split}.xyz"), os.path.join(od, f"{split}.xyz"), left_out_pairs(nm, split), lambda numbers: table[numbers], limits)
            except (ValueError, OSError, KeyError) as e:
                log(f"{S} fs, {split}: {type(e).__name__}: {e}   <-- NOT AS EXPECTED"); ok = False
                continue
            same = (r["authors_inputs_largest_difference"] == 0.0 and r["authors_targets_A"] <= ROUNDING_A and r["authors_targets_p"] <= ROUNDING_P)
            fine = same and r["A_typical"] <= limits["typical_A"] and r["p_typical"] <= limits["typical_momentum"] and r["frames_over"] == 0
            ok &= fine
            log(f"{S} fs, {split}: {r['frames']} frames ({len(left_out_pairs(nm, split))} pair(s) left out of the new set); the authors' states: "
                + (f"the same in both files (reversed targets within {r['authors_targets_A']:.1e} A)" if same else
                   f"DIFFER (forward inputs by up to {r['authors_inputs_largest_difference']:.2e}, reversed targets by up to "
                   f"{r['authors_targets_A']:.2e} A and {r['authors_targets_p']:.2e} of the momenta)")
                + f"; the computed state, new run against the run of 11 Dec: positions typical {r['A_typical']:.2e} A, largest {r['A_largest']:.2e} A (pair {r['A_largest_pair']}), "
                f"{r['frames_over_typical_limit']} frame(s) over {limits['typical_A']:.0e} A, {r['frames_over']} over {limits['largest_A']:.0e} A"
                + (f" (pairs {r['pairs_over'][:20]}{' and more' if len(r['pairs_over']) > 20 else ''})" if r["pairs_over"] else "")
                + f"; momenta typical {r['p_typical']:.2e} of their size, largest {r['p_largest']:.2e} (pair {r['p_largest_pair']})"
                f"{'' if fine else '   <-- NOT AS EXPECTED'}")
    log("the two runs agree within the limits in every set" if ok else "the two runs do NOT agree within the limits (lines marked above)")
    return ok


def selftest():
    import tempfile
    import ase
    import ase.io
    ok = True

    def check(text, cond):
        print(("PASS  " if cond else "FAIL  ") + text)
        return bool(cond)
    rng = np.random.default_rng(5)
    masses = {1: 1.008, 6: 12.011, 8: 15.999}
    with tempfile.TemporaryDirectory() as tmp:
        def write(root, S, shift_A=0.0, shift_pair=None, leave=(), told=None, masses_=masses, n_pairs=6, seed=1, start_shift=0.0, all_shift=0.0):
            """Six pairs per split, each as a forward frame and its reversed copy, as the data script writes them.
            shift_pair=(split, k): the computed state of that pair is moved by shift_A (one atom, x)."""
            r = np.random.default_rng(seed)
            d = os.path.join(tmp, root, f"organic{S}"); os.makedirs(d)
            for split in SPLITS:
                frames = []
                for k in range(n_pairs):
                    numbers = np.array([6, 1, 1, 8, 1][: 3 + k % 3])
                    sm = np.sqrt(np.array([masses[int(z)] for z in numbers]))[:, None]
                    q0, p0, q1, p1 = (r.normal(size=(len(numbers), 3)) for _ in range(4))
                    if k in leave:
                        continue
                    q0 = q0 + start_shift
                    if shift_pair == (split, k):
                        q1 = q1.copy(); q1[0, 0] += shift_A
                    q1 = q1 + np.array([all_shift, 0.0, 0.0])
                    for q, p, fq, fp in ((q0, p0, q1, p1), (q1, -p1, q0, -p0)):
                        a = ase.Atoms(numbers=numbers, positions=q, cell=np.eye(3) * 50, pbc=True); a.set_momenta(p)
                        a.arrays["future_positions"] = q + (fq - q) * sm; a.arrays["future_momenta"] = fp / sm
                        frames.append(a)
                ase.io.write(os.path.join(d, f"{split}.xyz"), frames, format="extxyz")
            lo = [{"split": s, "pair": k, "reason": "made up"} for s in SPLITS for k in (leave if told is None else told)]
            json.dump({"masses": {str(z): m for z, m in masses_.items()}, "left_out": lo}, open(os.path.join(d, "manifest.json"), "w"))
        quiet = lambda *a: None   # noqa: E731
        write("old", 1); write("new", 1)
        said = []
        ok &= check("two sets with the same numbers agree", run(f"{tmp}/new", f"{tmp}/old", (1,), log=said.append))
        ok &= check("and the line gives the frames and says the inputs are identical", "12 frames" in said[0] and "the same in both files" in said[0])
        # one atom of a 5-atom molecule (validation pair 2 has 3 + 2 % 3 = 5 atoms) moved by d: root mean square over the atoms d / sqrt(5)
        write("old", 8); write("new", 8, shift_A=3e-4 * np.sqrt(5), shift_pair=("val", 2))
        said = []
        res = run(f"{tmp}/new", f"{tmp}/old", (8,), log=said.append)
        ok &= check("one pair's computed state 3e-4 A away (root mean square over its atoms): found in its forward frame and its reversed copy (2 frames over 1e-4 A), "
                    "with its pair number and size; the typical frame is still 0; the authors' states still count as the same; other splits fine",
                    not res and "largest 3.00e-04 A (pair 2)" in said[1] and "2 over 1e-04 A (pairs [2])" in said[1] and "positions typical 0.00e+00 A" in said[1]
                    and "the same in both files" in said[1] and "NOT AS EXPECTED" not in said[0] + said[2])
        write("old", 9); write("new", 9, shift_A=3e-5 * np.sqrt(5), shift_pair=("val", 2))
        said = []
        ok &= check("the same 3e-5 A away: under the single-frame limit, counted among the frames over 1e-5 A, passes",
                    run(f"{tmp}/new", f"{tmp}/old", (9,), log=said.append) and "2 frame(s) over 1e-05 A, 0 over 1e-04 A" in said[1])
        write("old", 16); write("new", 16, all_shift=2e-5)
        ok &= check("every computed state 2e-5 A away (typical over its limit, no single frame over its own): refused", not run(f"{tmp}/new", f"{tmp}/old", (16,), log=quiet))
        write("old", 32); write("new", 32)
        path = f"{tmp}/new/organic32/train.xyz"
        text = open(path).read().split("\n")
        cols = text[2].split(); cols[-4] = "nan"; text[2] = " ".join(cols)          # a target of the first atom of the first (forward) frame
        open(path, "w").write("\n".join(text))
        said = []
        ok &= check("a value that is not a number in a target: refused and said", not run(f"{tmp}/new", f"{tmp}/old", (32,), log=said.append) and "not a number" in said[0])
        said = []
        ok &= check("a set that is not there: refused with a line, no traceback", not run(f"{tmp}/new", f"{tmp}/old", (64,), log=said.append) and "cannot be read" in said[0])
        write("old", 11); write("new", 11, leave=(2,))
        ok &= check("a pair left out of the new set and listed in its manifest: the other pairs are lined up and agree", run(f"{tmp}/new", f"{tmp}/old", (11,), log=quiet))
        write("old", 12); write("new", 12, leave=(2,), told=())
        ok &= check("a pair left out of the new set that its manifest does not list: refused", not run(f"{tmp}/new", f"{tmp}/old", (12,), log=quiet))
        write("old", 15); write("new", 15, masses_={1: 1.008, 6: 12.0, 8: 15.999})
        ok &= check("sets written with different masses: refused", not run(f"{tmp}/new", f"{tmp}/old", (15,), log=quiet))
        write("old", 4); write("new", 4, start_shift=1e-6)
        said = []
        ok &= check("sets whose starting states differ by 1e-6 A: refused, and the line says the authors' states differ",
                    not run(f"{tmp}/new", f"{tmp}/old", (4,), log=said.append) and "DIFFER" in said[0])
    print("selftest: PASS" if ok else "selftest: FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--new_root", default="data/organic_steps")
    ap.add_argument("--old_root", default="data/r15")
    ap.add_argument("--steps", default=",".join(map(str, STEPS)))
    ap.add_argument("--limit_typical_A", type=float, default=LIMITS["typical_A"])
    ap.add_argument("--limit_largest_A", type=float, default=LIMITS["largest_A"])
    ap.add_argument("--limit_typical_momenta", type=float, default=LIMITS["typical_momentum"])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    limits = {"typical_A": a.limit_typical_A, "largest_A": a.limit_largest_A, "typical_momentum": a.limit_typical_momenta}
    print(f"new: {a.new_root}; of 11 Dec: {a.old_root}; limits: {limits}")
    return 0 if run(a.new_root, a.old_root, tuple(int(x) for x in a.steps.split(",")), limits) else 1


if __name__ == "__main__":
    sys.exit(main())
