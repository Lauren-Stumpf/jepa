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
    runs differ by. Reported: typical (root mean square over the frames of each frame's furthest atom), largest, and
    how many frames are over the limits.
For every split and step it goes through the two files frame by frame (the 11 Dec files hold every pair; pairs left
out of the new sets are skipped there, by the list in the new manifest).
Limits for the computed state (--limit_A, --limit_momenta): 1e-5 A and 1e-4 of the momenta's size, the limits the data
script uses for the typical difference between its 8 fs states and the authors'. Exit code 0 when the authors' numbers
are the same in both files and no frame is over a limit, 1 otherwise.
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
    """How far two states are apart: furthest atom in A, and furthest atom's momentum as a part of the root mean
    square momentum of the second state."""
    (qa, pa), (qb, pb) = a, b
    size = np.sqrt((pb ** 2).sum(axis=1).mean())
    dp = np.linalg.norm(pa - pb, axis=1).max()
    return float(np.linalg.norm(qa - qb, axis=1).max()), float(dp / size) if size > 0 else float(dp > 0)


def compare_split(new_path, old_path, skip_pairs, sqrt_m_of, limit_A, limit_p):
    """Goes through the two files together. Frames 2k and 2k+1 of the old file are pair k (forward, reversed); pairs in
    skip_pairs are not in the new file. Returns a dict of numbers, or raises ValueError when the files cannot be
    lined up."""
    import ase.io
    new_it = ase.io.iread(new_path, index=":", format="extxyz")
    old_it = ase.io.iread(old_path, index=":", format="extxyz")
    skip = set(skip_pairs)
    n = 0
    exact_in = 0.0                       # forward inputs: must be exactly the same numbers
    same_A = same_p = 0.0                # reversed targets: the authors' start, to the rounding
    dq_all, dp_all, where = [], [], []   # the computed state, per frame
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
        if k_old % 2 == 0:               # forward: input from the authors, target computed
            exact_in = max(exact_in, float(np.abs(start_n[0] - start_o[0]).max()), float(np.abs(start_n[1] - start_o[1]).max()))
            dq, dp = apart(end_n, end_o)
        else:                            # reversed: input computed, target from the authors
            dq, dp = apart(start_n, start_o)
            a_, p_ = apart(end_n, end_o)
            same_A, same_p = max(same_A, a_), max(same_p, p_)
        dq_all.append(dq); dp_all.append(dp); where.append(n)
        n += 1
    if next(new_it, None) is not None:
        raise ValueError(f"{new_path} has more frames than the 11 Dec file has after leaving out {len(skip)} pair(s)")
    if n == 0:
        raise ValueError(f"{new_path}: no frame to compare")
    dq_all, dp_all = np.array(dq_all), np.array(dp_all)
    return {"frames": n, "authors_inputs_largest_difference": exact_in, "authors_targets_A": same_A, "authors_targets_p": same_p,
            "A_typical": float(np.sqrt((dq_all ** 2).mean())), "A_largest": float(dq_all.max()), "A_over": int((dq_all > limit_A).sum()),
            "p_typical": float(np.sqrt((dp_all ** 2).mean())), "p_largest": float(dp_all.max()), "p_over": int((dp_all > limit_p).sum()),
            "worst_frame": int(dq_all.argmax())}


def run(new_root, old_root, steps, limit_A, limit_p, log=print):
    ok = True
    for S in steps:
        nd, od = os.path.join(new_root, f"organic{S}"), os.path.join(old_root, f"organic{S}")
        nm, om = json.load(open(os.path.join(nd, "manifest.json"))), json.load(open(os.path.join(od, "manifest.json")))
        masses = {int(z): float(m) for z, m in nm["masses"].items()}
        if {int(z): float(m) for z, m in om["masses"].items()} != masses:
            log(f"{S} fs: the two sets were written with different masses; not compared"); ok = False
            continue
        table = np.zeros(max(masses) + 1); table[list(masses)] = np.sqrt([masses[z] for z in masses])
        for split in SPLITS:
            try:
                r = compare_split(os.path.join(nd, f"{split}.xyz"), os.path.join(od, f"{split}.xyz"), left_out_pairs(nm, split),
                                  lambda numbers: table[numbers], limit_A, limit_p)
            except ValueError as e:
                log(f"{S} fs, {split}: {e}"); ok = False
                continue
            same = (r["authors_inputs_largest_difference"] == 0.0 and r["authors_targets_A"] <= ROUNDING_A and r["authors_targets_p"] <= ROUNDING_P)
            fine = same and r["A_over"] == 0 and r["p_over"] == 0
            ok &= fine
            log(f"{S} fs, {split}: {r['frames']} frames ({len(left_out_pairs(nm, split))} pair(s) left out of the new set); the authors' states: "
                + ("the same in both files" if same else f"DIFFER (forward inputs by up to {r['authors_inputs_largest_difference']:.2e}, reversed targets by up to "
                                                         f"{r['authors_targets_A']:.2e} A and {r['authors_targets_p']:.2e} of the momenta)")
                + f" (reversed targets within {r['authors_targets_A']:.1e} A); the computed state, new run against the run of 11 Dec: "
                f"positions typical {r['A_typical']:.2e} A, largest {r['A_largest']:.2e} A (frame {r['worst_frame']}), {r['A_over']} frame(s) over {limit_A:.0e} A; "
                f"momenta typical {r['p_typical']:.2e} of their size, largest {r['p_largest']:.2e}, {r['p_over']} frame(s) over {limit_p:.0e}"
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
        def write(root, S, shift_A=0.0, shift_pair=None, leave=(), told=None, masses_=masses, n_pairs=6, seed=1, start_shift=0.0):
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
        ok &= check("two sets with the same numbers agree", run(f"{tmp}/new", f"{tmp}/old", (1,), 1e-5, 1e-4, log=said.append))
        ok &= check("and the line gives the frames and says the inputs are identical", "12 frames" in said[0] and "the same in both files" in said[0])
        write("old", 8); write("new", 8, shift_A=3e-5, shift_pair=("val", 2))
        said = []
        res = run(f"{tmp}/new", f"{tmp}/old", (8,), 1e-5, 1e-4, log=said.append)
        ok &= check("one pair's computed state 3e-5 A away in one atom: found in its forward frame and its reversed copy (2 frames), with the size; the authors' "
                    "states still count as the same; other splits fine",
                    not res and ("largest 3.00e-05 A (frame 4), 2 frame(s) over" in said[1] or "largest 3.00e-05 A (frame 5), 2 frame(s) over" in said[1]) and "the same in both files" in said[1] and "NOT AS EXPECTED" not in said[0] + said[2])
        write("old", 9); write("new", 9, shift_A=3e-7, shift_pair=("val", 2))
        ok &= check("the same 3e-7 A away: within the limit", run(f"{tmp}/new", f"{tmp}/old", (9,), 1e-5, 1e-4, log=quiet))
        write("old", 11); write("new", 11, leave=(2,))
        ok &= check("a pair left out of the new set and listed in its manifest: the other pairs are lined up and agree", run(f"{tmp}/new", f"{tmp}/old", (11,), 1e-5, 1e-4, log=quiet))
        write("old", 12); write("new", 12, leave=(2,), told=())
        ok &= check("a pair left out of the new set that its manifest does not list: refused", not run(f"{tmp}/new", f"{tmp}/old", (12,), 1e-5, 1e-4, log=quiet))
        write("old", 15); write("new", 15, masses_={1: 1.008, 6: 12.0, 8: 15.999})
        ok &= check("sets written with different masses: refused", not run(f"{tmp}/new", f"{tmp}/old", (15,), 1e-5, 1e-4, log=quiet))
        write("old", 4); write("new", 4, start_shift=1e-6)
        said = []
        ok &= check("sets whose starting states differ by 1e-6 A: refused, and the line says the authors' states differ",
                    not run(f"{tmp}/new", f"{tmp}/old", (4,), 1e-5, 1e-4, log=said.append) and "DIFFER" in said[0])
    print("selftest: PASS" if ok else "selftest: FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--new_root", default="data/organic_steps")
    ap.add_argument("--old_root", default="data/r15")
    ap.add_argument("--steps", default=",".join(map(str, STEPS)))
    ap.add_argument("--limit_A", type=float, default=1e-5)
    ap.add_argument("--limit_momenta", type=float, default=1e-4)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    return 0 if run(a.new_root, a.old_root, tuple(int(s) for s in a.steps.split(",")), a.limit_A, a.limit_momenta) else 1


if __name__ == "__main__":
    sys.exit(main())
