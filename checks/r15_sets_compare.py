"""
R15: are the six training sets alike in everything but the step? Reads the written sets, changes nothing.

In every set, half of the frames are forward frames (the stored starting states, the same in all sets) and half are
their time-reversed copies, which start from the state S fs later with reversed momenta: a different point of the
same trajectory for every step length S. If the stored starts are typical points of their constant-energy runs,
the reversed inputs are just as typical for every S. This prints, per set and separately for the forward and the
reversed inputs of a split: the mean kinetic energy per atom (eV), and the mean and spread of the lengths of the C-H
bonds (A). The C-H bonds are chosen once per pair, from its forward frame (a carbon and a hydrogen closer than
1.4 A there), and the same atoms are measured in the reversed copy, so both columns hold the same bonds.
What "alike" means: the 8 fs row is the authors' own layout (their reversed copies start 8 fs after the stored
state); the other rows should differ from each other by no more than they differ from it. The last line gives the
largest difference between any two rows.

  python checks/r15_sets_compare.py data/r15 --split val
"""
import argparse
import os
import sys

import numpy as np


def kinetic(a):
    return float((a.get_momenta() ** 2 / (2 * a.get_masses()[:, None])).sum() / len(a))


def stats(frames):
    """frames: forward frame, reversed copy, forward frame, ... Returns (forward, reversed), each
    (mean kinetic energy per atom, mean C-H length, spread of the C-H lengths, number of bonds)."""
    ke, ch = ([], []), ([], [])
    for f, r in zip(frames[0::2], frames[1::2]):
        assert (f.numbers == r.numbers).all()
        c, h = np.where(f.numbers == 6)[0], np.where(f.numbers == 1)[0]
        d = np.linalg.norm(f.positions[c][:, None] - f.positions[h][None], axis=-1)
        ci, hi = np.where(d < 1.4)
        for k, a in enumerate((f, r)):
            ke[k].append(kinetic(a))
            ch[k].append(np.linalg.norm(a.positions[c[ci]] - a.positions[h[hi]], axis=-1))
    out = []
    for k in range(2):
        x = np.concatenate(ch[k]) if ch[k] else np.array([np.nan])
        out.append((float(np.mean(ke[k])), float(x.mean()), float(x.std()), int(len(x))))
    return out


def main():
    import ase.io
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--split", default="val")
    ap.add_argument("--steps", default="1,8,9,11,12,15")
    ap.add_argument("--max_frames", type=int, default=0)
    args = ap.parse_args()
    rows = []
    for s in args.steps.split(","):
        path = os.path.join(args.root, f"organic{s}", f"{args.split}.xyz")
        fr = list(ase.io.iread(path, index=":" if not args.max_frames else f":{args.max_frames}", format="extxyz"))
        f, r = stats(fr)
        rows.append((s, f, r))
        print(f"{s:>3} fs, {args.split}: forward inputs: kinetic energy {f[0]:.5f} eV per atom, C-H {f[1]:.4f} +- {f[2]:.4f} A | "
              f"reversed inputs: kinetic energy {r[0]:.5f} eV per atom, C-H {r[1]:.4f} +- {r[2]:.4f} A | {f[3]} bonds, the same in both", flush=True)
    ke = np.array([[f[0], r[0]] for _, f, r in rows]); sd = np.array([[f[2], r[2]] for _, f, r in rows])
    print(f"largest difference between any two of these: kinetic energy {ke.max() - ke.min():.5f} eV per atom (of {ke.mean():.5f}); "
          f"spread of the C-H lengths {sd.max() - sd.min():.5f} A (of {sd.mean():.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
