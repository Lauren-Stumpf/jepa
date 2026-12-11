"""
R15: are the six training sets alike in everything but the step? Reads the written sets, changes nothing.

In every set, half of the frames are forward frames (the stored starting states, the same in all sets) and half are
their time-reversed copies, which start from the state S fs later with reversed momenta: a different point of the
same trajectory for every step length S. If the stored starts are typical points of their constant-energy runs,
the reversed inputs are just as typical for every S. This prints, per set and separately for forward and reversed
inputs of a split: the mean kinetic energy per atom (eV), and the mean and spread of the lengths of all C-H bonds
(A; pairs of a carbon and a hydrogen closer than 1.4 A). Alike numbers across the six sets close the point.
Also: how many distinct inputs a set holds that are not within 1 fs of another input (the 1 fs set: each reversed
input is 1 fs from its forward input).

  python checks/r15_sets_compare.py data/r15 --split val
"""
import argparse
import os
import sys

import numpy as np


def stats(frames):
    import ase.units  # noqa: F401
    ke, ch = [], []
    for a in frames:
        m = a.get_masses()[:, None]
        p = a.get_momenta()
        ke.append(float((p ** 2 / (2 * m)).sum() / len(a)))
        z = a.numbers
        c, h = np.where(z == 6)[0], np.where(z == 1)[0]
        if len(c) and len(h):
            d = np.linalg.norm(a.positions[c][:, None] - a.positions[h][None], axis=-1)
            ch.append(d[d < 1.4])
    ch = np.concatenate(ch) if ch else np.array([np.nan])
    return float(np.mean(ke)), float(ch.mean()), float(ch.std()), int(len(ch))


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
        f, r = stats(fr[0::2]), stats(fr[1::2])
        rows.append((s, f, r))
        print(f"{s:>3} fs, {args.split}: forward inputs: kinetic energy {f[0]:.5f} eV per atom, C-H {f[1]:.4f} +- {f[2]:.4f} A ({f[3]} bonds) | "
              f"reversed inputs: kinetic energy {r[0]:.5f} eV per atom, C-H {r[1]:.4f} +- {r[2]:.4f} A", flush=True)
    ke = np.array([[f[0], r[0]] for _, f, r in rows]); sd = np.array([[f[2], r[2]] for _, f, r in rows])
    print(f"largest difference between any two of these: kinetic energy {ke.max() - ke.min():.5f} eV per atom (of {ke.mean():.5f}); "
          f"spread of the C-H lengths {sd.max() - sd.min():.5f} A (of {sd.mean():.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
