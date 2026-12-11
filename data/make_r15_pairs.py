"""
Organic training pairs for R15 (experiments/R15/card.md): steps of 1, 8, 9, 11, 12 and 15 fs.

This is data/make_organic_strides.py (written and reviewed for R12) with other times: for every one of the 52,500
starting states of data/organic8, ONE exact trajectory of 15 fs (PET-MAD 1.0.0, velocity Verlet, steps of 0.25 fs),
of which the states at 1, 8, 9, 11, 12 and 15 fs are kept. Everything else is that script, unchanged: the reading and
checking of the 8 fs file, the blocks that make the run restartable, the check of the computed 8 fs state against the
authors' 8 fs target (nothing is written if it fails), and the layout of what is written (for every pair the forward
frame and its time-reversed copy, targets mass-scaled as in data/organic8).

Why 8 fs is written too, although data/organic8 exists: the six models of R15 are to differ in the step length only.
All six data sets come from the same trajectories and the same code; the 8 fs set written here should equal
data/organic8 up to the difference between our exact dynamics and the authors' (the 8 fs check, about 1e-6 A).

Written to <out_root>/organic<step>/{train,val,test}.xyz and manifest.json, with --out_root data/r15 and
--work data/r15/work by default, so that nothing of R12 (data/organic4, ..., data/organic_strides_work) is touched.

  python data/make_r15_pairs.py --selftest            (the tests of checks/test_r15_pairs.py; no potential)
  python data/make_r15_pairs.py --timing 240 --worker_gpus 2,3,4,5,6
  python data/make_r15_pairs.py --worker_gpus 2,3,4,5,6
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))

TIMES_FS = (1, 8, 9, 11, 12, 15)


def pieces_for(times_fs, raw_fs=0.25):
    """((time reached in fs, further steps of raw_fs to get there), ...) for increasing times."""
    out, done = [], 0
    for t in times_fs:
        n = int(round(t / raw_fs))
        assert abs(n * raw_fs - t) < 1e-12 and n > done, f"the times have to increase and be multiples of {raw_fs} fs: {times_fs}"
        out.append((t, n - done))
        done = n
    return tuple(out)


def configure():
    """Sets the times of data/make_organic_strides.py for R15 and returns the module."""
    import make_organic_strides as mos
    mos.PIECES = pieces_for(TIMES_FS, mos.RAW_FS)
    mos.STRIDES = TIMES_FS
    assert 8 in [t for t, _ in mos.PIECES], "the check against the authors' target needs the state at 8 fs"
    assert sum(n for _, n in mos.PIECES) * mos.RAW_FS == max(TIMES_FS)
    return mos


def check_layout(mos, log=print):
    """A first pass with no dynamics: every pair of the three 8 fs files is read and checked to be a forward frame
    followed by its time-reversed copy (mos.iter_pairs stops otherwise). The pair-making itself checks a pair only
    when its block is reached, which for a fault near the end of a file would be after hours of dynamics."""
    import argparse
    import time
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--in_dir", default="data/organic8")
    ap.add_argument("--config", default="configs/flashmd_organic8_scratch.yaml")
    a, _ = ap.parse_known_args()
    masses_z = mos.masses_from_config(a.config)
    t0 = time.time()
    for split in mos.SPLITS:
        n = sum(1 for _ in mos.iter_pairs(os.path.join(a.in_dir, f"{split}.xyz"), masses_z))
        log(f"layout of {split}.xyz: {n} pairs, each a forward frame followed by its time-reversed copy ({time.time() - t0:.0f} s)", flush=True)


def main():
    if "--selftest" in sys.argv:
        import subprocess
        sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "checks", "test_r15_pairs.py")]))
    mos = configure()
    assert not any(a.startswith("--o") and not a.startswith("--out_root") for a in sys.argv), "write --out_root in full"
    if not any(a.startswith("--out_root") for a in sys.argv):
        sys.argv += ["--out_root", "data/r15"]
    if not any(a.startswith("--work") and not a.startswith("--worker") for a in sys.argv):
        sys.argv += ["--work", "data/r15/work"]
    print(f"R15 pairs: states kept at {list(TIMES_FS)} fs, {sum(n for _, n in mos.PIECES)} steps of {mos.RAW_FS} fs per starting state", flush=True)
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--timing", type=int, default=0)
    if not ap.parse_known_args()[0].timing:                 # a full run: first the layout of the three files, with no dynamics
        check_layout(mos)
    mos.main()


if __name__ == "__main__":
    main()
