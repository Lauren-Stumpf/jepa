"""
Tests of data/make_r15_pairs.py: the pair-making script of R12 with the times of R15, on a made-up 8 fs file and a
made-up potential (the worker's stub). No cluster, no PET-MAD.
  python checks/test_r15_pairs.py
"""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))
import make_r15_pairs as r15  # noqa: E402


def check(text, cond):
    print(("PASS  " if cond else "FAIL  ") + text)
    return bool(cond)


def main():
    import ase
    import ase.io
    import ase.units
    from eval.petmad_worker import stub_forces, verlet
    ok = True
    ok &= check("pieces for 1, 8, 9, 11, 12, 15 fs are 4, 28, 4, 8, 4, 12 steps of 0.25 fs",
                r15.pieces_for((1, 8, 9, 11, 12, 15)) == ((1, 4), (8, 28), (9, 4), (11, 8), (12, 4), (15, 12)))
    try:
        r15.pieces_for((1, 8, 8.1)); refused = False
    except AssertionError:
        refused = True
    ok &= check("a time that is not a multiple of 0.25 fs is refused", refused)
    mos = r15.configure()
    ok &= check(f"the R12 script now keeps {list(mos.STRIDES)} fs with {sum(n for _, n in mos.PIECES)} steps per start", mos.STRIDES == (1, 8, 9, 11, 12, 15) and sum(n for _, n in mos.PIECES) == 60)

    dt = mos.RAW_FS * ase.units.fs
    rng = np.random.default_rng(1)
    masses_z = {1: 1.00794, 6: 12.0107, 7: 14.00674, 8: 15.9994}
    calls = {"steps": 0}

    def fake_exact(states, n_raw):
        Q, P = [], []
        for s, q, p in states:
            m = ase.Atoms(numbers=s["numbers"]).get_masses()
            q1, p1 = verlet(stub_forces, np.array(q, float), np.array(p, float), m, n_raw, dt)
            calls["steps"] += n_raw
            Q.append(q1); P.append(p1)
        return Q, P

    with tempfile.TemporaryDirectory() as tmp:
        in_dir, work, out_root = os.path.join(tmp, "organic8"), os.path.join(tmp, "work"), os.path.join(tmp, "out")
        os.makedirs(in_dir); os.makedirs(work); os.makedirs(out_root)
        mols = ([6, 1, 1, 1, 1], [6, 6, 8, 1, 1, 1, 1, 1, 1], [7, 1, 1, 1], [6, 8, 8])
        n_of = {"train": 5, "val": 2, "test": 3}
        truth = {}
        for split in mos.SPLITS:
            frames, truth[split] = [], []
            for k in range(n_of[split]):
                numbers = np.array(mols[(k + len(split)) % len(mols)])
                m = ase.Atoms(numbers=numbers).get_masses()
                q0 = rng.normal(size=(len(numbers), 3)) + 1.5 * np.arange(len(numbers))[:, None]
                p0 = rng.normal(size=(len(numbers), 3)) * np.sqrt(m)[:, None] * 0.05
                cell = np.diag([20.0 + k, 21.0, 22.0])
                at = {T: verlet(stub_forces, q0, p0, m, int(round(T / mos.RAW_FS)), dt) for T in r15.TIMES_FS}
                truth[split].append({"numbers": numbers, "cell": cell, "q0": q0, "p0": p0, "at": at})
                frames += mos.frames_for(numbers, cell, [True] * 3, q0, p0, at[8][0], at[8][1], masses_z)
            ase.io.write(os.path.join(in_dir, f"{split}.xyz"), frames, format="extxyz")
        quiet = lambda *a, **k: None      # noqa: E731
        n_pairs = mos.compute(fake_exact, in_dir, work, masses_z, 2, log=quiet)
        ok &= check(f"60 steps of exact dynamics per starting state ({calls['steps']} for 10 states)", calls["steps"] == 600 and n_pairs == n_of)
        res = mos.write_all(in_dir, work, out_root, masses_z, 2, n_pairs, 1e-4, log=quiet)
        ok &= check(f"six data sets are written: {sorted(os.listdir(out_root))}", res is not None and sorted(os.listdir(out_root)) == sorted(f"organic{S}" for S in r15.TIMES_FS))
        good, same8 = True, True
        for S in r15.TIMES_FS:
            for split in mos.SPLITS:
                fr = list(ase.io.iread(os.path.join(out_root, f"organic{S}", f"{split}.xyz"), index=":", format="extxyz"))
                src = list(ase.io.iread(os.path.join(in_dir, f"{split}.xyz"), index=":", format="extxyz"))
                good &= len(fr) == 2 * n_of[split] == len(src)
                for k, t in enumerate(truth[split]):
                    qS, pS = t["at"][S]
                    a, b = mos.unscale(fr[2 * k], masses_z), mos.unscale(fr[2 * k + 1], masses_z)
                    good &= np.array_equal(fr[2 * k].get_positions(), src[2 * k].get_positions()) and np.array_equal(fr[2 * k].get_momenta(), src[2 * k].get_momenta())
                    good &= np.allclose(a[4], qS, atol=1e-7) and np.allclose(a[5], pS, atol=1e-7) and (a[0] == t["numbers"]).all() and np.allclose(a[1], t["cell"])
                    good &= np.allclose(b[2], qS, atol=1e-7) and np.allclose(b[3], -pS, atol=1e-7) and np.allclose(b[4], t["q0"], atol=1e-7) and np.allclose(b[5], -t["p0"], atol=1e-7)
                    good &= sorted(fr[2 * k].arrays) == sorted(src[2 * k].arrays) == sorted(fr[2 * k + 1].arrays)
                    good &= np.allclose(b[1], t["cell"]) and (b[0] == t["numbers"]).all() and fr[2 * k].pbc.all() and fr[2 * k + 1].pbc.all()
                    if S == 8:
                        for x, y in ((fr[2 * k], src[2 * k]), (fr[2 * k + 1], src[2 * k + 1])):
                            same8 &= np.allclose(x.get_positions(), y.get_positions(), atol=1e-7) and np.allclose(x.arrays["future_positions"], y.arrays["future_positions"], atol=1e-7) \
                                and np.allclose(x.arrays["future_momenta"], y.arrays["future_momenta"], atol=1e-7) and np.allclose(x.get_momenta(), y.get_momenta(), atol=1e-7)
            man = json.load(open(os.path.join(out_root, f"organic{S}", "manifest.json")))
            good &= man["step_fs"] == S and man["frames"] == {s: 2 * n_of[s] for s in mos.SPLITS}
        ok &= check("every data set: forward frames keep the stored input and get the exact state at their step as target; reversed copies start from that state "
                    "with reversed momenta and have the start with reversed momenta as target; same molecules, boxes, order; manifest", good)
        ok &= check("the 8 fs set written here equals the made-up 8 fs file it was made from (both frames of every pair)", same8)
        # all six sets hold the same starting states in the same order (what makes the comparison between step lengths fair)
        fair = True
        ref = list(ase.io.iread(os.path.join(out_root, "organic12", "train.xyz"), index=":", format="extxyz"))
        for S in r15.TIMES_FS:
            fr = list(ase.io.iread(os.path.join(out_root, f"organic{S}", "train.xyz"), index=":", format="extxyz"))
            fair &= all(np.array_equal(x.get_positions(), y.get_positions()) and np.array_equal(x.get_momenta(), y.get_momenta()) for x, y in zip(fr[0::2], ref[0::2]))
        ok &= check("the forward frames of all six sets are the same starting states in the same order", fair)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
