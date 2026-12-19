"""
The data set for a model that predicts the CHANGE of each momentum, made from a set written for a model that
predicts the momentum itself (experiments/R12/card.md, section "One set of organic models with the vibration chat").

Why. Lauren, 8 Dec 2026: models that do not predict the same thing are not compared with each other. So the ten step
lengths of the set all predict the momentum itself, and at 1 fs a second model is trained that differs from the first
in this one thing. metatrain's FlashMD with predict_momenta_as_difference: true expects another number in the
"future_momenta" column of its training file (data/water/parse_runs.py does the same for the water 1 fs set):

    momentum itself (the source set):   future_momenta = p1 / sqrt(m)
    change (the set written here):      future_momenta = p0 + (p1 - p0) / sqrt(m)

with p0 the momenta of the frame (the input), p1 the momenta one step later, m the mass of each atom from the
training config (the masses the source set was scaled with; they have to be those in its manifest). From the source
file p1 / sqrt(m) is read, so the new column is  p0 + source - p0 / sqrt(m).  Everything else in a frame (atoms, box,
positions, input momenta, future_positions) is copied unchanged, frame by frame, in the same order. This holds for
the forward frames and for their time-reversed copies alike: each frame is a state with its own target.

After writing, both sets are read again and compared: every frame of the new set has to give back the source's
p1 (to 2e-7 in ASE's momentum unit, the rounding of two files), and every other array has to be equal.

Nothing is overwritten: an existing output folder stops the script. A manifest is written last, a copy of the
source's with the new hashes, "momenta_as_difference": true, and the hashes of the source files it was made from.

  python data/make_change_set.py data/organic_steps/organic1 data/organic_steps/organic1_change
  python data/make_change_set.py --selftest
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

SPLITS = ("train", "val", "test")
TOL = 2e-7


def masses_from_config(path):
    import yaml
    return {int(k): float(v) for k, v in yaml.safe_load(open(path))["architecture"]["training"]["masses"].items()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def change_target(p0, source_target, sqrt_m):
    """p0 + (p1 - p0) / sqrt(m), from the source's p1 / sqrt(m)."""
    return p0 + source_target - p0 / sqrt_m


def convert_file(src, dst, masses_z):
    """Writes dst from src, frame by frame. Returns the number of frames."""
    import ase.io
    n = 0
    with open(dst, "w") as out:
        for a in ase.io.iread(src, index=":", format="extxyz"):
            sm = np.sqrt(np.array([masses_z[int(z)] for z in a.numbers]))[:, None]
            a.arrays["future_momenta"] = change_target(a.get_momenta(), a.arrays["future_momenta"], sm)
            ase.io.write(out, a, format="extxyz")
            n += 1
    return n


def compare_files(src, dst, masses_z, tol=TOL):
    """Reads both files again. Returns (frames, largest difference between the p1 the new set gives back and the
    source's p1, True if every other array, the box and the atoms are equal in every frame)."""
    import ase.io
    worst, same, n = 0.0, True, 0
    a_iter, b_iter = ase.io.iread(src, index=":", format="extxyz"), ase.io.iread(dst, index=":", format="extxyz")
    for a in a_iter:
        b = next(b_iter, None)
        if b is None:
            return n, float("inf"), False
        sm = np.sqrt(np.array([masses_z[int(z)] for z in a.numbers]))[:, None]
        p0 = b.get_momenta()
        p1_back = p0 + (b.arrays["future_momenta"] - p0) * sm
        worst = max(worst, float(np.abs(p1_back - a.arrays["future_momenta"] * sm).max()))
        same &= (len(a) == len(b) and (a.numbers == b.numbers).all() and np.array_equal(a.cell.array, b.cell.array) and (a.pbc == b.pbc).all()
                 and sorted(a.arrays) == sorted(b.arrays)
                 and all(np.array_equal(a.arrays[k], b.arrays[k]) for k in a.arrays if k != "future_momenta")
                 and sorted(a.info) == sorted(b.info) and all(np.array_equal(np.asarray(a.info[k]), np.asarray(b.info[k])) for k in a.info))
        n += 1
    if next(b_iter, None) is not None:
        return n, float("inf"), False
    return n, worst, bool(same)


def convert(src_dir, dst_dir, config, log=print):
    man = json.load(open(os.path.join(src_dir, "manifest.json")))
    masses_z = masses_from_config(config)
    if {str(k): v for k, v in masses_z.items()} != man["masses"]:
        log(f"the masses of {config} are not those in the manifest of {src_dir}; nothing is written")
        return 1
    if man.get("momenta_as_difference", False):
        log(f"{src_dir} already holds the change of the momenta; nothing is written")
        return 1
    for split in SPLITS:
        path = os.path.join(src_dir, f"{split}.xyz")
        if sha256(path) != man["sha256"][f"{split}.xyz"]:
            log(f"{path} is not the file its manifest describes; nothing is written")
            return 1
    if os.path.exists(dst_dir):
        log(f"{dst_dir} exists; nothing is overwritten")
        return 1
    part = dst_dir.rstrip("/") + ".partial"
    if os.path.exists(part):
        log(f"{part} exists (an earlier run that was stopped); move it away first")
        return 1
    os.makedirs(part)
    new = dict(man)
    new.update({"momenta_as_difference": True,
                "future_momenta": "p0 + (p1 - p0) / sqrt(m), for a model with predict_momenta_as_difference: true (data/make_change_set.py); "
                                  "every other column is that of the set named under made_from_set",
                "made_from_set": os.path.abspath(src_dir), "made_from_set_sha256": dict(man["sha256"]), "sha256": {}})
    ok = True
    for split in SPLITS:
        src, dst = os.path.join(src_dir, f"{split}.xyz"), os.path.join(part, f"{split}.xyz")
        n = convert_file(src, dst, masses_z)
        n2, worst, same = compare_files(src, dst, masses_z)
        good = n == n2 == man["frames"][split] and worst <= TOL and same
        log(f"{split}: {n} frames written; read again: the momenta one step later differ from the source's by at most {worst:.1e} (allowed {TOL:g}), "
            f"every other column, the boxes and the atoms {'are equal' if same else 'ARE NOT EQUAL'}: {'PASS' if good else 'FAIL'}", flush=True)
        ok &= good
        new["sha256"][f"{split}.xyz"] = sha256(dst)
    if not ok:
        log(f"a check failed; the files are left in {part} and no manifest is written")
        return 1
    with open(os.path.join(part, "manifest.json"), "w") as f:
        json.dump(new, f, indent=1, allow_nan=False)
    os.rename(part, dst_dir)
    log(f"wrote {dst_dir}")
    return 0


def selftest():
    import tempfile

    import ase
    import ase.io
    ok = True

    def check(text, cond):
        print(("PASS  " if cond else "FAIL  ") + text)
        return bool(cond)

    rng = np.random.default_rng(0)
    masses_z = {1: 1.00794, 6: 12.0107, 7: 14.00674, 8: 15.9994}
    with tempfile.TemporaryDirectory() as tmp:
        cfg = os.path.join(tmp, "config.yaml")
        with open(cfg, "w") as f:
            f.write("architecture:\n  training:\n    masses: {1: 1.00794, 6: 12.0107, 7: 14.00674, 8: 15.9994}\n")
        src = os.path.join(tmp, "organic1"); os.makedirs(src)
        truth, man = {}, {"step_fs": 1, "masses": {str(k): v for k, v in masses_z.items()}, "frames": {}, "sha256": {}, "left_out": []}
        for split, n_frames in (("train", 6), ("val", 4), ("test", 2)):
            frames, truth[split] = [], []
            for k in range(n_frames):
                numbers = np.array([[6, 1, 1, 1, 1], [8, 6, 7, 1, 1, 1]][k % 2])
                sm = np.sqrt(np.array([masses_z[int(z)] for z in numbers]))[:, None]
                q, p0, p1 = rng.normal(size=(len(numbers), 3)) * 2, rng.normal(size=(len(numbers), 3)), rng.normal(size=(len(numbers), 3))
                a = ase.Atoms(numbers=numbers, positions=q, cell=np.diag([20.0 + k, 21.0, 22.0]), pbc=True)
                a.set_momenta(p0)
                a.arrays["future_positions"] = q + rng.normal(size=q.shape) * 0.01 * sm
                a.arrays["future_momenta"] = p1 / sm
                frames.append(a); truth[split].append((numbers, p0, p1, sm))
            ase.io.write(os.path.join(src, f"{split}.xyz"), frames, format="extxyz")
            man["frames"][split], man["sha256"][f"{split}.xyz"] = n_frames, sha256(os.path.join(src, f"{split}.xyz"))
        json.dump(man, open(os.path.join(src, "manifest.json"), "w"))
        quiet = lambda *a, **k: None          # noqa: E731
        dst = os.path.join(tmp, "organic1_change")
        ok &= check("a made-up set is converted (exit code 0)", convert(src, dst, cfg, log=quiet) == 0)
        good, text_same = True, True
        for split in SPLITS:
            fr = list(ase.io.iread(os.path.join(dst, f"{split}.xyz"), index=":", format="extxyz"))
            sr = list(ase.io.iread(os.path.join(src, f"{split}.xyz"), index=":", format="extxyz"))
            good &= len(fr) == len(truth[split])
            for a, s, (numbers, p0, p1, sm) in zip(fr, sr, truth[split]):
                good &= np.allclose(a.arrays["future_momenta"], p0 + (p1 - p0) / sm, atol=3e-8)           # the formula, from the made-up truth
                good &= np.array_equal(a.get_positions(), s.get_positions()) and np.array_equal(a.get_momenta(), s.get_momenta())
                good &= np.array_equal(a.arrays["future_positions"], s.arrays["future_positions"]) and (a.numbers == numbers).all()
            # as text: the two files differ in the three future_momenta columns only
            allowed, n_changed = [], 0
            for la, lb in zip(open(os.path.join(src, f"{split}.xyz")), open(os.path.join(dst, f"{split}.xyz"))):
                if "Properties=" in la:                                   # the comment line of a frame
                    text_same &= la == lb
                    allowed = changed_columns(la)
                elif len(la.split()) == 1:                                # the line with the number of atoms
                    text_same &= la == lb
                else:
                    ta, tb = la.split(), lb.split()
                    cols = [i for i in range(max(len(ta), len(tb))) if i >= len(ta) or i >= len(tb) or ta[i] != tb[i]]
                    text_same &= len(ta) == len(tb) and len(allowed) == 3 and set(cols) <= set(allowed)
                    n_changed += len(cols)
            text_same &= n_changed > 0
        ok &= check("the new target is p0 + (p1 - p0) / sqrt(m) for every atom of every frame; positions, input momenta and future positions are the source's", good)
        ok &= check("as text, the two files have the same header lines and differ only in the future_momenta columns", text_same)
        m2 = json.load(open(os.path.join(dst, "manifest.json")))
        ok &= check("the manifest says so and names the source's files by their hashes",
                    m2["momenta_as_difference"] is True and m2["made_from_set_sha256"] == man["sha256"] and m2["frames"] == man["frames"]
                    and all(m2["sha256"][f"{s}.xyz"] == sha256(os.path.join(dst, f"{s}.xyz")) for s in SPLITS) and m2["sha256"] != man["sha256"])
        ok &= check("a second run refuses to overwrite", convert(src, dst, cfg, log=quiet) == 1)
        ok &= check("a set that already holds the change is refused", convert(dst, os.path.join(tmp, "again"), cfg, log=quiet) == 1 and not os.path.exists(os.path.join(tmp, "again")))
        # a source file that is not the one of its manifest
        bad = os.path.join(tmp, "organic1b"); os.makedirs(bad)
        for f_ in os.listdir(src):
            with open(os.path.join(src, f_)) as a_, open(os.path.join(bad, f_), "w") as b_:
                b_.write(a_.read().replace("21.0", "21.5", 1) if f_ == "val.xyz" else a_.read())
        ok &= check("a source file that is not the file of its manifest is refused", convert(bad, os.path.join(tmp, "out_b"), cfg, log=quiet) == 1 and not os.path.exists(os.path.join(tmp, "out_b")))
        # other masses than those the source was scaled with
        cfg2 = os.path.join(tmp, "config2.yaml")
        with open(cfg2, "w") as f:
            f.write("architecture:\n  training:\n    masses: {1: 1.008, 6: 12.0107, 7: 14.00674, 8: 15.9994}\n")
        ok &= check("a config with other masses than the source's manifest is refused", convert(src, os.path.join(tmp, "out_c"), cfg2, log=quiet) == 1 and not os.path.exists(os.path.join(tmp, "out_c")))
        # the comparison notices a wrong target and a changed position
        w = os.path.join(tmp, "wrong.xyz")
        fr = list(ase.io.iread(os.path.join(dst, "train.xyz"), index=":", format="extxyz"))
        fr[3].arrays["future_momenta"][1, 2] += 1e-5
        ase.io.write(w, fr, format="extxyz")
        n, worst, same = compare_files(os.path.join(src, "train.xyz"), w, masses_z)
        ok &= check(f"the comparison notices a target changed by 0.00001 (reads {worst:.1e})", worst > 5e-6 and same)
        fr = list(ase.io.iread(os.path.join(dst, "train.xyz"), index=":", format="extxyz"))
        fr[2].positions[0, 0] += 1e-6
        ase.io.write(w, fr, format="extxyz")
        n, worst, same = compare_files(os.path.join(src, "train.xyz"), w, masses_z)
        ok &= check("the comparison notices a position changed by 0.000001", not same)
        ase.io.write(w, fr[:-1], format="extxyz")
        ok &= check("the comparison notices a missing frame", compare_files(os.path.join(src, "train.xyz"), w, masses_z)[2] is False)
    print("selftest: PASS" if ok else "selftest: FAIL")
    return ok


def changed_columns(header):
    """The column numbers of future_momenta in the atom lines of a frame with this header line."""
    props = header.split('Properties=')[1].split()[0].strip('"').split(":")
    col, out = 0, []
    for name, _, count in zip(props[0::3], props[1::3], props[2::3]):
        if name == "future_momenta":
            out = list(range(col, col + int(count)))
        col += int(count)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--config", default="configs/flashmd_organic8_scratch.yaml", help="the training config whose masses scaled the targets of the source set")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.src or not args.dst:
        sys.exit("give the source set and the folder to write")
    sys.exit(convert(args.src, args.dst, args.config))


if __name__ == "__main__":
    main()
