"""
Tests of what stands between the written data and the trainings of the one set of organic models (experiments/R12/
card.md): the data set of the 1 fs change model (data/make_change_set.py) and the check that the eleven sets are
alike (scripts/check_steps_data.py), on data sets written by the real data script (data/make_organic_strides.py) from
a made-up 8 fs input with a made-up potential. No cluster, no PET-MAD.
  python checks/test_steps_set.py
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import check_steps_data as csd  # noqa: E402
import make_change_set as mcs  # noqa: E402
import make_organic_strides as mos  # noqa: E402
import make_steps_configs as msc  # noqa: E402


def check(text, cond):
    print(("PASS  " if cond else "FAIL  ") + text)
    return bool(cond)


def main():
    import ase
    import ase.io
    import ase.units
    from eval.petmad_worker import stub_energy, stub_forces, verlet
    ok = True
    dt = mos.RAW_FS * ase.units.fs
    rng = np.random.default_rng(3)
    cfg_path = os.path.join(ROOT, "configs", "flashmd_organic8_scratch.yaml")
    masses_z = mos.masses_from_config(cfg_path)
    made = "stand-in springs"
    quiet = lambda *a, **k: None      # noqa: E731

    class Fake:
        """Stands in for the worker pool: velocity Verlet with the worker's made-up forces and ASE's standard masses."""
        last_energies = None

        def __call__(self, states, n_raw):
            Q, P, E = [], [], []
            for s, q, p in states:
                m = ase.Atoms(numbers=s["numbers"]).get_masses()
                q1, p1 = verlet(stub_forces, np.array(q, float), np.array(p, float), m, n_raw, dt)
                Q.append(q1); P.append(p1); E.append(stub_energy(q1))
            self.last_energies = E
            return Q, P

    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)                                           # the checks read data/... and configs/... relative to the working folder, as on the cluster
        in_dir, work, out_root = "data/organic8", "data/work", "data/organic_steps"
        os.makedirs(in_dir); os.makedirs(work); os.makedirs(out_root)
        shutil.copytree(os.path.join(ROOT, "configs"), "configs")
        mols = ([6, 1, 1, 1, 1], [6, 6, 8, 1, 1, 1, 1, 1, 1], [7, 1, 1, 1], [6, 8, 8])
        n_of = {"train": 6, "val": 3, "test": 2}
        truth, man = {}, {"sha256": {}, "frames": {"written": {}}}
        for split in mos.SPLITS:
            frames, truth[split] = [], []
            for k in range(n_of[split]):
                numbers = np.array(mols[(k + len(split)) % len(mols)])
                m = ase.Atoms(numbers=numbers).get_masses()
                q0 = rng.normal(size=(len(numbers), 3)) + 1.5 * np.arange(len(numbers))[:, None]
                p0 = rng.normal(size=(len(numbers), 3)) * np.sqrt(m)[:, None] * 0.05
                q8, p8 = verlet(stub_forces, q0, p0, m, 32, dt)
                q1, p1 = verlet(stub_forces, q0, p0, m, 4, dt)
                truth[split].append({"numbers": numbers, "q0": q0, "p0": p0, "q1": q1, "p1": p1})
                frames += mos.frames_for(numbers, np.diag([200.0 + k, 201.0, 202.0]), [True] * 3, q0, p0, q8, p8, masses_z)
            ase.io.write(os.path.join(in_dir, f"{split}.xyz"), frames, format="extxyz")
            man["sha256"][f"{split}.xyz"], man["frames"]["written"][split] = mos.sha256(os.path.join(in_dir, f"{split}.xyz")), 2 * n_of[split]
        json.dump(man, open(os.path.join(in_dir, "manifest.json"), "w"))
        n_pairs, hashes, _, _ = mos.check_input(in_dir, masses_z, log=quiet)
        mos.compute(Fake(), in_dir, work, masses_z, 4, n_pairs, hashes, made_with=made, log=quiet)
        mos.write_all(in_dir, work, out_root, masses_z, 4, n_pairs, hashes, made_with=made, log=quiet, strides=msc.STEPS)
        ok &= check(f"the real data script wrote the ten sets from a made-up input: {sorted(os.listdir(out_root), key=lambda d: int(d[7:]))}",
                    sorted(os.listdir(out_root)) == sorted(f"organic{s}" for s in msc.STEPS))
        full = {s: 2 * n_of[s] for s in mos.SPLITS}

        # ---- the change set from the written 1 fs set
        rc = mcs.convert(f"{out_root}/organic1", f"{out_root}/organic1_change", cfg_path, log=quiet)
        good = rc == 0
        for split in mos.SPLITS:
            fr = list(ase.io.iread(f"{out_root}/organic1_change/{split}.xyz", index=":", format="extxyz"))
            good &= len(fr) == 2 * n_of[split]
            for k, t in enumerate(truth[split]):
                sm = np.sqrt(np.array([masses_z[int(z)] for z in t["numbers"]]))[:, None]
                f_, r_ = fr[2 * k], fr[2 * k + 1]
                # forward frame: input (q0, p0), target p0 + (p1 - p0)/sqrt(m); reversed copy: input (q1, -p1), target -p1 + (-p0 + p1)/sqrt(m)
                good &= np.allclose(f_.get_momenta(), t["p0"], atol=1e-7) and np.allclose(f_.arrays["future_momenta"], t["p0"] + (t["p1"] - t["p0"]) / sm, atol=1e-7)
                good &= np.allclose(r_.get_positions(), t["q1"], atol=1e-7) and np.allclose(r_.get_momenta(), -t["p1"], atol=1e-7)
                good &= np.allclose(r_.arrays["future_momenta"], -t["p1"] + (-t["p0"] + t["p1"]) / sm, atol=1e-7)
                good &= np.allclose(f_.arrays["future_positions"], t["q0"] + (t["q1"] - t["q0"]) * sm, atol=1e-7)
        ok &= check("the change set made from it: for forward frames and reversed copies the target is (input momentum) + (momentum one step later - input momentum) / sqrt(m), "
                    "checked against the dynamics; the position target is unchanged", good)

        # ---- the check of the eleven sets
        say = []
        ok &= check("the eleven sets as written pass the check", csd.check(out_root, "configs", 0, full, log=say.append))
        ok &= check("the check prints the 8 fs check and the number of pairs left out", any("8 fs check, train" in s for s in say) and any("pairs left out of every set: 0" in s for s in say))
        ok &= check("the real numbers of frames (84,000 / 10,500 / 10,500) are asked for by default: these small sets are refused", not csd.check(out_root, "configs", 0, log=quiet))

        def with_manifest(folder, change):
            """Runs the check with one manifest changed, then puts it back."""
            path = f"{out_root}/{folder}/manifest.json"
            keep = open(path).read()
            m = json.loads(keep); change(m)
            json.dump(m, open(path, "w"))
            res = csd.check(out_root, "configs", 0, full, log=quiet)
            open(path, "w").write(keep)
            return res
        ok &= check("refused: one set with another number of frames", not with_manifest("organic12", lambda m: m["frames"].update(train=m["frames"]["train"] - 2)))
        ok &= check("refused: one set with other masses", not with_manifest("organic9", lambda m: m["masses"].update({"1": 1.008})))
        ok &= check("refused: one set written together with other step lengths", not with_manifest("organic4", lambda m: m.update(written_together_with_the_step_lengths_fs=[4, 16, 32, 64])))
        ok &= check("refused: one set whose manifest names another step", not with_manifest("organic15", lambda m: m.update(step_fs=16)))
        ok &= check("refused: one set with another 8 fs check", not with_manifest("organic32", lambda m: m["check_8_fs_against_the_authors_target"]["val"].update(pairs=1)))
        ok &= check("refused: one set made by another version of the code", not with_manifest("organic8", lambda m: m.update(code_version="another")))
        ok &= check("refused: one set made with another dynamics", not with_manifest("organic16", lambda m: m.update(exact_dynamics="another")))
        ok &= check("refused: one set whose blocks were computed with looser limits",
                    not with_manifest("organic1", lambda m: m["loosest_limits_any_block_was_computed_with"].update(largest_A=1.0)))
        # the 1 fs validation file copied over the change set's, with the manifest's hash corrected: only the condition
        # "each of the three files differs from the 1 fs set's" can notice
        cval = f"{out_root}/organic1_change/val.xyz"
        keep_val = open(cval).read()
        shutil.copyfile(f"{out_root}/organic1/val.xyz", cval)
        ok &= check("refused: a change set whose validation file is the unchanged 1 fs file (its manifest giving that file's hash)",
                    not with_manifest("organic1_change", lambda m: m["sha256"].update({"val.xyz": json.load(open(f"{out_root}/organic1/manifest.json"))["sha256"]["val.xyz"]})))
        open(cval, "w").write(keep_val)
        say = []
        path = f"{out_root}/organic12/manifest.json"
        keep = open(path).read(); m = json.loads(keep); m["code_version"] = "another"; json.dump(m, open(path, "w"))
        csd.check(out_root, "configs", 0, full, log=say.append)
        open(path, "w").write(keep)
        ok &= check("and the check names the entry in which a manifest differs", any("differs from that of the first set in: ['code_version']" in x for x in say))
        ok &= check("refused: a change set made by another version of the code", not with_manifest("organic1_change", lambda m: m.update(code_version="another")))
        ok &= check("refused: a change set made from another 1 fs set", not with_manifest("organic1_change", lambda m: m["made_from_set_sha256"].update({"val.xyz": "0" * 64})))
        ok &= check("refused: a change set that does not say it holds the change", not with_manifest("organic1_change", lambda m: m.update(momenta_as_difference=False)))
        # a file that is not the one its manifest describes
        path = f"{out_root}/organic11/test.xyz"
        keep = open(path).read()
        open(path, "w").write(keep.replace("201.0", "201.5", 1))
        ok &= check("refused: a data file changed after its manifest was written", not csd.check(out_root, "configs", 0, full, log=quiet))
        open(path, "w").write(keep)
        shutil.move(f"{out_root}/organic64", f"{out_root}/away")
        ok &= check("refused: a set that is missing", not csd.check(out_root, "configs", 0, full, log=quiet))
        shutil.move(f"{out_root}/away", f"{out_root}/organic64")
        # a config that reads another folder
        cpath = "configs/flashmd_organic16_steps.yaml"
        keep = open(cpath).read()
        open(cpath, "w").write(keep.replace("data/organic_steps/organic16/train.xyz", "data/organic16/train.xyz"))
        ok &= check("refused: a config that reads its training file from another folder", not csd.check(out_root, "configs", 0, full, log=quiet))
        open(cpath, "w").write(keep.replace("data/organic_steps/organic16/test.xyz", "data/organic_steps/organic32/test.xyz"))
        ok &= check("refused: a config that reads its test file from another set", not csd.check(out_root, "configs", 0, full, log=quiet))
        open(cpath, "w").write(keep.replace("predict_momenta_as_difference: false", "predict_momenta_as_difference: true"))
        ok &= check("refused: a momentum config that asks for the change of the momentum", "predict_momenta_as_difference: false" in keep and not csd.check(out_root, "configs", 0, full, log=quiet))
        open(cpath, "w").write(keep)
        ok &= check("after all that, the sets still pass", csd.check(out_root, "configs", 0, full, log=quiet))

        # ---- pairs left out: every manifest says so, and the check has to be told
        for d in os.listdir(out_root):
            path = f"{out_root}/{d}/manifest.json"
            m = json.load(open(path))
            m["left_out"] = [{"split": "train", "pair": 2, "reason": "made up"}]
            m["frames"]["train"] -= 2; m["pairs"]["train"] -= 1
            json.dump(m, open(path, "w"))
        ok &= check("sets with a pair left out are refused when the check is not told", not csd.check(out_root, "configs", 0, full, log=quiet))
        ok &= check("and accepted when it is told the right number", csd.check(out_root, "configs", 1, full, hash_files=True, log=quiet))
        ok &= check("and refused when it is told another number", not csd.check(out_root, "configs", 2, full, log=quiet))
        os.chdir(ROOT)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
