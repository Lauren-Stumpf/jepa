"""
Are the eleven data sets of the one set of organic models complete and alike? (experiments/R12/card.md, section "One
set of organic models with the vibration chat".) Reads manifests and configs; writes and starts nothing.
scripts/launch_steps.sh runs this before any training is started.

For the ten sets of the models that predict the momentum itself (<root>/organic<step>, step 1, 4, 8, 9, 11, 12, 15,
16, 32, 64): each manifest names its step and the other nine steps it was written together with; all ten have the
same numbers of frames and pairs, the same pairs left out, the same 8 fs check, the same limits, the same input
files (by hash) and the same masses; the masses are those of the model's training config; the three files of each
set are the ones its manifest describes (by hash).
For the set of the 1 fs model that predicts the change (<root>/organic1_change): it says that it holds the change,
it was made from the 1 fs set that is there now (the hashes of that set's files), and it has the same frames, left-out
pairs and masses.
Pairs left out: none is expected, and then every set has to hold all 84,000 / 10,500 / 10,500 frames. If the sets
were written without some pairs, --left_out_pairs has to give their number, and the number of frames has to be
smaller by exactly two per pair.

  python scripts/check_steps_data.py                         exit code 0: as expected; 1: not
  python scripts/check_steps_data.py --left_out_pairs 25
"""

import argparse
import hashlib
import json
import os
import sys

import yaml

STEPS = (1, 4, 8, 9, 11, 12, 15, 16, 32, 64)
FULL = {"train": 84000, "val": 10500, "test": 10500}
FILES = ("train.xyz", "val.xyz", "test.xyz")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# what every manifest must say alike: the frames and pairs, the pairs left out, the 8 fs check and its limits, the
# masses, the input files, and how and with which code the trajectories were made
ALIKE = ("frames", "pairs", "left_out", "check_8_fs_against_the_authors_target", "masses", "input_sha256", "limits_of_the_8_fs_check",
         "loosest_limits_any_block_was_computed_with", "exact_dynamics", "code_version", "made_from", "trajectories", "targets")


def config_reads(cfg, folder):
    """True if the config reads its training, validation and test file from this folder."""
    return all(cfg[part]["systems"]["read_from"] == f"{folder}/{f}" for part, f in (("training_set", "train.xyz"), ("validation_set", "val.xyz"), ("test_set", "test.xyz")))


def check(root="data/organic_steps", configs="configs", left_out_told=0, full=FULL, hash_files=True, log=print):
    ok, ref = True, None
    mans = {}
    for s in STEPS:
        path = os.path.join(root, f"organic{s}", "manifest.json")
        if not os.path.exists(path):
            log(f"{path} is missing: the data set is not complete"); return False
        mans[s] = json.load(open(path))
    for s in STEPS:
        m, d = mans[s], os.path.join(root, f"organic{s}")
        cfg = yaml.safe_load(open(os.path.join(configs, f"flashmd_organic{s}_steps.yaml")))
        good = m["step_fs"] == s and sorted(m["written_together_with_the_step_lengths_fs"]) == sorted(STEPS) and not m.get("momenta_as_difference", False)
        good = good and {str(k): float(v) for k, v in cfg["architecture"]["training"]["masses"].items()} == m["masses"]
        good = good and config_reads(cfg, f"{root}/organic{s}") and cfg["architecture"]["model"].get("predict_momenta_as_difference", False) is False
        if hash_files:
            good = good and all(os.path.exists(os.path.join(d, f)) and sha256(os.path.join(d, f)) == m["sha256"][f] for f in FILES)
        same = tuple(m[k] for k in ALIKE)
        if ref is None:
            ref = same
            for split, c in m["check_8_fs_against_the_authors_target"].items():
                log(f"8 fs check, {split}: " + ", ".join(f"{k} {v:.2e}" if isinstance(v, float) else f"{k} {v}" for k, v in c.items()))
            log(f"pairs left out of every set: {len(m['left_out'])}; told to expect: {left_out_told}")
            log(f"made with: {m['exact_dynamics']}; code version {m['code_version']}")
        other = [k for k, a, b in zip(ALIKE, same, ref) if a != b]
        if other:
            log(f"{d}: its manifest differs from that of the first set in: {other}")
        good = good and not other
        log(f"{d}: step {m['step_fs']} fs, frames {m['frames']}: {'as expected' if good else 'NOT AS EXPECTED'}")
        ok = ok and good
    one = mans[STEPS[0]]
    n_left = len(one["left_out"])
    if n_left != left_out_told:
        log(f"{n_left} pairs are left out of the sets and --left_out_pairs says {left_out_told}: NOT AS EXPECTED"); ok = False
    if n_left == 0 and one["frames"] != full:
        log(f"no pair is left out, but the sets hold {one['frames']} frames where {full} are expected: NOT AS EXPECTED"); ok = False
    if n_left and sum(one["frames"].values()) != sum(full.values()) - 2 * n_left:
        log(f"{n_left} pairs are left out, but the sets hold {sum(one['frames'].values())} frames where {sum(full.values()) - 2 * n_left} are expected: NOT AS EXPECTED"); ok = False
    # the change set: made from the 1 fs set that is there now, same frames, the other target
    d = os.path.join(root, "organic1_change")
    path = os.path.join(d, "manifest.json")
    if not os.path.exists(path):
        log(f"{path} is missing: the data set is not complete"); return False
    c, one = json.load(open(path)), mans[1]
    cfg = yaml.safe_load(open(os.path.join(configs, "flashmd_organic1_steps_change.yaml")))
    good = (c.get("momenta_as_difference") is True and c["made_from_set_sha256"] == one["sha256"] and c["step_fs"] == 1 and c["frames"] == one["frames"]
            and c["left_out"] == one["left_out"] and c["masses"] == one["masses"] and all(c["sha256"][f] != one["sha256"][f] for f in FILES)
            and all(c[k] == one[k] for k in ALIKE)
            and cfg["architecture"]["model"]["predict_momenta_as_difference"] is True and config_reads(cfg, f"{root}/organic1_change"))
    if hash_files:
        good = good and all(os.path.exists(os.path.join(d, f)) and sha256(os.path.join(d, f)) == c["sha256"][f] for f in FILES)
    other = [k for k in ALIKE if c[k] != one[k]]
    if other:
        log(f"{d}: its manifest differs from that of the 1 fs set in: {other}")
    log(f"{d}: step {c['step_fs']} fs, frames {c['frames']}, the change of the momentum as target, made from the 1 fs set that is there: "
        f"{'as expected' if good else 'NOT AS EXPECTED'}")
    return bool(ok and good)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/organic_steps")
    ap.add_argument("--configs", default="configs")
    ap.add_argument("--left_out_pairs", type=int, default=0)
    args = ap.parse_args()
    sys.exit(0 if check(args.root, args.configs, args.left_out_pairs) else 1)


if __name__ == "__main__":
    main()
