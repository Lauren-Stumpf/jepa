#!/usr/bin/env python3
"""Short test runs of the paper's water box with the random rotation of the model step changed in kind.

Why
    In the set of 98 runs (experiments/paper_water/card.md, results of 22 Dec 2026) the random rotation before every
    model step changed the outcome: with it on, the 1 fs and 4 fs models put in far more energy than with it off, and
    our thermostat-only temperatures do not match the paper's. The rotation used there, as in the authors' own runs,
    is i-PI's random_rotation(prng, improper=True): at every step a new, uniformly random rotation, which in half of
    the steps is also a mirror image (the matrix times minus one). These test runs ask which part of that matters.

What this program does
    It runs eval/paper_water.py UNCHANGED, in the same process, after replacing the one routine from which flashmd
    takes its rotation matrix: the name random_rotation_matrix in the module flashmd.ipi. flashmd 0.1.2 looks that name
    up at every model step and calls it as random_rotation_matrix(motion.prng, improper=True) (flashmd/ipi.py, read on
    the node on 22 Dec 2026). Nothing else of the step is touched: the thermostat, the model, the rotation back, the
    removal of whole-box motion and the records are those of the set.

Kinds of rotation
    proper   a new uniformly random rotation at every step, never a mirror image (i-PI's routine with improper=False)
    mirror   no turning. At every step, with probability one half, the box is inverted through the origin (the matrix
             minus one, a mirror image of the box); otherwise it is left as it is (the unit matrix)
    fixed    one uniformly random rotation without mirror image, drawn at the first step and used at every step
    The setting of the set itself (a new random rotation at every step, a mirror image half the time) needs no test
    run: it is the unchanged routine, and the set's own runs are the comparison.

Use
    python eval/paper_water_rotation.py --selftest
    python eval/paper_water_rotation.py --rotation_kind proper -- <the arguments of eval/paper_water.py>
    Everything after "--" is handed to eval/paper_water.py as it is. It has to contain --kind flashmd, --rotation on
    and --out_dir, and the folder of the run has to lie in a folder named after the kind of rotation
    (.../proper/m4_Ton_Foff), because the run's own name and summary do not say which rotation was used.

What it leaves
    After the run, the file rotation_kind.json in the run's folder: the kind, how many rotation matrices were handed
    out and how many of them were mirror images, the largest deviation of any of them from an orthogonal matrix, the
    fixed matrix (kind fixed), the number of steps the run did, and the exit code of eval/paper_water.py. This program
    ends with that exit code, or with 4 if the run did steps but no rotation matrix was ever asked for (the test would
    then say nothing).
"""
import json
import os
import runpy
import sys

import numpy as np

KINDS = ("proper", "mirror", "fixed")
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_water.py")


class Rotations:
    """Stands in for flashmd.ipi.random_rotation_matrix. It is called as rotations(prng, improper=True) and returns a
    3 by 3 array; the improper it is called with is ignored, the kind decides. It counts what it hands out."""

    def __init__(self, kind, original):
        if kind not in KINDS:
            raise ValueError(f"the kind of rotation is one of {', '.join(KINDS)}; got {kind!r}")
        self.kind, self.original = kind, original
        self.calls = self.mirror_images = 0
        self.worst = 0.0                     # largest |R R^T - 1| of any matrix handed out
        self.fixed = None

    def __call__(self, prng, improper=True):
        if self.kind == "proper":
            matrix = np.array(self.original(prng, improper=False), dtype=float)
        elif self.kind == "mirror":
            matrix = -np.eye(3) if prng.u < 0.5 else np.eye(3)
        else:
            if self.fixed is None:
                self.fixed = np.array(self.original(prng, improper=False), dtype=float)
            matrix = self.fixed.copy()
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("the rotation routine did not return a 3 by 3 matrix of numbers")
        self.calls += 1
        self.mirror_images += int(np.linalg.det(matrix) < 0)
        self.worst = max(self.worst, float(np.abs(matrix @ matrix.T - np.eye(3)).max()))
        return matrix

    def record(self):
        return {"rotation_kind": self.kind, "matrices_handed_out": self.calls, "of_them_mirror_images": self.mirror_images,
                "largest_deviation_from_orthogonal": self.worst,
                "fixed_matrix": None if self.fixed is None else self.fixed.tolist()}


def split_arguments(argv):
    """Our own arguments (before "--") and the runner's (after it): (kind, the runner's arguments)."""
    if "--" not in argv:
        raise ValueError('the arguments of eval/paper_water.py have to follow a "--"')
    own, theirs = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    if len(own) != 2 or own[0] != "--rotation_kind" or own[1] not in KINDS:
        raise ValueError(f"before the \"--\": --rotation_kind and one of {', '.join(KINDS)}")
    return own[1], theirs


def value_of(arguments, flag):
    """The value that follows a flag in the runner's arguments; the flag has to be there exactly once."""
    if arguments.count(flag) != 1 or arguments.index(flag) == len(arguments) - 1:
        raise ValueError(f"{flag} has to be given exactly once, with a value")
    return arguments[arguments.index(flag) + 1]


def check_runner_arguments(kind, theirs):
    """Stops with a ValueError unless the runner's arguments describe a model run with the rotation on, in a folder that
    lies in a folder named after the kind. Returns the run's folder as an absolute path: the runner changes the working
    folder into the run's folder and stays there, so a relative path would no longer lead to it after the run."""
    if "--selftest" in theirs:
        raise ValueError("--selftest of eval/paper_water.py is not run through this program")
    if value_of(theirs, "--kind") != "flashmd":
        raise ValueError("only model runs have a rotation: --kind flashmd")
    if value_of(theirs, "--rotation") != "on":
        raise ValueError("the rotation has to be on (--rotation on), or its kind does not matter")
    out_dir = os.path.abspath(value_of(theirs, "--out_dir"))
    if os.path.basename(os.path.dirname(out_dir)) != kind:
        raise ValueError(f"the run's folder has to lie in a folder named {kind} (the kind of rotation); got {out_dir}")
    return out_dir


def steps_done(out_dir):
    """The number of steps the run did, from the file it ended with (None if it left neither)."""
    for name in ("summary.json", "ended_by_error.json"):
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return json.load(f).get("steps_done")
            except (OSError, ValueError):
                return None
    return None


def main(argv):
    if argv == ["--selftest"]:
        return 0 if selftest() else 1
    try:
        kind, theirs = split_arguments(argv)
        out_dir = check_runner_arguments(kind, theirs)
    except ValueError as err:
        print("not run:", err)
        return 1
    existed = os.path.exists(out_dir)                 # the runner refuses a folder that exists; then nothing is added to it

    import flashmd.ipi                                # the runner imports this same module later and builds its stepper from it
    rotations = Rotations(kind, flashmd.ipi.random_rotation_matrix)
    flashmd.ipi.random_rotation_matrix = rotations
    print(f"rotation of the model step: kind {kind} (flashmd.ipi.random_rotation_matrix replaced)", flush=True)

    sys.argv = [RUNNER] + theirs
    try:
        runpy.run_path(RUNNER, run_name="__main__")
        code = 0
    except SystemExit as err:
        code = err.code if isinstance(err.code, int) else (0 if err.code is None else 1)
    done = None if existed else steps_done(out_dir)   # a folder that was there before is another run's: not read, not written
    record = dict(rotations.record(), steps_done=done, exit_code_of_paper_water=code)
    void = bool(done) and rotations.calls == 0
    if void:
        print("the run did steps but no rotation matrix was asked for: this run says nothing about the kind of rotation")
    if not existed and os.path.isdir(out_dir):
        with open(os.path.join(out_dir, "rotation_kind.json"), "x") as f:
            json.dump(record, f, indent=1)
    print(json.dumps(record))
    return 4 if void else code


# ---------------------------------------------------------------- built-in tests

def selftest():
    import tempfile
    n = [0, 0]

    def ok(condition, what):
        n[0] += 1
        if not condition:
            n[1] += 1
            print("FAILED:", what)

    def refuses(function, what):
        try:
            function()
        except ValueError:
            ok(True, what)
        else:
            ok(False, what)

    class Generator:                                   # the two things i-PI's generator is asked for: .u and .gvec
        def __init__(self, seed):
            self.rng = np.random.default_rng(seed)

        @property
        def u(self):
            return float(self.rng.random())

        def gvec(self, shape):
            return self.rng.normal(size=shape)

    def like_ipi(prng, improper=True):                 # the routine of i-PI 3.3.1 (ipi/utils/mathtools.py), written out
        q1, q2, q3, q4 = (lambda q: q / np.sqrt((q ** 2).sum()))(prng.gvec(shape=(4,)))
        rot = np.array([[1 - 2 * (q3 ** 2 + q4 ** 2), 2 * (q2 * q3 - q1 * q4), 2 * (q2 * q4 + q1 * q3)],
                        [2 * (q2 * q3 + q1 * q4), 1 - 2 * (q2 ** 2 + q4 ** 2), 2 * (q3 * q4 - q1 * q2)],
                        [2 * (q2 * q4 - q1 * q3), 2 * (q3 * q4 + q1 * q2), 1 - 2 * (q2 ** 2 + q3 ** 2)]])
        if improper and prng.u < 0.5:
            rot *= -1.0
        return rot

    originals = [("the routine written out here", like_ipi)]
    try:
        from ipi.utils.mathtools import random_rotation
        originals.append(("i-PI's own routine", random_rotation))
    except Exception:
        print("i-PI is not installed here: its own routine was not tested")

    for label, original in originals:
        prng = Generator(1)
        unpatched = [original(prng, improper=True) for _ in range(400)]
        share = sum(np.linalg.det(m) < 0 for m in unpatched) / 400.0
        ok(0.4 < share < 0.6 and all(np.abs(m @ m.T - np.eye(3)).max() < 1e-12 for m in unpatched), f"{label}: orthogonal matrices, about half of them mirror images")

        r = Rotations("proper", original)
        got = [r(prng, improper=True) for _ in range(400)]
        ok(all(np.linalg.det(m) > 0.999 for m in got) and r.mirror_images == 0 and r.calls == 400 and r.worst < 1e-12, f"{label}, proper: never a mirror image, although asked with improper=True")
        ok(np.abs(got[0] - got[1]).max() > 1e-3 and np.abs(np.mean(got, axis=0)).max() < 0.15, f"{label}, proper: a new rotation at every step, no preferred direction")

        r = Rotations("mirror", original)
        got = [r(prng, improper=True) for _ in range(400)]
        ok(all(np.array_equal(m, np.eye(3)) or np.array_equal(m, -np.eye(3)) for m in got) and 150 < r.mirror_images < 250 and r.record()["fixed_matrix"] is None, f"{label}, mirror: only the unit matrix and minus the unit matrix, about half each")

        r = Rotations("fixed", original)
        first = r(prng, improper=True)
        first[0, 0] = 99.0                               # a caller that changes what it was given does not change the next one
        got = [r(prng, improper=True) for _ in range(50)]
        ok(all(np.array_equal(m, got[0]) for m in got) and np.linalg.det(got[0]) > 0.999 and np.abs(got[0] - np.eye(3)).max() > 1e-3 and r.calls == 51, f"{label}, fixed: one rotation without mirror image, the same at every step")
        ok(np.array_equal(np.array(r.record()["fixed_matrix"]), got[0]) and r.mirror_images == 0, f"{label}, fixed: the matrix is in the record")
    refuses(lambda: Rotations("improper", like_ipi), "an unknown kind")
    refuses(lambda: Rotations("proper", lambda prng, improper=True: np.eye(2))(Generator(0)), "a routine that returns no 3 by 3 matrix")

    # arguments
    good = ["--kind", "flashmd", "--model", "/m.pt", "--step_fs", "4", "--thermostat", "on", "--fix", "off", "--rotation", "on",
            "--drift_removal", "on", "--length_ps", "5", "--out_dir", "/r/rotation_x/proper/m4_Ton_Foff", "--code_version", "abc"]
    ok(split_arguments(["--rotation_kind", "proper", "--"] + good) == ("proper", good), "our arguments and the runner's are told apart")
    ok(check_runner_arguments("proper", good) == "/r/rotation_x/proper/m4_Ton_Foff", "a model run with the rotation on, in a folder named after the kind")
    refuses(lambda: split_arguments(good), 'no "--"')
    refuses(lambda: split_arguments(["--rotation_kind", "improper", "--"] + good), "an unknown kind before the --")
    refuses(lambda: split_arguments(["--rotation_kind", "proper", "--length_ps", "5", "--"] + good), "anything else before the --")
    relative = good[:-3] + ["results/rotation_x/proper/m4_Ton_Foff"] + good[-2:]
    ok(check_runner_arguments("proper", relative) == os.path.join(os.getcwd(), "results/rotation_x/proper/m4_Ton_Foff"), "a relative folder is made absolute before the runner changes the working folder")
    refuses(lambda: check_runner_arguments("mirror", good), "a folder named after another kind")
    refuses(lambda: check_runner_arguments("proper", [a if a != "on" or good[i - 1] != "--rotation" else "off" for i, a in enumerate(good)]), "the rotation off")
    refuses(lambda: check_runner_arguments("proper", ["reference" if a == "flashmd" else a for a in good]), "an ordinary simulation")
    refuses(lambda: check_runner_arguments("proper", good + ["--rotation", "on"]), "an argument given twice")
    refuses(lambda: check_runner_arguments("proper", good + ["--selftest"]), "the runner's own tests")
    refuses(lambda: check_runner_arguments("proper", [a for a in good if a not in ("--out_dir", "/r/rotation_x/proper/m4_Ton_Foff")]), "no folder for the run")
    refuses(lambda: check_runner_arguments("proper", good[:-2] + ["--out_dir"]), "a flag without its value")
    ok(main(["--rotation_kind", "proper"]) == 1 and main(["--rotation_kind", "proper", "--"] + good[:-4] + ["--out_dir", "/r/m4_Ton_Foff"]) == 1, "wrong arguments end with exit code 1 before anything is loaded")

    with tempfile.TemporaryDirectory() as tmp:
        ok(steps_done(tmp) is None, "a folder without a record of its end")
        with open(os.path.join(tmp, "ended_by_error.json"), "w") as f:
            json.dump({"steps_done": 7}, f)
        ok(steps_done(tmp) == 7, "steps of a run that ended by an error")
        with open(os.path.join(tmp, "summary.json"), "w") as f:
            json.dump({"steps_done": 1250}, f)
        ok(steps_done(tmp) == 1250, "steps of a run with a summary")

    print("ALL PASS" if n[1] == 0 else f"{n[1]} FAILED", f"({n[0]} checks)")
    return n[1] == 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
