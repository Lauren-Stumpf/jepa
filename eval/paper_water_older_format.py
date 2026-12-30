#!/usr/bin/env python3
"""Runs of the paper's water box with a model file that was exported for the older model interface.

Why
    The authors' Hugging Face page first held six model files uploaded on 25 May 2025, the day of the paper's first
    version. On 1 June 2025 they were replaced (experiments/paper_water/card.md, "The published model files were
    replaced"). All runs of the set used the replaced files. The first files were exported with metatensor
    (metatensor.torch.atomistic); flashmd 0.1.2 and eval/paper_water.py load a model with metatomic, which does not
    read them. This program lets the same runner and the same flashmd step drive a first-upload file as it is, with
    the model code stored inside that file.

What this program does
    It runs eval/paper_water.py UNCHANGED, in the same process, after replacing one name: load_atomistic_model in the
    module metatomic.torch, which the runner imports and calls once to load its model. The replacement loads a file
    of the older interface with metatensor.torch.atomistic.load_atomistic_model and returns an object that answers
    the five things flashmd asks of a model (capabilities(), module, to(), requested_neighbor_lists(), and the call
    itself); any other file (the potential PET-MAD, which pet_mad loads through the same name) is handed to
    metatomic's own routine as before. In the call,
    each system flashmd hands over (a metatomic System with its neighbour list and its momenta and masses) is copied,
    tensor for tensor, into a System of the older interface, and the file's own model is called on it. Nothing else of
    the step is touched: the thermostat, the rotation and its undoing, the neighbour list routine, the removal of
    whole-box motion and the records are those of the set.

Use
    python eval/paper_water_older_format.py --selftest
    python eval/paper_water_older_format.py --check <model file of the older interface>
        one step from the authors' start state, taken on the processor through flashmd's own stepper with this
        program's stand-in, and through the older interface directly (eval/paper_water_one_step.py). The two answers
        have to agree; exit code 0 if they do. Each route is called once before the call that is compared.
    python eval/paper_water_older_format.py --label first_upload -- <the arguments of eval/paper_water.py>
    Everything after "--" is handed to eval/paper_water.py as it is. It has to contain --kind flashmd, --model and
    --out_dir; the model file has to be one exported for the older interface; and the folder of the run has to lie in
    a folder named after the label (.../first_upload/m4_Ton_Foff), because the run's own name does not say which file
    was used.

What it leaves
    After the run, the file older_format.json in the run's folder: the label, the model file with its sha256, the
    interface it was exported for, which handling of whole-box motion its stored code has, how many times the model
    was called, which files metatomic's own routine loaded, the number of steps the run did, and the exit code of
    eval/paper_water.py. This program ends with that exit code, or with 4 if the run did steps but not with exactly
    one model of the older interface called once per step (a run that was interrupted may have been called more often
    than the steps it recorded; that stays the runner's exit code 3).
"""
import json
import os
import re
import runpy
import sys

RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_water.py")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class OlderFormatModel:
    """A model loaded with the older interface, driven by flashmd's stepper, which is written for metatomic."""

    DATA = ("momenta", "masses")                       # what flashmd's step attaches to a system besides its atoms

    def __init__(self, inner, old_api, new_api):
        self.inner, self.old_api, self.new_api = inner, old_api, new_api
        self.module = inner.module                     # flashmd reads model.module.base_time_step
        self.calls = 0
        self.old_lists = list(inner.requested_neighbor_lists())
        self.new_lists = []
        for o in self.old_lists:                       # the same requests, as objects of the newer interface
            n = new_api.NeighborListOptions(cutoff=float(o.cutoff), full_list=bool(o.full_list), strict=bool(o.strict))
            n.length_unit = o.length_unit
            self.new_lists.append(n)

    def capabilities(self):
        return self.inner.capabilities()               # flashmd reads .outputs (the names) and .dtype

    def to(self, *args, **kwargs):
        self.inner = self.inner.to(*args, **kwargs)
        self.module = self.inner.module
        return self

    def requested_neighbor_lists(self):
        return self.new_lists

    def __call__(self, systems, options, check_consistency=False):
        old = self.old_api
        if options.selected_atoms is not None:
            raise ValueError("a selection of atoms is not carried over to the older interface")
        old_systems = []
        for s in systems:
            o = old.System(types=s.types, positions=s.positions, cell=s.cell, pbc=s.pbc)
            for old_request, new_request in zip(self.old_lists, self.new_lists):
                o.add_neighbor_list(old_request, s.get_neighbor_list(new_request))
            for name in self.DATA:
                o.add_data(name, s.get_data(name))
            old_systems.append(o)
        outputs = {name: old.ModelOutput(quantity=out.quantity, unit=out.unit, per_atom=out.per_atom, explicit_gradients=list(out.explicit_gradients))
                   for name, out in options.outputs.items()}
        old_options = old.ModelEvaluationOptions(length_unit=options.length_unit, outputs=outputs)
        self.calls += 1
        return self.inner(old_systems, old_options, check_consistency=check_consistency)


class Loader:
    """Stands in for metatomic.torch.load_atomistic_model for the whole process. A file of the older interface is
    loaded through metatensor.torch.atomistic and wrapped; every other file is handed, untouched, to the routine this
    one replaces. That matters: pet_mad's calculator loads the potential (PET-MAD) through the same name."""

    def __init__(self, one_step, original=None):
        self.one_step = one_step                       # eval/paper_water_one_step.py: reads what kind of file it is
        self.original = original                       # metatomic's own routine (None only in the built-in tests)
        self.models = []
        self.file = None
        self.passed_on = []                            # files handed to metatomic's own routine

    def __call__(self, path, extensions_directory=None):
        try:
            older = self.one_step.file_format(path) == "metatensor"
        except Exception:                              # not an archive this program can read: not ours to judge
            older = False
        if not older:
            if self.original is None:
                raise ValueError(f"{path} was not exported for the older interface; run it with eval/paper_water.py itself")
            self.passed_on.append(os.path.abspath(str(path)))
            return self.original(path, extensions_directory=extensions_directory)
        import metatensor.torch.atomistic as old_api
        import metatomic.torch as new_api
        model = OlderFormatModel(old_api.load_atomistic_model(path, extensions_directory=extensions_directory), old_api, new_api)
        self.models.append(model)
        self.file = os.path.abspath(path)
        return model

    def record(self):
        return {"model_file": self.file, "model_sha256": None if self.file is None else self.one_step.sha256_of(self.file),
                "exported_for": None if self.file is None else self.one_step.file_format(self.file),
                "whole_box_handling_of_the_stored_code": None if self.file is None else self.one_step.whole_box_handling(self.file),
                "models_loaded": len(self.models), "model_calls": sum(m.calls for m in self.models),
                "files_loaded_by_metatomic_itself": list(self.passed_on)}


def split_arguments(argv):
    """Our own arguments (before "--") and the runner's (after it): (label, the runner's arguments)."""
    if "--" not in argv:
        raise ValueError('the arguments of eval/paper_water.py have to follow a "--"')
    own, theirs = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    if len(own) != 2 or own[0] != "--label" or not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", own[1]):
        raise ValueError('before the "--": --label and a short name in small letters, digits and underscores')
    return own[1], theirs


def value_of(arguments, flag):
    """The value that follows a flag in the runner's arguments; the flag has to be there exactly once."""
    if arguments.count(flag) != 1 or arguments.index(flag) == len(arguments) - 1:
        raise ValueError(f"{flag} has to be given exactly once, with a value")
    return arguments[arguments.index(flag) + 1]


def check_runner_arguments(label, theirs, file_format):
    """Stops with a ValueError unless the runner's arguments describe a model run with a file of the older interface, in
    a folder that lies in a folder named after the label. Returns the run's folder as an absolute path (the runner
    changes the working folder into the run's folder and stays there)."""
    if "--selftest" in theirs:
        raise ValueError("--selftest of eval/paper_water.py is not run through this program")
    if value_of(theirs, "--kind") != "flashmd":
        raise ValueError("only model runs load a model file: --kind flashmd")
    model = value_of(theirs, "--model")
    if not os.path.isfile(model):
        raise ValueError(f"the model file {model} does not exist")
    if file_format(model) != "metatensor":
        raise ValueError(f"{model} was not exported for the older interface; run it with eval/paper_water.py itself")
    out_dir = os.path.abspath(value_of(theirs, "--out_dir"))
    if os.path.basename(os.path.dirname(out_dir)) != label:
        raise ValueError(f"the run's folder has to lie in a folder named {label} (the label); got {out_dir}")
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


def check(path, one_step):
    """One step from the authors' start state through flashmd's stepper with the stand-in model, against the same step
    through the older interface directly. Returns (largest difference of the new momenta divided by their root mean
    square, largest difference of the displacements in A, number of calls of the file's model)."""
    import numpy as np
    import torch
    import metatomic.torch as new_api
    from flashmd.stepper import FlashMDStepper
    direct = one_step.Model(path)
    atoms = one_step.states(0)[0][1]
    numbers, masses = atoms.get_atomic_numbers(), atoms.get_masses()
    pos, cell, mom = atoms.get_positions(), np.asarray(atoms.get_cell()), atoms.get_momenta()
    direct.step(numbers, pos, cell, mom, masses)                    # thrown away: a model's first call in a fresh process can differ
    dq_direct, p_direct = direct.step(numbers, pos, cell, mom, masses)  # from all later calls on the same input (seen on the processor)
    loader = Loader(one_step)
    model = loader(path)
    t = lambda a: torch.tensor(np.asarray(a), dtype=direct.dtype)  # noqa: E731
    system = new_api.System(types=torch.tensor(numbers, dtype=torch.int32), positions=t(pos), cell=t(cell), pbc=torch.tensor([True, True, True]))
    system.add_data("momenta", direct._data(t(mom), True))          # laid out as flashmd.ipi.ipi_to_system lays them out
    system.add_data("masses", direct._data(t(masses), False))
    stepper = FlashMDStepper([model], direct.n, torch.device("cpu"))
    with torch.no_grad():
        stepper.step(system)                                         # thrown away, for the same reason
        calls_before = model.calls
        after = stepper.step(system)
    dq = (after.positions - system.positions).double().numpy()
    p = after.get_data("momenta").block().values.squeeze(-1).double().numpy()
    return float(np.abs(p - p_direct).max() / np.sqrt((p_direct ** 2).mean())), float(np.abs(dq - dq_direct).max()), model.calls - calls_before


def main(argv):
    import paper_water_one_step as one_step
    if argv == ["--selftest"]:
        return 0 if selftest(one_step) else 1
    if len(argv) == 2 and argv[0] == "--check":
        dp, dq, calls = check(argv[1], one_step)
        good = dp < 1e-4 and dq < 2e-5 and calls == 1
        print(f"{argv[1]}: through flashmd's stepper against the older interface directly: largest difference of the momenta "
              f"{dp:.1e} of their root mean square, of the displacements {dq:.1e} A; the file's model was called {calls} time(s): "
              + ("the same step" if good else "NOT the same step"))
        return 0 if good else 1
    try:
        label, theirs = split_arguments(argv)
        out_dir = check_runner_arguments(label, theirs, one_step.file_format)
    except ValueError as err:
        print("not run:", err)
        return 1
    existed = os.path.exists(out_dir)                 # the runner refuses a folder that exists; then nothing is added to it

    import metatomic.torch                            # the runner takes load_atomistic_model from this module when it loads its model
    loader = Loader(one_step, metatomic.torch.load_atomistic_model)
    metatomic.torch.load_atomistic_model = loader
    print(f"model files of the older interface are loaded through metatensor.torch.atomistic (label {label})", flush=True)

    sys.argv = [RUNNER] + theirs
    try:
        runpy.run_path(RUNNER, run_name="__main__")
        code = 0
    except SystemExit as err:
        code = err.code if isinstance(err.code, int) else (0 if err.code is None else 1)
    done = None if existed else steps_done(out_dir)   # a folder that was there before is another run's: not read, not written
    record = dict(loader.record(), label=label, steps_done=done, exit_code_of_paper_water=code)
    # one call of the file's model for every step. A run that was interrupted has been called more often than the
    # steps it recorded (it records whole blocks); that is the runner's own exit code 3, not a fault of the model.
    void = bool(done) and (record["model_calls"] < done or (code in (0, 2) and record["model_calls"] != done) or record["models_loaded"] != 1)
    if void:
        print(f"the run did {done} steps, {record['models_loaded']} model(s) of the older interface were loaded and called "
              f"{record['model_calls']} times: this run is not what it claims to be")
    if not existed and os.path.isdir(out_dir):
        with open(os.path.join(out_dir, "older_format.json"), "x") as f:
            json.dump(record, f, indent=1)
    print(json.dumps(record))
    return 4 if void else code


# ---------------------------------------------------------------- built-in tests (no model, no graphics card)

def selftest(one_step):
    import tempfile
    import zipfile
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

    ok(split_arguments(["--label", "first_upload", "--", "--kind", "flashmd"]) == ("first_upload", ["--kind", "flashmd"]), "arguments are split at the --")
    refuses(lambda: split_arguments(["--label", "first_upload", "--kind", "flashmd"]), "no --")
    refuses(lambda: split_arguments(["--label", "First Upload", "--", "x"]), "a label with capitals or spaces")
    refuses(lambda: split_arguments(["--", "x"]), "no label")
    ok(value_of(["--a", "1", "--b", "2"], "--b") == "2", "value of a flag")
    refuses(lambda: value_of(["--a", "1", "--a", "2"], "--a"), "a flag given twice")
    refuses(lambda: value_of(["--a"], "--a"), "a flag without a value")

    with tempfile.TemporaryDirectory() as d:
        def write(path, kind):
            with zipfile.ZipFile(path, "w") as z:
                z.writestr(f"top/extra/{kind}-version", "x")
                z.writestr("top/" + one_step.STORED_CODE, "x = torch.mean(delta_mq, [0])")
                z.writestr("top/data/0", "abcd")
        older, newer = os.path.join(d, "older.pt"), os.path.join(d, "newer.pt")
        write(older, "metatensor")
        write(newer, "metatomic")
        base = ["--kind", "flashmd", "--model", older, "--step_fs", "4", "--out_dir", os.path.join(d, "first_upload", "m4_Ton_Foff")]
        ok(check_runner_arguments("first_upload", base, one_step.file_format) == os.path.join(d, "first_upload", "m4_Ton_Foff"), "a run as it should be")
        here = os.getcwd()
        os.chdir(d)
        try:
            relative = ["--kind", "flashmd", "--model", "older.pt", "--out_dir", "first_upload/m4_Ton_Foff"]
            ok(check_runner_arguments("first_upload", relative, one_step.file_format) == os.path.join(os.path.realpath(d), "first_upload", "m4_Ton_Foff")
               or check_runner_arguments("first_upload", relative, one_step.file_format) == os.path.join(d, "first_upload", "m4_Ton_Foff"), "a relative folder is made absolute")
        finally:
            os.chdir(here)
        refuses(lambda: check_runner_arguments("other", base, one_step.file_format), "a folder not named after the label")
        refuses(lambda: check_runner_arguments("first_upload", [x if x != older else newer for x in base], one_step.file_format), "a file of the newer interface")
        refuses(lambda: check_runner_arguments("first_upload", [x if x != older else os.path.join(d, "none.pt") for x in base], one_step.file_format), "a file that does not exist")
        refuses(lambda: check_runner_arguments("first_upload", [x if x != "flashmd" else "reference" for x in base], one_step.file_format), "an ordinary simulation")
        refuses(lambda: check_runner_arguments("first_upload", base + ["--selftest"], one_step.file_format), "the runner's own tests")
        refuses(lambda: check_runner_arguments("first_upload", [x for x in base if x not in ("--model", older)], one_step.file_format), "no model file")

        loader = Loader(one_step)
        refuses(lambda: loader(newer), "without metatomic's own routine, the loader refuses a file of the newer interface")
        ok(loader.record()["models_loaded"] == 0 and loader.record()["model_file"] is None, "nothing loaded, nothing recorded")
        seen = []
        passing = Loader(one_step, lambda path, extensions_directory=None: seen.append((path, extensions_directory)) or "theirs")
        ok(passing(newer) == "theirs" and passing(newer, extensions_directory="e") == "theirs" and seen == [(newer, None), (newer, "e")],
           "a file of the newer interface goes to metatomic's own routine, with its arguments")
        ok(passing(os.path.join(d, "no_such_file.pt")) == "theirs", "so does anything this program cannot read")
        r = passing.record()
        ok(r["models_loaded"] == 0 and r["model_calls"] == 0 and r["files_loaded_by_metatomic_itself"][:2] == [newer, newer] and len(r["files_loaded_by_metatomic_itself"]) == 3,
           "what was passed on is recorded")

        # the adapter, with made-up interfaces: what flashmd asks of a model, and what the model of the file is given
        class Request:
            def __init__(self, cutoff, full_list, strict):
                self.cutoff, self.full_list, self.strict, self.length_unit = cutoff, full_list, strict, ""

        class System:
            def __init__(self, types, positions, cell, pbc):
                self.types, self.positions, self.cell, self.pbc, self.lists, self.data = types, positions, cell, pbc, [], {}

            def add_neighbor_list(self, request, block):
                self.lists.append((request, block))

            def get_neighbor_list(self, request):
                return next(block for r, block in self.lists if r is request)

            def add_data(self, name, value):
                self.data[name] = value

            def get_data(self, name):
                return self.data[name]

        class Output:
            def __init__(self, quantity="", unit="", per_atom=False, explicit_gradients=()):
                self.quantity, self.unit, self.per_atom, self.explicit_gradients = quantity, unit, per_atom, list(explicit_gradients)

        class Options:
            def __init__(self, length_unit, outputs, selected_atoms=None):
                self.length_unit, self.outputs, self.selected_atoms = length_unit, outputs, selected_atoms

        class Api:
            NeighborListOptions, ModelOutput, ModelEvaluationOptions = Request, Output, Options

        Api.System = System

        class Inner:
            def __init__(self):
                self.module = type("M", (), {"base_time_step": 0.25})()
                self.request = Request(5.0, True, True)
                self.request.length_unit = "angstrom"
                self.seen = []
                self.moved = None

            def requested_neighbor_lists(self):
                return [self.request]

            def capabilities(self):
                return "capabilities"

            def to(self, device):
                self.moved = device
                return self

            def __call__(self, systems, options, check_consistency):
                self.seen.append((systems, options, check_consistency))
                return {"answer": 1}

        inner = Inner()
        model = OlderFormatModel(inner, Api, Api)
        asked = model.requested_neighbor_lists()
        ok(len(asked) == 1 and asked[0] is not inner.request and (asked[0].cutoff, asked[0].full_list, asked[0].strict, asked[0].length_unit) == (5.0, True, True, "angstrom"),
           "the neighbour list asked of flashmd is the file's own request")
        ok(model.requested_neighbor_lists()[0] is asked[0], "the same request object every time")
        ok(model.capabilities() == "capabilities" and model.module.base_time_step == 0.25, "capabilities and time step are the file's")
        ok(model.to("cuda") is model and inner.moved == "cuda", "moving to the card moves the file's model")
        s = System("types", "positions", "cell", "pbc")
        s.add_neighbor_list(asked[0], "pairs")
        s.add_data("momenta", "p")
        s.add_data("masses", "m")
        answer = model([s], Options("Angstrom", {"mtt::p_16": Output(per_atom=True)}), check_consistency=False)
        got_systems, got_options, got_check = inner.seen[0]
        g = got_systems[0]
        ok(answer == {"answer": 1} and model.calls == 1 and got_check is False, "the file's model is called once and its answer handed back")
        ok(g is not s and (g.types, g.positions, g.cell, g.pbc) == ("types", "positions", "cell", "pbc"), "atoms, positions, cell and periodicity are carried over")
        ok(g.lists == [(inner.request, "pairs")] and g.data == {"momenta": "p", "masses": "m"}, "neighbour list (under the file's own request), momenta and masses are carried over")
        ok(got_options.length_unit == "Angstrom" and list(got_options.outputs) == ["mtt::p_16"] and got_options.outputs["mtt::p_16"].per_atom is True,
           "the outputs asked for are carried over")
        refuses(lambda: model([s], Options("Angstrom", {}, selected_atoms="some")), "a selection of atoms")
        # steps_done
        run = os.path.join(d, "run")
        os.makedirs(run)
        ok(steps_done(run) is None, "no record, no steps")
        with open(os.path.join(run, "summary.json"), "w") as f:
            json.dump({"steps_done": 7}, f)
        ok(steps_done(run) == 7, "steps from the summary")
    print("ALL PASS" if n[1] == 0 else f"{n[1]} FAILED", f"({n[0]} checks)")
    return n[1] == 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
