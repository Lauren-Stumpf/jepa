"""
Training configs for the one set of organic models at ten step lengths (experiments/R12/card.md, section "One set
of organic models with the vibration chat").

  ten models that predict the momentum itself:  1, 4, 8, 9, 11, 12, 15, 16, 32, 64 fs
                                                 data/organic_steps/organic<step>      name flashmd_organic<step>_steps
  one model at 1 fs that predicts the CHANGE of each momentum (what the FlashMD paper does for short steps):
                                                 data/organic_steps/organic1_change    name flashmd_organic1_steps_change

All eleven come from configs/flashmd_organic8_scratch.yaml, the recipe of our 8 fs organic model: same network, 100
epochs, same learning rate, same seed. Each new config is that file with these entries changed and nothing else:
  - the step length (architecture.training.timestep; for 8 fs it stays 8);
  - the three data paths;
  - the name of the run and the Weights and Biases project (jepa-flashmd-experiments for all eleven);
  - for the change model only: architecture.model.predict_momenta_as_difference, false -> true. Its data set holds
    the target that goes with this setting (data/make_change_set.py).
The script checks this by loading the base and every new file and comparing every entry.

Nothing is overwritten: an existing config stops the script.

  python scripts/make_steps_configs.py            writes the eleven configs
  python scripts/make_steps_configs.py --check    writes nothing; rebuilds each config, compares it with the file, and
                                                  checks in which entries the eleven differ from each other
"""

import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = "jepa-flashmd-experiments"
BASE, BASE_STEP, BASE_DATA = "configs/flashmd_organic8_scratch.yaml", 8, "data/organic8/"
DATA_ROOT = "data/organic_steps"
STEPS = (1, 4, 8, 9, 11, 12, 15, 16, 32, 64)
CHANGE_STEP = 1                                              # the one step length that also gets a model predicting the change
MODELS = tuple((s, False) for s in STEPS) + ((CHANGE_STEP, True),)      # (step length in fs, predicts the change of momentum)
PATHS = tuple(f"{part}.systems.read_from" for part in ("training_set", "validation_set", "test_set"))
DIFFERENCE = "architecture.model.predict_momenta_as_difference"


def name_of(step, change=False):
    return f"flashmd_organic{step}_steps" + ("_change" if change else "")


def data_of(step, change=False):
    return f"{DATA_ROOT}/organic{step}" + ("_change" if change else "") + "/"


def flat(d, prefix=""):
    """A nested config as {dotted key: value}."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def build(step, change=False):
    """The text of the config for one model."""
    text = open(os.path.join(ROOT, BASE)).read()
    base = yaml.safe_load(text)
    base_name = base["wandb"]["name"]
    name, data = name_of(step, change), data_of(step, change)
    lines, n_step, n_diff = [], 0, 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("timestep:"):
            assert stripped.split("#")[0].split(":")[1].strip() == str(BASE_STEP), f"unexpected timestep line: {line}"
            line = line[:line.index("timestep:")] + f"timestep: {step}            # fs; made by scripts/make_steps_configs.py from {BASE}"
            n_step += 1
        elif stripped.startswith("predict_momenta_as_difference:"):
            assert stripped.split("#")[0].split(":")[1].strip() == "false", f"unexpected line: {line}"
            what = ("true    # this model predicts the change of each momentum; its data set holds the matching target (data/make_change_set.py)" if change
                    else "false   # the momentum itself, as for every step length of this set")
            line = line[:line.index("predict_momenta_as_difference:")] + "predict_momenta_as_difference: " + what
            n_diff += 1
        elif stripped.startswith("#"):                      # comments: keep them true for the new config
            line = line.replace(base_name, name).replace(BASE_DATA.rstrip("/"), data.rstrip("/"))
            line = line.replace("subset of the Zenodo 8 fs file", f"pairs {step} fs apart (data/make_organic_strides.py: exact dynamics from the starting states of the Zenodo 8 fs file)")
            line = line.replace("stored mass-scaled (paper Eq. 6); evaluate with --scaled_targets.",
                                "stored mass-scaled (paper Eq. 6); evaluate with --scaled_targets" + (" and --momenta_difference." if change else "."))
        else:
            line = line.replace(BASE_DATA, data)
            if stripped.startswith("name:") and base_name in line:
                line = line.replace(base_name, name)
            if stripped.startswith("project:"):
                line = line[:line.index("project:")] + f"project: {PROJECT}"
        lines.append(line)
    assert n_step == 1 and n_diff == 1, "expected exactly one timestep line and one predict_momenta_as_difference line"
    new_text = "\n".join(lines) + "\n"
    a, b = flat(base), flat(yaml.safe_load(new_text))
    assert a.keys() == b.keys(), "the new config has different entries than the base"
    changed = sorted(k for k in a if a[k] != b[k])
    expected = sorted((["architecture.training.timestep"] if step != BASE_STEP else []) + ([DIFFERENCE] if change else [])
                      + ["wandb.name", "wandb.project"] + list(PATHS))
    assert changed == expected, f"{name}: entries changed {changed}, expected {expected}"
    assert b["architecture.training.timestep"] == step and b["wandb.name"] == name and b["wandb.project"] == PROJECT
    assert all(b[f"{part}.systems.read_from"] == f"{data}{f}.xyz" for part, f in (("training_set", "train"), ("validation_set", "val"), ("test_set", "test")))
    assert b[DIFFERENCE] is change and b["seed"] == a["seed"]
    return name, new_text


def differences(texts):
    """How the eleven differ from each other. Returns (entries in which the ten momentum models differ, entries in
    which the change model differs from the momentum model of the same step, True if both are as allowed)."""
    flats = {m: flat(yaml.safe_load(t)) for m, t in texts.items()}
    direct = [flats[(s, False)] for s in STEPS]
    among = sorted({k for f in direct for k in f if f[k] != direct[0][k]})
    a, b = flats[(CHANGE_STEP, False)], flats[(CHANGE_STEP, True)]
    pair = sorted(k for k in a if a[k] != b[k])
    ok = set(among) == {"architecture.training.timestep", "wandb.name", *PATHS} and pair == sorted([DIFFERENCE, "wandb.name", *PATHS])
    return among, pair, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    built = {m: build(*m) for m in MODELS}
    todo = [(os.path.join(ROOT, "configs", f"{name}.yaml"), name, text) for name, text in built.values()]
    among, pair, ok = differences({m: text for m, (_, text) in built.items()})
    if args.check:
        missing = [name for path, name, text in todo if not os.path.exists(path)]
        if missing:
            sys.exit(f"configs that are missing: {missing}")
        bad = [name for path, name, text in todo if open(path).read() != text]
        print("every config equals what this script builds" if not bad else f"configs that differ from what this script builds: {bad}")
        # the two lists below are read from the files in configs/, not from what this script would build
        on_disk = {m: open(os.path.join(ROOT, "configs", f"{built[m][0]}.yaml")).read() for m in MODELS}
        among, pair, ok = differences(on_disk)
        print(f"entries in which the ten momentum configs in configs/ differ from each other: {among}")
        print(f"entries in which the 1 fs change config in configs/ differs from the 1 fs momentum config: {pair}")
        print("only the step, the names and the data, and for the change model its target setting" if ok else "MORE (OR LESS) THAN ALLOWED")
        sys.exit(1 if bad or not ok else 0)
    assert ok, f"the configs would differ in more than allowed: {among}, {pair}"
    existing = [path for path, _, _ in todo if os.path.exists(path)]
    if existing:
        sys.exit(f"these configs exist; nothing is overwritten: {existing}")
    for path, name, text in todo:
        with open(path, "w") as f:
            f.write(text)
        cfg = yaml.safe_load(text)
        print(f"wrote configs/{name}.yaml: step {cfg['architecture']['training']['timestep']} fs, {cfg['architecture']['training']['num_epochs']} epochs, "
              f"predicts the {'change of the momentum' if cfg['architecture']['model']['predict_momenta_as_difference'] else 'momentum itself'}, "
              f"data {os.path.dirname(cfg['training_set']['systems']['read_from'])}")


if __name__ == "__main__":
    main()
