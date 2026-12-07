"""
Training configs for R12: the same recipe as our existing models, at other step lengths.

  water    8, 32, 64 fs   from configs/flashmd_water16_scratch.yaml     (300 epochs, data/water/pairs/<step>fs)
  organic  4, 16, 32, 64  from configs/flashmd_organic8_scratch.yaml    (100 epochs, data/organic<step>)

Each new config is the base config with four things changed and nothing else: the step length (timestep), the three
data paths, the name of the run, and the Weights and Biases project (the new runs go to jepa-flashmd-experiments; the
old project jepa-flashmd is not written to). The script checks this by loading both files and comparing every entry.
Like the 4, 8 and 16 fs models we have, the new models predict the momentum itself, not its change.

Nothing is overwritten: an existing config stops the script.

  python scripts/make_r12_configs.py            writes the seven configs
  python scripts/make_r12_configs.py --check    writes nothing; rebuilds each config and compares it with the file
"""

import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = "jepa-flashmd-experiments"
ARMS = (
    # (base config, step length of the base, data path of the base, new step lengths, data path pattern, name pattern)
    ("configs/flashmd_water16_scratch.yaml", 16, "data/water/pairs/16fs/", (8, 32, 64), "data/water/pairs/{s}fs/", "flashmd_water{s}_scratch"),
    ("configs/flashmd_organic8_scratch.yaml", 8, "data/organic8/", (4, 16, 32, 64), "data/organic{s}/", "flashmd_organic{s}_scratch"),
)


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


def build(base_path, base_step, base_data, step, data_pattern, name_pattern):
    """The text of the new config, and the list of entries in which it differs from the base."""
    text = open(os.path.join(ROOT, base_path)).read()
    base = yaml.safe_load(text)
    base_name = base["wandb"]["name"]
    name, data = name_pattern.format(s=step), data_pattern.format(s=step)
    lines, n_step = [], 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("timestep:"):
            assert stripped.split("#")[0].split(":")[1].strip() == str(base_step), f"{base_path}: unexpected timestep line: {line}"
            line = line[:line.index("timestep:")] + f"timestep: {step}            # fs; made by scripts/make_r12_configs.py from {base_path}"
            n_step += 1
        elif stripped.startswith("#"):                      # comments: keep them true for the new step length
            line = line.replace(base_name, name).replace(f"{base_step} fs stride", f"{step} fs stride").replace(base_data.rstrip("/"), data.rstrip("/"))
            line = line.replace("subset of the Zenodo 8 fs file", f"data at a step of {step} fs (targets from data/make_organic_strides.py, "
                                "starting states of the Zenodo 8 fs file)")
        else:
            line = line.replace(base_data, data)
            if stripped.startswith("name:") and base_name in line:
                line = line.replace(base_name, name)
            if stripped.startswith("project:"):
                line = line[:line.index("project:")] + f"project: {PROJECT}"
        lines.append(line)
    assert n_step == 1, f"{base_path}: expected exactly one timestep line"
    new_text = "\n".join(lines) + "\n"
    a, b = flat(base), flat(yaml.safe_load(new_text))
    assert a.keys() == b.keys(), "the new config has different entries than the base"
    changed = sorted(k for k in a if a[k] != b[k])
    expected = sorted(["architecture.training.timestep", "wandb.name", "wandb.project"]
                      + [f"{part}.systems.read_from" for part in ("training_set", "validation_set", "test_set")])
    assert changed == expected, f"{name}: entries changed {changed}, expected {expected}"
    assert b["architecture.training.timestep"] == step and b["wandb.name"] == name and b["wandb.project"] == PROJECT
    assert all(b[f"{part}.systems.read_from"] == f"{data}{f}.xyz" for part, f in (("training_set", "train"), ("validation_set", "val"), ("test_set", "test")))
    assert b["architecture.model.predict_momenta_as_difference"] is False
    return name, new_text, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    todo = []
    for base_path, base_step, base_data, steps, data_pattern, name_pattern in ARMS:
        for s in steps:
            name, text, changed = build(base_path, base_step, base_data, s, data_pattern, name_pattern)
            todo.append((os.path.join(ROOT, "configs", f"{name}.yaml"), name, text, base_path))
    if args.check:
        bad = [name for path, name, text, _ in todo if not os.path.exists(path) or open(path).read() != text]
        print("every config equals what this script builds" if not bad else f"configs that are missing or differ: {bad}")
        sys.exit(1 if bad else 0)
    existing = [path for path, _, _, _ in todo if os.path.exists(path)]
    if existing:
        sys.exit(f"these configs exist; nothing is overwritten: {existing}")
    for path, name, text, base_path in todo:
        with open(path, "w") as f:
            f.write(text)
        cfg = yaml.safe_load(text)
        print(f"wrote configs/{name}.yaml from {base_path}: step {cfg['architecture']['training']['timestep']} fs, {cfg['architecture']['training']['num_epochs']} epochs, "
              f"data {os.path.dirname(cfg['training_set']['systems']['read_from'])}")


if __name__ == "__main__":
    main()
