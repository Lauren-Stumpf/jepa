"""
Training configs for R15 (experiments/R15/card.md): six organic models that differ in the step length only.

  steps 1, 8, 9, 11, 12, 15 fs, each from configs/flashmd_organic8_scratch.yaml (the recipe of our 8 fs organic model:
  same network, 100 epochs, same learning rate, same seed 0, the momentum itself as target), reading data/r15/organic<step>.

Each new config is the base config with these entries changed and nothing else: the step length (timestep; not for
8 fs), the three data paths, the name of the run, and the Weights and Biases project (jepa-flashmd-experiments; the
old project is not written to). The script checks this by loading both files and comparing every entry.

Nothing is overwritten: an existing config stops the script.

  python scripts/make_r15_configs.py            writes the six configs
  python scripts/make_r15_configs.py --check    writes nothing; rebuilds each config and compares it with the file
"""

import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = "jepa-flashmd-experiments"
BASE, BASE_STEP, BASE_DATA = "configs/flashmd_organic8_scratch.yaml", 8, "data/organic8/"
STEPS = (1, 8, 9, 11, 12, 15)


def name_of(step):
    return f"flashmd_organic{step}_r15"


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def build(step):
    """The text of the config for one step length."""
    text = open(os.path.join(ROOT, BASE)).read()
    base = yaml.safe_load(text)
    base_name = base["wandb"]["name"]
    name, data = name_of(step), f"data/r15/organic{step}/"
    lines, n_step = [], 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("timestep:"):
            assert stripped.split("#")[0].split(":")[1].strip() == str(BASE_STEP), f"unexpected timestep line: {line}"
            line = line[:line.index("timestep:")] + f"timestep: {step}            # fs; made by scripts/make_r15_configs.py from {BASE}"
            n_step += 1
        elif stripped.startswith("#"):                      # comments: keep them true for the new config
            line = line.replace(base_name, name).replace(BASE_DATA.rstrip("/"), data.rstrip("/"))
            line = line.replace("large stride: predict momenta directly (paper)", "the momentum itself for every step length of R15, so that the models differ in the step only")
            line = line.replace("subset of the Zenodo 8 fs file", f"pairs {step} fs apart (data/make_r15_pairs.py: exact dynamics from the starting states of the Zenodo 8 fs file)")
        else:
            line = line.replace(BASE_DATA, data)
            if stripped.startswith("name:") and base_name in line:
                line = line.replace(base_name, name)
            if stripped.startswith("project:"):
                line = line[:line.index("project:")] + f"project: {PROJECT}"
            line = line.replace("# large stride: predict momenta directly (paper)", "# the momentum itself for every step length of R15, so that the models differ in the step only")
        lines.append(line)
    assert n_step == 1
    new_text = "\n".join(lines) + "\n"
    a, b = flat(base), flat(yaml.safe_load(new_text))
    assert a.keys() == b.keys(), "the new config has different entries than the base"
    changed = sorted(k for k in a if a[k] != b[k])
    expected = sorted((["architecture.training.timestep"] if step != BASE_STEP else []) + ["wandb.name", "wandb.project"]
                      + [f"{part}.systems.read_from" for part in ("training_set", "validation_set", "test_set")])
    assert changed == expected, f"{name}: entries changed {changed}, expected {expected}"
    assert b["architecture.training.timestep"] == step and b["wandb.name"] == name and b["wandb.project"] == PROJECT
    assert all(b[f"{part}.systems.read_from"] == f"{data}{f}.xyz" for part, f in (("training_set", "train"), ("validation_set", "val"), ("test_set", "test")))
    assert b["architecture.model.predict_momenta_as_difference"] is False and b["seed"] == a["seed"]
    return name, new_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    todo = [(os.path.join(ROOT, "configs", f"{name_of(s)}.yaml"),) + build(s) for s in STEPS]
    if args.check:
        bad = [name for path, name, text in todo if not os.path.exists(path) or open(path).read() != text]
        # and the six configs differ from each other in the step, the name and the data paths only
        flats = [flat(yaml.safe_load(text)) for _, _, text in todo]
        allowed = {"architecture.training.timestep", "wandb.name"} | {f"{p}.systems.read_from" for p in ("training_set", "validation_set", "test_set")}
        differ = sorted({k for f in flats for k in f if f[k] != flats[0][k]})
        fair = set(differ) <= allowed
        print("every config equals what this script builds" if not bad else f"configs that are missing or differ: {bad}")
        print(f"entries in which the six configs differ from each other: {differ}: {'only the step, the name and the data' if fair else 'MORE THAN ALLOWED'}")
        sys.exit(1 if bad or not fair else 0)
    existing = [path for path, _, _ in todo if os.path.exists(path)]
    if existing:
        sys.exit(f"these configs exist; nothing is overwritten: {existing}")
    for path, name, text in todo:
        with open(path, "w") as f:
            f.write(text)
        cfg = yaml.safe_load(text)
        print(f"wrote configs/{name}.yaml: step {cfg['architecture']['training']['timestep']} fs, {cfg['architecture']['training']['num_epochs']} epochs, "
              f"data {os.path.dirname(cfg['training_set']['systems']['read_from'])}")


if __name__ == "__main__":
    main()
