"""One step of a published FlashMD model on the paper's water box, shown from many directions
(experiments/paper_water/card.md, "One-step measurement").

Why: in the 100 ps runs the 1 fs and 4 fs models heat the water only when the box is turned to a new random direction
(or mirrored) before every step. If the model's answer, turned back, were the same from every direction, turning
could change nothing. This program measures directly how much the answer differs between directions, for one state
and one step, and what that difference looks like.

What is done for one model file and one state (positions, momenta, cell):
  for each frame R (the identity, the inversion, and n random rotations of which half are also mirror images)
      the state is turned as flashmd's own step does it (positions, momenta and cell vectors times R transposed),
      the model takes one step, and the new momenta and the displacements are turned back (times R);
  the turned-back answers are compared between frames.

Numbers reported (momenta in ASE units, energies as temperature: 1 K per atom = 1.5 kB per atom):
  kick_K            the kinetic energy of the frame-to-frame differences of the new momenta: the mean over random
                    frames of sum_i |p_i(frame) - mean over frames|^2 / (2 m_i), per atom, in K. If the frame changes
                    at random from step to step, this is the kinetic energy each step adds on average (differences
                    in a new random direction at every step add up like random kicks).
  kick_mirror_K     the same for two frames only, the identity and the inversion (variance of two values).
  kick_H_K, kick_O_K   kick_K for the hydrogen and for the oxygen atoms alone (per atom of that kind).
  in the model's own axes: the differences are turned into each frame's own axes (times R transposed) and averaged
                    over frames and over the atoms of a kind. same_vector_K is the kinetic energy of these two mean
                    vectors (one for hydrogen, one for oxygen) alone: the part of kick_K that is one fixed vector per
                    kind of atom in the model's axes. total_momentum_per_atom is what each mean vector implies for a
                    shift "dP times (1/N - m_i/M)" (see the card). Caution: in this box the two mean vectors are tied
                    (every answer has the same total momentum, so 128 c_H + 64 c_O = 0), and the two estimates of dP/N
                    are equal by construction; they are no test of where the difference comes from.
  spread_dq_A       root mean square over atoms and random frames of the differences of the displacements, in A.

Model files of both kinds are loaded with the interface they were exported for and run with the code stored inside
them: files exported with metatomic (the ones on the authors' page since 1 June 2025) through metatomic.torch, as
flashmd's stepper does; files exported with metatensor (the first upload of 25 May 2025) through
metatensor.torch.atomistic. The neighbour list is computed by metatrain's own routine in both cases.

"transplant" writes an archive that has the stored code and everything else of one file and the weight arrays
(entries data/<n>) of another: the two must have the same list of entries data/<n> with the same sizes. It is used
to tell apart what the weights do and what the stored code does.

Usage (in the FlashMD environment; no graphics card is needed):
  python eval/paper_water_one_step.py measure --model <file> [--model <file> ...] [--frames 24] [--thermal_seeds 3] [--out result.json]
  python eval/paper_water_one_step.py transplant --code_from <file> --weights_from <file> --out <new file>
  python eval/paper_water_one_step.py --selftest
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile

import numpy as np

KB = 8.617333262e-5                     # eV per K
START = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "paper_water", "water.xyz")
START_SHA256_FROM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_water.py")
STORED_CODE = "code/__torch__/metatrain/experimental/nanopet/model.py"


# ------------------------------------------------------------------------------------------------ archives
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def archive_entries(path):
    """(top folder, {name without the top folder: ZipInfo}) of a model archive."""
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
    tops = {i.filename.split("/", 1)[0] for i in infos}
    if len(tops) != 1 or any("/" not in i.filename for i in infos):
        raise ValueError(f"{path}: not a model archive with one top folder")
    return tops.pop(), {i.filename.split("/", 1)[1]: i for i in infos}


def file_format(path):
    """'metatomic' or 'metatensor': the interface a model file was exported for."""
    _, names = archive_entries(path)
    new, old = "extra/metatomic-version" in names, "extra/metatensor-version" in names
    if new == old:
        raise ValueError(f"{path}: cannot tell which interface it was exported for")
    return "metatomic" if new else "metatensor"


def whole_box_handling(path):
    """Which of the two ways of keeping the whole-box motion the model code stored in the file uses."""
    top, names = archive_entries(path)
    if STORED_CODE not in names:
        return "no nanopet model code in the file"
    with zipfile.ZipFile(path) as z:
        text = z.read(top + "/" + STORED_CODE).decode()
    equal_momentum = "torch.mean(delta_mq, [0])" in text
    equal_velocity = "velocities_com_old_s" in text
    if equal_momentum == equal_velocity:
        return "not recognised"
    return "equal momentum shift for every atom" if equal_momentum else "equal velocity shift for every atom"


def transplant(code_from, weights_from, out):
    """Write `out`: every entry of code_from, except that each entry data/<n> has the bytes of weights_from's entry
    of the same name. Refuses unless both files have the same entries data/<n> with the same sizes. All entries are
    written uncompressed, so the result depends only on the two inputs."""
    if os.path.exists(out):
        raise ValueError(f"{out} exists; nothing is written")
    top_c, names_c = archive_entries(code_from)
    top_w, names_w = archive_entries(weights_from)
    data_c = {n: i.file_size for n, i in names_c.items() if n.startswith("data/")}
    data_w = {n: i.file_size for n, i in names_w.items() if n.startswith("data/")}
    if not data_c or data_c != data_w:
        raise ValueError("the two files do not have the same weight arrays (names and sizes of the entries data/<n>)")
    with zipfile.ZipFile(code_from) as zc, zipfile.ZipFile(weights_from) as zw, zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_STORED) as zo:
        for info in zc.infolist():                      # the order of code_from is kept
            name = info.filename.split("/", 1)[1]
            blob = zw.read(top_w + "/" + name) if name in data_c else zc.read(info)
            new = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            new.compress_type = zipfile.ZIP_STORED
            new.external_attr = info.external_attr
            zo.writestr(new, blob)
    os.replace(out + ".part", out)
    # read back: code and the rest from code_from, weights from weights_from
    top_o, names_o = archive_entries(out)
    with zipfile.ZipFile(out) as zo, zipfile.ZipFile(code_from) as zc, zipfile.ZipFile(weights_from) as zw:
        if top_o != top_c or list(names_o) != list(names_c):
            raise ValueError("the written file does not have the entries of code_from")
        for name in names_c:
            want = zw.read(top_w + "/" + name) if name in data_c else zc.read(top_c + "/" + name)
            if zo.read(top_o + "/" + name) != want:
                raise ValueError(f"the written file's entry {name} is not what it should be")
    return {"out": out, "sha256": sha256_of(out), "code_from": code_from, "code_from_sha256": sha256_of(code_from),
            "weights_from": weights_from, "weights_from_sha256": sha256_of(weights_from), "weight_arrays": len(data_c),
            "weight_bytes": int(sum(data_c.values()))}


# ------------------------------------------------------------------------------------------------ frames
def random_rotation(rng):
    """A rotation matrix drawn uniformly (from a random unit quaternion)."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def make_frames(n_random, seed):
    """[(name, R)]: the identity, the inversion, then n_random random rotations; every second one is also mirrored."""
    rng = np.random.default_rng(seed)
    frames = [("identity", np.eye(3)), ("inversion", -np.eye(3))]
    for k in range(n_random):
        R = random_rotation(rng)
        frames.append((f"random {k} mirrored", -R) if k % 2 else (f"random {k}", R))
    return frames


# ------------------------------------------------------------------------------------------------ the numbers
def measures(frames, momenta_back, dq_back, masses, numbers):
    """The numbers at the top of this file from the turned-back answers: momenta_back[k], dq_back[k] of frame k."""
    names = [n for n, _ in frames]
    P, Q = np.asarray(momenta_back, float), np.asarray(dq_back, float)
    m = np.asarray(masses, float)
    n_atoms = len(m)
    per_atom_K = lambda e2_over_2m, count: float(e2_over_2m / (count * 1.5 * KB))  # noqa: E731
    random_ix = [k for k, n in enumerate(names) if n.startswith("random")]
    if len(random_ix) < 4:
        raise ValueError("at least four random frames are needed")
    Pr = P[random_ix]
    E = Pr - Pr.mean(axis=0)                                       # differences from the mean over random frames
    ke = (E ** 2).sum(axis=2) / (2 * m)                            # [frame, atom]
    unbiased = len(random_ix) / (len(random_ix) - 1.0)             # the mean was taken from the same frames
    out = {"frames": len(random_ix), "kick_K": per_atom_K(ke.sum(axis=1).mean() * unbiased, n_atoms)}
    for label, z in (("H", 1), ("O", 8)):
        sel = np.asarray(numbers) == z
        out[f"kick_{label}_K"] = per_atom_K(ke[:, sel].sum(axis=1).mean() * unbiased, int(sel.sum()))
    for label, keep in (("rotations_only", [k for k in random_ix if "mirrored" not in names[k]]), ("mirrored_only", [k for k in random_ix if "mirrored" in names[k]])):
        if len(keep) >= 2:
            Ek = P[keep] - P[keep].mean(axis=0)
            out[f"kick_{label}_K"] = per_atom_K(((Ek ** 2).sum(axis=2) / (2 * m)).sum(axis=1).mean() * len(keep) / (len(keep) - 1.0), n_atoms)
    half = 0.5 * (P[names.index("identity")] - P[names.index("inversion")])
    out["kick_mirror_K"] = per_atom_K(((half ** 2).sum(axis=1) / (2 * m)).sum(), n_atoms)
    # the differences in each frame's own axes
    W = np.stack([E[j] @ frames[k][1].T for j, k in enumerate(random_ix)])
    M_total = m.sum()
    same = 0.0
    for label, z in (("H", 1), ("O", 8)):
        sel = np.asarray(numbers) == z
        c = W[:, sel].mean(axis=(0, 1))                            # one vector for this kind of atom
        same += (c ** 2).sum() / (2 * m[sel]) @ np.ones(int(sel.sum()))
        factor = 1.0 / n_atoms - m[sel].mean() / M_total           # dP * (1/N - m_i/M) = c  ->  dP/N = c / (N * factor)
        out[f"mean_vector_{label}"] = [float(x) for x in c]
        out[f"total_momentum_per_atom_from_{label}"] = [float(x) for x in c / (n_atoms * factor)]
    out["same_vector_K"] = per_atom_K(same, n_atoms)
    # how steady that vector is from frame to frame: the hydrogen mean vector of each frame against the overall one
    sel_h = np.asarray(numbers) == 1
    per_frame = W[:, sel_h].mean(axis=1)
    overall = per_frame.mean(axis=0)
    out["hydrogen_vector_frame_to_frame"] = float(np.sqrt(((per_frame - overall) ** 2).sum(axis=1).mean()) / max(np.linalg.norm(overall), 1e-300))
    Qr = Q[random_ix]
    out["spread_dq_A"] = float(np.sqrt((((Qr - Qr.mean(axis=0)) ** 2).sum(axis=2)).mean() * unbiased))
    out["temperature_after_K"] = per_atom_K((((P[names.index("identity")]) ** 2).sum(axis=1) / (2 * m)).sum(), n_atoms)  # kinetic energy after the step, identity frame
    return out


# ------------------------------------------------------------------------------------------------ the models
class Model:
    """A model file loaded with the interface it was exported for; step() is one FlashMD step as flashmd's stepper
    takes it (the model's two outputs, the displacement divided and the momentum multiplied by the square root of the
    masses)."""

    def __init__(self, path):
        import torch
        self.torch = torch
        self.path = os.path.abspath(path)
        self.format = file_format(path)
        if self.format == "metatomic":
            import metatomic.torch as api
        else:
            import metatensor.torch.atomistic as api
        self.api = api
        self.model = api.load_atomistic_model(self.path)
        capabilities = self.model.capabilities()
        keys = [k for k in capabilities.outputs.keys() if "mtt::delta_" in k]
        if len(keys) != 1:
            raise ValueError(f"{path}: expected one displacement output, found {keys}")
        self.n = int(keys[0].split("_")[1])
        self.step_fs = self.n * float(self.model.module.base_time_step)
        self.dtype = getattr(torch, capabilities.dtype)
        self.options = api.ModelEvaluationOptions(length_unit="Angstrom", outputs={
            f"mtt::delta_{self.n}_q": api.ModelOutput(per_atom=True), f"mtt::p_{self.n}": api.ModelOutput(per_atom=True)})

    def _data(self, values, components):
        from metatensor.torch import Labels, TensorBlock, TensorMap
        torch = self.torch
        samples = Labels(names=["system", "atom"], values=torch.tensor([[0, j] for j in range(len(values))]))
        comps = [Labels(names="xyz", values=torch.tensor([[0], [1], [2]]))] if components else []
        return TensorMap(keys=Labels.single(), blocks=[TensorBlock(values=values.unsqueeze(-1), samples=samples, components=comps, properties=Labels.single())])

    def step(self, numbers, positions, cell, momenta, masses):
        import ase
        from metatrain.utils.neighbor_lists import _compute_single_neighbor_list, get_system_with_neighbor_lists
        torch = self.torch
        t = lambda a: torch.tensor(np.asarray(a), dtype=self.dtype)  # noqa: E731
        system = self.api.System(types=torch.tensor(np.asarray(numbers), dtype=torch.int32), positions=t(positions), cell=t(cell),
                                 pbc=torch.tensor([True, True, True]))
        system.add_data("momenta", self._data(t(momenta), True))
        system.add_data("masses", self._data(t(masses), False))
        if self.format == "metatomic":                              # exactly what flashmd's stepper calls
            system = get_system_with_neighbor_lists(system, self.model.requested_neighbor_lists())
        else:                                                       # the same routine, the older interface's classes
            atoms = ase.Atoms(numbers=numbers, positions=np.asarray(positions, float), cell=np.asarray(cell, float), pbc=True)
            for options in self.model.requested_neighbor_lists():
                system.add_neighbor_list(options, _compute_single_neighbor_list(atoms, options).to(dtype=self.dtype))
        with torch.no_grad():
            out = self.model([system], self.options, check_consistency=False)
        sqrt_m = np.sqrt(np.asarray(masses, float))[:, None]
        dq = out[f"mtt::delta_{self.n}_q"].block().values.squeeze(-1).double().numpy() / sqrt_m
        p = out[f"mtt::p_{self.n}"].block().values.squeeze(-1).double().numpy() * sqrt_m
        return dq, p


def states(n_thermal, temperature=450.0):
    """[(name, atoms)]: the authors' start with its stored momenta, then the same positions with momenta drawn afresh
    at `temperature` (whole-box motion removed), one draw per seed."""
    import ase.io
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paper_water
    atoms = paper_water.read_start(START)
    out = [("authors' start", atoms)]
    for seed in range(n_thermal):
        a = atoms.copy()
        MaxwellBoltzmannDistribution(a, temperature_K=temperature, rng=np.random.default_rng(1000 + seed))
        Stationary(a)
        out.append((f"fresh momenta, seed {1000 + seed}", a))
    return out


def measure_model(path, n_frames, n_thermal, frame_seed=7):
    model = Model(path)
    result = {"file": model.path, "sha256": sha256_of(model.path), "format": model.format, "whole_box_handling": whole_box_handling(model.path),
              "step_fs": model.step_fs, "states": []}
    frames = make_frames(n_frames, frame_seed)
    for name, atoms in states(n_thermal):
        numbers, masses = atoms.get_atomic_numbers(), atoms.get_masses()
        pos, cell, mom = atoms.get_positions(), np.asarray(atoms.get_cell()), atoms.get_momenta()
        P, Q = [], []
        for _, R in frames:
            dq, p = model.step(numbers, pos @ R.T, cell @ R.T, mom @ R.T, masses)
            Q.append(dq @ R)
            P.append(p @ R)
        row = measures(frames, P, Q, masses, numbers)
        row["state"] = name
        row["temperature_before_K"] = float(((mom ** 2).sum(axis=1) / (2 * masses)).sum() / (len(masses) * 1.5 * KB))
        row["momenta_identity_frame"] = np.asarray(P[0]).round(8).tolist()
        row["dq_identity_frame"] = np.asarray(Q[0]).round(9).tolist()
        result["states"].append(row)
    keys = ("kick_K", "kick_mirror_K", "kick_rotations_only_K", "kick_mirrored_only_K", "kick_H_K", "kick_O_K", "same_vector_K", "spread_dq_A")
    result["mean_over_states"] = {k: float(np.mean([s[k] for s in result["states"]])) for k in keys}
    return result


# ------------------------------------------------------------------------------------------------ built-in tests
def selftest():
    import tempfile
    checks = []

    def ok(what, good):
        checks.append(bool(good))
        if not good:
            print("FAILED:", what)

    rng = np.random.default_rng(0)
    for _ in range(5):
        R = random_rotation(rng)
        ok("a rotation", np.allclose(R @ R.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12)
    fr = make_frames(8, 3)
    ok("frames: identity, inversion, 8 random, 4 of them mirrored", [n for n, _ in fr][:2] == ["identity", "inversion"] and len(fr) == 10
       and sum(np.linalg.det(R) < 0 for n, R in fr if n.startswith("random")) == 4)
    # a made-up model: an answer that turns with the box, plus one fixed vector per kind of atom in the model's axes
    numbers = np.array([8, 1, 1] * 20)
    masses = np.where(numbers == 8, 15.999, 1.008)
    n = len(masses)
    base = rng.normal(size=(n, 3))
    cH, cO = np.array([0.03, -0.01, 0.02]), np.array([-0.06, 0.02, -0.04])
    fixed = np.where((numbers == 1)[:, None], cH, cO)
    fr = make_frames(400, 5)
    P = [(base @ R.T + fixed) @ R for _, R in fr]                  # in frame R the model sees base turned; its answer is turned back
    Q = [np.zeros((n, 3)) for _ in fr]
    r = measures(fr, P, Q, masses, numbers)
    expect = ((fixed ** 2).sum(axis=1) / (2 * masses)).sum() / (n * 1.5 * KB)
    ok("kick of a fixed vector: its kinetic energy", abs(r["kick_K"] / expect - 1) < 0.05)
    ok("all of it is one vector per kind of atom", abs(r["same_vector_K"] / expect - 1) < 0.05)
    ok("the two vectors are found", np.allclose(r["mean_vector_H"], cH, atol=2e-3) and np.allclose(r["mean_vector_O"], cO, atol=4e-3))
    ok("mirror only: the same kick", abs(r["kick_mirror_K"] / expect - 1) < 1e-9)
    ok("hydrogen and oxygen parts", abs(r["kick_H_K"] / ((cH ** 2).sum() / (2 * 1.008) / (1.5 * KB)) - 1) < 0.05
       and abs(r["kick_O_K"] / ((cO ** 2).sum() / (2 * 15.999) / (1.5 * KB)) - 1) < 0.05)
    ok("the vector is steady from frame to frame", r["hydrogen_vector_frame_to_frame"] < 0.15)   # not 0: the mean over 400 frames is not exactly 0
    P0 = [(base @ R.T) @ R for _, R in fr]
    r0 = measures(fr, P0, Q, masses, numbers)
    ok("an answer that turns with the box: no kick", r0["kick_K"] < 1e-20 and r0["kick_mirror_K"] < 1e-20 and r0["same_vector_K"] < 1e-20)
    # a shift dP*(1/N - m_i/M): both kinds of atom give the same dP/N
    dP_over_N = np.array([0.5, -0.2, 0.1])
    shift = dP_over_N * n * (1.0 / n - masses / masses.sum())[:, None]
    r1 = measures(fr, [(base @ R.T + shift) @ R for _, R in fr], Q, masses, numbers)
    ok("whole-box momentum shift: both kinds give the same dP/N", np.allclose(r1["total_momentum_per_atom_from_H"], dP_over_N, atol=0.02)
       and np.allclose(r1["total_momentum_per_atom_from_O"], dP_over_N, atol=0.02))
    # random differences that do not stay in the model's axes: no fixed vector
    P2 = [(base @ R.T) @ R + 0.01 * np.random.default_rng(k).normal(size=(n, 3)) for k, (_, R) in enumerate(fr)]
    r2 = measures(fr, P2, Q, masses, numbers)
    ok("random differences: a kick, but no fixed vector", r2["kick_K"] > 0 and r2["same_vector_K"] < 0.02 * r2["kick_K"])
    # archives
    with tempfile.TemporaryDirectory() as d:
        def write(path, top, entries, kind):
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(f"{top}/extra/{kind}-version", "x")
                for name, blob in entries.items():
                    z.writestr(f"{top}/{name}", blob)
        a, b, c = (os.path.join(d, x) for x in ("a.pt", "b.pt", "c.pt"))
        write(a, "one", {"data.pkl": b"A", STORED_CODE: b"x = torch.mean(delta_mq, [0])", "data/0": b"aaaa", "data/1": b"bb"}, "metatensor")
        write(b, "two", {"data.pkl": b"B", STORED_CODE: b"velocities_com_old_s = 1", "data/0": b"cccc", "data/1": b"dd"}, "metatomic")
        ok("formats", file_format(a) == "metatensor" and file_format(b) == "metatomic")
        ok("whole-box handling", whole_box_handling(a).startswith("equal momentum") and whole_box_handling(b).startswith("equal velocity"))
        info = transplant(a, b, c)
        top, names = archive_entries(c)
        with zipfile.ZipFile(c) as z:
            ok("transplant: code of the first, weights of the second", top == "one" and z.read("one/data.pkl") == b"A" and z.read("one/data/0") == b"cccc"
               and z.read("one/data/1") == b"dd" and file_format(c) == "metatensor" and all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist()))
        ok("transplant: record", info["weight_arrays"] == 2 and info["weight_bytes"] == 6 and info["sha256"] == sha256_of(c))
        c2 = os.path.join(d, "c2.pt")
        transplant(a, b, c2)
        ok("transplant: the same bytes every time", sha256_of(c) == sha256_of(c2))
        try:
            transplant(a, b, c)
            ok("an existing file is not overwritten", False)
        except ValueError:
            ok("an existing file is not overwritten", True)
        e = os.path.join(d, "e.pt")
        write(e, "three", {"data.pkl": b"E", "data/0": b"cccc", "data/1": b"ddd"}, "metatomic")
        try:
            transplant(a, e, os.path.join(d, "f.pt"))
            ok("different sizes are refused", False)
        except ValueError:
            ok("different sizes are refused", not os.path.exists(os.path.join(d, "f.pt")))
    print(f"selftest: {sum(checks)} of {len(checks)} checks passed")
    return all(checks)


def main():
    if "--selftest" in sys.argv[1:]:
        sys.exit(0 if selftest() else 1)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--model", action="append", required=True)
    m.add_argument("--frames", type=int, default=24)
    m.add_argument("--thermal_seeds", type=int, default=3)
    m.add_argument("--out")
    t = sub.add_parser("transplant")
    t.add_argument("--code_from", required=True)
    t.add_argument("--weights_from", required=True)
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.command == "transplant":
        print(json.dumps(transplant(a.code_from, a.weights_from, a.out), indent=1))
        return
    if a.out and os.path.exists(a.out):
        sys.exit(f"{a.out} exists; nothing is run")
    results = []
    for path in a.model:
        r = measure_model(path, a.frames, a.thermal_seeds)
        results.append(r)
        s = r["mean_over_states"]
        print(f"{os.path.basename(os.path.dirname(r['file']))}/{os.path.basename(r['file'])}: {r['step_fs']:g} fs, {r['format']}, {r['whole_box_handling']}")
        print(f"   kick per step {s['kick_K']:.3f} K per atom (rotations only {s['kick_rotations_only_K']:.3f}, mirrored only {s['kick_mirrored_only_K']:.3f}, "
              f"identity against inversion {s['kick_mirror_K']:.3f}); hydrogen {s['kick_H_K']:.3f}, oxygen {s['kick_O_K']:.3f}; "
              f"one fixed vector per kind of atom {s['same_vector_K']:.3f}; displacement spread {s['spread_dq_A']:.2e} A", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f)
        print("written:", a.out)


if __name__ == "__main__":
    main()
