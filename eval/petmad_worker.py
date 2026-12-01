"""
Worker for eval/rollout_error_organic.py: exact dynamics of an organic molecule with the potential
that made the organic data (PET-MAD 1.0.0), velocity Verlet with a 0.25 fs time step, the settings
that reproduce the published frames (checks/regenerate_check.py, notes/decisions.md 30 Oct 2026).

It runs in the FlashMD environment (env.sh), which has the pet_mad package; the FlashMD models we
trained load only in the training environment (env_train.sh), so the two sides are separate
processes. The parent sends jobs on this process's standard input and reads results from its
standard output. One message is an 8-byte length followed by a numpy .npz file (no pickles, so the
two environments may have different numpy versions). Everything this process or its libraries
print goes to standard error.

A job is one state of one molecule: atomic numbers, positions (A), momenta (ASE units), masses
(amu), the box, and the number of 0.25 fs steps to take. The reply is the positions and momenta at
the end, and the potential energy (eV) of the end state (with 0 steps: of the state that was sent). Masses sent as NaN mean "ASE's standard masses in this environment": the organic data were
made with those (H 1.008, O 15.999; data/organic8/manifest.json records the difference from the
training config's masses), and this environment is the one that reproduced the published frames.

--stub replaces PET-MAD by a made-up potential that needs no extra package (springs between all
pairs of atoms of a molecule), for tests of the bookkeeping only.

  python eval/petmad_worker.py --pet_mad_version 1.0.0        (started by the parent, not by hand)
"""

import argparse
import io
import os
import struct
import sys
import time

import numpy as np

FS = 0.09822694788464063          # one femtosecond in ASE time units (ase.units.fs)


def read_msg(f):
    head = f.read(8)
    if len(head) < 8:
        return None
    n = struct.unpack("<Q", head)[0]
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError("the other side closed the pipe in the middle of a message")
        buf += chunk
    with np.load(io.BytesIO(bytes(buf)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def write_msg(f, **arrays):
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    b = bio.getvalue()
    f.write(struct.pack("<Q", len(b)))
    f.write(b)
    f.flush()


def stub_forces(q):
    """Springs of natural length 1.5 A between all pairs of atoms: V = sum over pairs of (r - 1.5)^2 (eV, A)."""
    d = q[:, None, :] - q[None, :, :]
    r = np.sqrt((d ** 2).sum(-1))
    np.fill_diagonal(r, 1.0)
    coef = -2.0 * (r - 1.5) / r
    np.fill_diagonal(coef, 0.0)
    return (coef[:, :, None] * d).sum(1)


def stub_energy(q):
    """The potential of stub_forces: sum over pairs of (r - 1.5)^2 (eV)."""
    i, j = np.triu_indices(len(q), 1)
    return float(((np.linalg.norm(q[i] - q[j], axis=-1) - 1.5) ** 2).sum())


def verlet(force, q, p, masses, n_steps, dt):
    """Velocity Verlet: n_steps of dt (ASE time units). force(q) returns eV/A."""
    m = masses[:, None]
    f = force(q)
    for _ in range(n_steps):
        p = p + 0.5 * dt * f
        q = q + dt * p / m
        f = force(q)
        p = p + 0.5 * dt * f
    return q, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pet_mad_version", default="1.0.0")
    ap.add_argument("--dt_fs", type=float, default=0.25)
    ap.add_argument("--stub", action="store_true")
    args = ap.parse_args()

    # keep the real standard output for the messages; send everything else that is printed to standard error
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer

    calc = None
    if not args.stub:
        import ase
        import ase.units
        import torch
        from pet_mad.calculator import PETMADCalculator
        assert abs(ase.units.fs - FS) < 1e-12
        calc = PETMADCalculator(version=args.pet_mad_version, device="cuda" if torch.cuda.is_available() else "cpu")
    dt = args.dt_fs * FS
    write_msg(out, ready=np.array(1))

    n_calls, t_calls = 0, 0.0
    while True:
        msg = read_msg(inp)
        if msg is None:
            break
        counts = msg["counts"]
        offs = np.concatenate([[0], np.cumsum(counts)])
        Q, P = np.empty_like(msg["positions"]), np.empty_like(msg["momenta"])
        E = np.full(len(counts), np.nan)
        for j in range(len(counts)):
            a, b = offs[j], offs[j + 1]
            numbers, masses = msg["numbers"][a:b], msg["masses"][a:b]
            q, p = msg["positions"][a:b].astype(np.float64), msg["momenta"][a:b].astype(np.float64)
            n_steps = int(msg["n_steps"][j])
            if args.stub:
                assert np.isfinite(masses).all(), "the stub needs explicit masses"
                force = stub_forces
            else:
                atoms = ase.Atoms(numbers=numbers, positions=q, cell=msg["cells"][j], pbc=True)
                atoms.calc = calc
                if not np.isfinite(masses).all():
                    masses = atoms.get_masses()          # ASE's standard masses

                def force(x, atoms=atoms):
                    atoms.set_positions(x)
                    return atoms.get_forces()
            t0 = time.time()
            Q[a:b], P[a:b] = verlet(force, q, p, masses, n_steps, dt)
            t_calls += time.time() - t0; n_calls += n_steps + 1
            if args.stub:
                E[j] = stub_energy(Q[a:b].astype(np.float64))
            else:
                atoms.set_positions(Q[a:b])           # the positions of verlet's last force call: no new calculation
                E[j] = atoms.get_potential_energy()
        write_msg(out, positions=Q, momenta=P, energies=E, seconds_per_force_call=np.array(t_calls / max(n_calls, 1)))


if __name__ == "__main__":
    main()
