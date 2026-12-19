"""
A potential for the simulation program i-PI: PET-MAD, through pet_mad's own ASE calculator.
Used by eval/paper_water.py; see experiments/paper_water/card.md.

Why this file exists. i-PI 3.3.1 has its own interface to potentials of this family (called "metatomic"), and the
first version of eval/paper_water.py used it with PET-MAD written to a file. In the FlashMD environment on the
cluster that interface does not run: its neighbour-list helper (vesin 0.6.2, module vesin.metatomic) calls a function
of metatensor-torch 0.7.6 with one argument more than that version takes (trial of 19 Dec 2026: "__init__() expected
at most 3 argument(s) but received 4", at the first evaluation of every run). The environment is shared with other
running jobs and is not changed. What does run in it, and has made every PET-MAD number of this project so far, is
the calculator class of the pet_mad package (eval/petmad_worker.py uses it the same way). i-PI can take any ASE
calculator through its class ASEDriver; this file is the few lines that connect the two.

i-PI loads the file because the input says <pes>custom</pes> and <pes_path>(this file)</pes_path>, and creates the
class named below with the settings of <parameters>: template (a structure file, for the kinds of atoms and the
periodic box flags) and device. For every evaluation ASEDriver puts i-PI's positions and box into a copy of the
template, asks the calculator for energy, forces and stress in one call, and converts the units (eV, eV/A) to i-PI's.

The version of PET-MAD is fixed here, 1.0.0: the version that reproduces the authors' training pairs (our check of
30 Oct 2026, notes/decisions.md). Its checkpoint is read from the cache of the node (nothing is downloaded when
HF_HUB_OFFLINE=1, which scripts/run_paper_water.sh sets).

A cache folder of its own (fourth look of the review, 19 Dec 2026). Every time pet_mad's calculator is built it writes
the model as a file "pet-mad-1.0.0.pt" into a cache folder and deletes and re-creates a folder "extensions" next to
it (pet_mad/calculator.py and metatomic's save). By default that folder is ~/.cache/pet-mad, on the network home,
shared by every PET-MAD job of this user on every node: two programs starting together can then read half-written
files, and our 105 run starts would do this under the feet of other jobs. The folder follows the environment variable
XDG_CACHE_HOME (it has to be an absolute path, or it is ignored without a word). scripts/run_paper_water.sh gives every
card of every node a cache of its own; one run at a time uses it. This file refuses to build the calculator when the
cache would be the shared one, so that a run started by hand cannot touch it either.
"""

import os

from ipi.pes._ase import ASEDriver

__DRIVER_NAME__ = "petmad_ase"
__DRIVER_CLASS__ = "PETMADDriver"

PET_MAD_VERSION = "1.0.0"


def private_cache():
    """The folder pet_mad's calculator will write its model file into (the same call pet_mad makes). Raises if that is
    the shared default under ~/.cache; returns the folder otherwise."""
    from platformdirs import user_cache_dir
    cache = os.path.realpath(user_cache_dir("pet-mad", "metatensor"))
    shared = os.path.realpath(os.path.join(os.path.expanduser("~"), ".cache"))
    if cache == shared or cache.startswith(shared + os.sep):
        raise RuntimeError(
            f"pet_mad would write its model file into {cache}, the cache shared by all PET-MAD jobs of this user. "
            "Set XDG_CACHE_HOME to an absolute path of a folder that only this run uses (scripts/run_paper_water.sh does)."
        )
    return cache


class PETMADDriver(ASEDriver):
    def __init__(self, template, device="cuda", *args, **kwargs):
        self.device = str(device)
        super().__init__(template, *args, **kwargs)      # ends by calling check_parameters below

    def check_parameters(self):
        super().check_parameters()                      # reads the template
        private_cache()                                 # stops here if the shared cache would be written
        from pet_mad.calculator import PETMADCalculator
        self.ase_calculator = PETMADCalculator(version=PET_MAD_VERSION, device=self.device)
