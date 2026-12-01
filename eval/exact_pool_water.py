"""
A pool of processes that run exact q-TIP4P/f water for R06, R07 and the energy part of R08: one
16 fs step of exact dynamics from a state (64 steps of 0.25 fs, eval/qtip4pf_ase.exact_dynamics),
or the potential energy of a state. Each process owns one i-pi-driver.

A state the force field cannot handle (a value that is not a number, a driver that stops, an
error in the exchange with the driver) does not stop the run: that state gets "failed" (step) or
NaN (energy), and the process starts a fresh driver for its next job. eval/rollout_error_water.py
did not do this, and its 32-step runs of the weaker models stopped without saving (R03).

Create the pool before torch is imported, so that the worker processes never see the graphics card.
"""

import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.qtip4pf_ase import QTIP4PF, exact_dynamics, potential_energy  # noqa: E402

RAW_PER_STEP = 64            # 16 fs / 0.25 fs
_calc = None


def _close():
    if _calc is not None:
        _calc.close()


def _init():
    global _calc
    from multiprocessing.util import Finalize
    _calc = QTIP4PF()
    Finalize(None, _close, exitpriority=10)        # stop the driver and remove its socket when the worker exits


def _fresh():
    """After a failure the driver or its socket may be in an unknown state: replace both."""
    global _calc
    old = _calc
    try:
        old.close()
    except Exception:  # noqa: BLE001
        pass
    finally:                                       # if close() failed half way: stop the old driver, remove its socket file
        try:
            if old.proc.poll() is None:
                old.proc.kill()
        except Exception:  # noqa: BLE001
            pass
        try:
            path = f"/tmp/ipi_{old.socket_name}"
            if os.path.exists(path):
                os.unlink(path)
        except Exception:  # noqa: BLE001
            pass
    _calc = QTIP4PF()


def _step(job):
    numbers, cell, masses, q, p, n_raw = job
    if not (np.isfinite(q).all() and np.isfinite(p).all()):
        return None
    try:
        q1, p1 = exact_dynamics(_calc, numbers, q, p, cell, masses, n_raw)
    except Exception:  # noqa: BLE001
        _fresh()
        return None
    if not (np.isfinite(q1).all() and np.isfinite(p1).all()):
        _fresh()
        return None
    return q1, p1


def _energy(job):
    numbers, cell, masses, q = job
    if not np.isfinite(q).all():
        return float("nan")
    try:
        e = float(potential_energy(_calc, numbers, q, cell, masses))
    except Exception:  # noqa: BLE001
        _fresh()
        return float("nan")
    return e if np.isfinite(e) else float("nan")


class ExactWater:
    """exact.step(Q, P) -> (Q1, P1, ok): 16 fs of exact dynamics for each state; rows of failed states are NaN and
    ok is False for them. exact.energy(Q) -> potential energies (eV), NaN for failed states. Q, P: (S, N, 3)."""

    def __init__(self, workers, numbers, cell, masses, timeout=900.0):
        self.workers, self.timeout, self.timeouts = workers, timeout, 0
        self.pool = Pool(workers, initializer=_init)
        self.numbers, self.cell, self.masses = numbers, cell, masses

    def _map(self, fn, jobs, chunksize, failed):
        """pool.map with a time limit. A worker that was killed, or a driver that stops answering, would otherwise
        block for ever. If the limit is reached every job of this call counts as failed and the pool is replaced."""
        from multiprocessing import TimeoutError as PoolTimeout
        try:
            return self.pool.map_async(fn, jobs, chunksize=chunksize).get(timeout=self.timeout)
        except PoolTimeout:
            self.timeouts += 1
            print(f"exact dynamics: no answer within {self.timeout:.0f} s for a call with {len(jobs)} states; "
                  f"all of them count as failed and the worker processes are replaced", flush=True)
            self.pool.terminate()
            self.pool.join()
            self.pool = Pool(self.workers, initializer=_init)
            return [failed] * len(jobs)

    def step(self, Q, P, n_raw=RAW_PER_STEP):
        if len(Q) == 0:
            return Q.copy(), P.copy(), np.zeros(0, bool)
        out = self._map(_step, [(self.numbers, self.cell, self.masses, Q[i], P[i], n_raw) for i in range(len(Q))], 1, None)
        ok = np.array([o is not None for o in out])
        Q1, P1 = np.full(Q.shape, np.nan), np.full(P.shape, np.nan)
        for i, o in enumerate(out):
            if o is not None:
                Q1[i], P1[i] = o
        return Q1, P1, ok

    def energy(self, Q):
        if len(Q) == 0:
            return np.zeros(0)
        return np.array(self._map(_energy, [(self.numbers, self.cell, self.masses, Q[i]) for i in range(len(Q))], 4, float("nan")))

    def close(self):
        self.pool.close()
        self.pool.join()
