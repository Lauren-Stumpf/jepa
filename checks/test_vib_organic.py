"""
Tests for the organic side of R14, on made-up data with a known answer. No model, no PET-MAD, no cluster.

  1. eval/vib_run_organic.true_paths: the true path before and after a start, with the made-up potential of
     eval/petmad_worker.py --stub (springs between all atoms) in real worker processes. The part before the
     start is made by reversing the momenta; running forwards from the earliest saved state has to arrive at
     the start again.
  2. eval/vib_analyse_organic.analyse: made-up three-atom "molecules" (O, H, H) whose bonds and angle are
     perfect springs, with a made-up "model" that has planted errors; the analysis has to recover them, and a
     "model" that equals the truth has to give errors of exactly zero.

  python checks/test_vib_organic.py
"""

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
import checks.test_vib_analyse_water as tw  # noqa: E402
from eval import vibrations as vb  # noqa: E402
from eval.vib_analyse_organic import MASS, analyse  # noqa: E402
from eval.vib_run_organic import pad, true_paths  # noqa: E402


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return bool(ok)


def test_true_paths():
    from rollout_error_organic import Exact
    rng = np.random.default_rng(3)
    starts = []
    for n in (4, 5, 6):
        q = rng.standard_normal((n, 3)) * 0.9
        starts.append({"numbers": np.full(n, 6), "masses": np.full(n, 12.0), "cell": np.eye(3) * 30.0, "q": q, "p": rng.standard_normal((n, 3)) * 2.0})
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        exact = Exact(sys.executable, [None], 2, tmp, stub=True)
        try:
            times, Q, P = true_paths(exact, starts, 10.0, 20.0, log=lambda *a, **k: None)
            ok &= check("times run from -10 to 20 fs in steps of 1 fs, the start at 0", len(times) == 31 and times[0] == -10 and times[10] == 0 and times[-1] == 20)
            ok &= check("the path holds the start itself at time 0", all(np.array_equal(Q[s][10], starts[s]["q"]) and np.array_equal(P[s][10], starts[s]["p"]) for s in range(3)))
            # forwards from the earliest saved state for 10 fs: has to arrive at the start
            q, p = exact([(starts[s], Q[s][0], P[s][0]) for s in range(3)], 40)
            worst = max(float(np.abs(q[s] - starts[s]["q"]).max()) for s in range(3))
            worst_p = max(float(np.abs(p[s] - starts[s]["p"]).max()) for s in range(3))
            ok &= check(f"running forwards from -10 fs arrives at the start (largest difference {worst:.1e} A, {worst_p:.1e} in momentum)", worst < 1e-9 and worst_p < 1e-9)
            # one long run from the start against the saved path at +20 fs
            q, p = exact([(starts[s], starts[s]["q"], starts[s]["p"]) for s in range(3)], 80)
            worst = max(float(np.abs(q[s] - Q[s][30]).max()) for s in range(3))
            ok &= check(f"the path saved in 1 fs pieces equals one uninterrupted run (largest difference {worst:.1e} A)", worst < 1e-9)
            moved = max(float(np.abs(Q[s][30] - Q[s][10]).max()) for s in range(3))
            ok &= check(f"the atoms did move ({moved:.2f} A in 20 fs)", moved > 0.05)
        finally:
            exact.close()
    padded = pad(Q, 8)
    ok &= check("padding to the largest molecule", padded.shape == (31, 3, 8, 3) and np.isnan(padded[:, 0, 4:]).all() and np.array_equal(padded[:, 2, :6], Q[2]))
    return ok


def test_analysis():
    tw.M_H, tw.M_O = MASS[1], MASS[8]                         # the analysis uses ASE's masses for organic molecules
    rng = np.random.default_rng(5)
    M = 40
    fake = tw.Fake(1, M, rng)
    mol = lambda q: q.reshape(M, 3, 3)                        # noqa: E731  one molecule (O, H, H) per "start"
    times = np.arange(-60.0, 261.0, 1.0)
    Tq = np.empty((len(times), M, 3, 3)); Tp = np.empty_like(Tq)
    for i, t in enumerate(times):
        q, p = fake.state(t)
        Tq[i], Tp[i] = mol(q[0]), mol(p[0])
    numbers = np.tile([8, 1, 1], (M, 1))
    step = 1.0
    one_times = np.arange(0.0, 196.0, 5.0)
    n_steps = 200

    def model_file(perfect):
        one_q = np.empty((len(one_times), M, 3, 3)); one_p = np.empty_like(one_q)
        for i, t in enumerate(one_times):
            if perfect:
                q, p = fake.state(t + step)
            else:
                pos0 = ((t / fake.Tb) + fake.phb / vb.TWO_PI) % 1.0
                q, p = fake.state(t + step, bond_scale=0.97, angle_scale=0.97, bond_extra=0.002 + 0.004 * np.cos(vb.TWO_PI * pos0))
            one_q[i], one_p[i] = mol(q[0]), mol(p[0])
        RQ = np.empty((n_steps + 1, M, 3, 3)); RP = np.empty_like(RQ)
        for k in range(n_steps + 1):
            q, p = fake.state(k * step) if perfect else fake.state(k * step, bond_scale=1.0 - 0.002 * k, bond_shift=0.01 * k, angle_scale=1.0 - 0.002 * k)
            RQ[k], RP[k] = mol(q[0]), mol(p[0])
        q0 = RQ[0].copy()
        return {"step_fs": np.array(step), "starts": np.array(M), "one_times_fs": one_times, "one_q": one_q, "one_p": one_p,
                "roll_dq": (RQ - q0[None]).astype(np.float64 if perfect else np.float32), "roll_p": RP.astype(np.float64 if perfect else np.float32), "roll_q0": q0}

    ok = True
    molecule = np.array([f"m{i // 2:02d}" for i in range(M)])      # two "starts" per molecule label: 20 groups
    res = analyse(times, Tq, Tp, numbers, {"1fs": model_file(False)}, molecule=molecule, log=lambda *a: None)
    from eval.vib_analyse_water import clean_json
    json.dumps(clean_json(res), allow_nan=False)
    ok &= check(f"kinds found and analysed: {sorted(res['kinds'])}", sorted(res["kinds"]) == ["H-O-H", "O-H"] and res["kinds"]["O-H"]["coordinates"] == 2 * M)
    ok &= check(f"cycle times: O-H {res['kinds']['O-H']['cycle_time_fs']:.2f} fs (9.0 to 9.6), H-O-H {res['kinds']['H-O-H']['cycle_time_fs']:.2f} fs (19 to 21)",
                9.0 <= res["kinds"]["O-H"]["cycle_time_fs"] <= 9.6 and 19.0 <= res["kinds"]["H-O-H"]["cycle_time_fs"] <= 21.0)
    pc = res["check_position_from_peaks"]
    ok &= check(f"position from the state agrees with position from the peaks (median difference {pc['median_difference_cycles']:.3f} of a cycle)",
                pc["median_difference_cycles"] < 0.03 and pc["share_within_a_tenth_of_a_cycle"] > 0.9)
    g = res["models"]["1fs"]["one_step"]["O-H"]
    w = g["value_error"]["waves"]
    ok &= check(f"planted bond error recovered: average {w['average']:.4f} (0.0020), once per cycle {w['once']:.4f} (about 0.004)",
                abs(w["once"] - 0.004) < 0.0012 and abs(w["average"] - 0.002) < 0.0006)
    ws = res["models"]["1fs"]["one_step"]["H-O-H"]["swing_error"]["waves"]; typical = res["models"]["1fs"]["one_step"]["H-O-H"]["typical_true_swing"]
    ok &= check(f"planted 3% shrink of the angle's swing recovered (ratio {ws['average'] / typical:.3f}, planted -0.03)", abs(ws["average"] / typical + 0.03) < 0.012)
    r2 = res["models"]["1fs"]["rollout"]["O-H"]
    ratio = np.array(r2["swing_model_mean"]) / np.array(r2["swing_true_mean"])
    te = np.array(r2["timing_error_fs_median"])
    ok &= check(f"rollout: swing of the model over the truth after 100 and 200 steps {ratio[100]:.3f}, {ratio[200]:.3f} (planted 0.80, 0.60); "
                f"ahead by {te[100]:.2f} and {te[200]:.2f} fs (planted 1.0, 2.0)",
                abs(ratio[100] - 0.80) < 0.03 and abs(ratio[200] - 0.60) < 0.03 and abs(te[100] - 1.0) < 0.15 and abs(te[200] - 2.0) < 0.2)
    ok &= check("one-step times 0 to 195 fs are all used", res["models"]["1fs"]["one_step_times_used_fs"] == one_times.tolist())
    al = res["models"]["1fs"]["one_step"]["H-O-H"]["swing_change_along"]["waves_by_group"]
    ok &= check(f"change of swing size along the swing, per molecule: average {al['average']:.4f} +- {al['average_uncertainty']:.4f} degrees "
                f"(planted {-0.03 * typical:.4f}), from {al['groups']} molecules", al["groups"] == M // 2 and abs(al["average"] / typical + 0.03) < 0.012)
    ctl = res["models"]["1fs"]["rollout_control"]["O-H"]
    cr = np.array(ctl["swing_model_mean"]) / np.array(ctl["swing_true_mean"])
    ok &= check(f"control (true path of another start of the same molecule): present, swing ratio {np.nanmin(cr):.2f} to {np.nanmax(cr):.2f}, no examples",
                "examples" not in ctl and np.isfinite(cr).all() and ctl["coordinates_kept"] == 2 * M)
    own = r2.get("own_resting_value")
    ok &= check(f"swing about the model's own resting value after 100 steps: model over truth {own['swing_model_mean'][100] / own['swing_true_mean'][100]:.3f} (planted 0.80)",
                abs(own["swing_model_mean"][100] / own["swing_true_mean"][100] - 0.80) < 0.04 and own["swing_model_mean"][0] is None)

    # a model that equals the truth: every error is exactly zero
    res0 = analyse(times, Tq, Tp, numbers, {"1fs": model_file(True)}, log=lambda *a: None)
    worst = 0.0
    for kd in res0["kinds"]:
        g0 = res0["models"]["1fs"]["one_step"][kd]
        worst = max(worst, g0["root_mean_square"]["model"], abs(g0["swing_error"]["waves"]["average"]), g0["swing_error"]["waves"]["spread"],
                    g0["timing_error_fs"]["waves"]["spread"], max(abs(v) for v in res0["models"]["1fs"]["rollout"][kd]["value_error_root_mean_square"]),
                    max(abs(v) for v in res0["models"]["1fs"]["rollout"][kd]["timing_error_fs_median"]))
    ok &= check(f"a model that equals the truth has errors of zero everywhere (largest {worst:.1e})", worst < 1e-12)
    return ok


def main():
    ok = test_true_paths()
    ok &= test_analysis()
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
