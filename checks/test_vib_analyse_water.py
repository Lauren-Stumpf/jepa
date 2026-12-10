"""
Test of eval/vib_analyse_water.py on a made-up "water" with a known answer. No model, no cluster.

The made-up liquid: molecules whose two O-H bonds are perfect springs (cycle times near 9.3 fs) and
whose H-O-H angle is a perfect spring (cycle times near 20 fs); the oxygen does not move.
The made-up "model":
  single steps  the true next state with the bond length changed by a planted amount that depends
                on where the bond was in its cycle at the start of the step, and with a planted
                shrink of every swing;
  rollout       the true path with every swing smaller by a planted amount per step and running
                ahead of the truth by a planted time per step.
The analysis has to recover what was planted.

  python checks/test_vib_analyse_water.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import vibrations as vb  # noqa: E402
from eval.vib_analyse_water import analyse, frame_of  # noqa: E402

M_H, M_O = 1.00794, 15.9994
R0, TH0 = 0.963, np.radians(104.8)


class Fake:
    """R runs of M molecules; state(t) gives the true positions and momenta at time t (fs)."""

    def __init__(self, R, M, rng):
        self.R, self.M = R, M
        self.centre = rng.random((R, M, 3)) * 10.0
        self.Tb = rng.uniform(9.0, 9.6, (R, M, 2)); self.A = rng.uniform(0.015, 0.035, (R, M, 2)); self.phb = rng.random((R, M, 2)) * vb.TWO_PI
        self.Ta = rng.uniform(19.0, 21.0, (R, M)); self.B = np.radians(rng.uniform(2.0, 6.0, (R, M))); self.pha = rng.random((R, M)) * vb.TWO_PI
        self.numbers = np.tile([8, 1, 1], M)
        self.masses = np.tile([M_O, M_H, M_H], M)

    def state(self, t, bond_scale=1.0, bond_shift=0.0, bond_extra=0.0, angle_scale=1.0):
        """t: a time or an array [R, M] of times (one per molecule). bond_scale / angle_scale multiply every swing;
        bond_shift (fs) moves the bonds ahead in time; bond_extra [R, M, 2] is added to the bond lengths."""
        t = np.broadcast_to(np.asarray(t, float), (self.R, self.M))
        wb = vb.TWO_PI / self.Tb; tb = (t + bond_shift)[..., None]
        r = R0 + bond_scale * self.A * np.cos(wb * tb + self.phb) + bond_extra
        rdot = -bond_scale * self.A * wb * np.sin(wb * tb + self.phb)
        wa = vb.TWO_PI / self.Ta
        th = TH0 + angle_scale * self.B * np.cos(wa * t + self.pha)
        thdot = -angle_scale * self.B * wa * np.sin(wa * t + self.pha)
        q = np.zeros((self.R, self.M, 3, 3)); v = np.zeros((self.R, self.M, 3, 3))
        q[:, :, 0] = self.centre
        for i, sgn in ((0, 1.0), (1, -1.0)):
            u = np.stack([np.cos(th / 2), sgn * np.sin(th / 2), np.zeros_like(th)], -1)
            ud = np.stack([-np.sin(th / 2), sgn * np.cos(th / 2), np.zeros_like(th)], -1) * (thdot / 2)[..., None]
            q[:, :, 1 + i] = self.centre + r[..., i, None] * u
            v[:, :, 1 + i] = rdot[..., i, None] * u + r[..., i, None] * ud
        p = v * np.array([M_O, M_H, M_H])[None, None, :, None] / vb.FS
        return q.reshape(self.R, -1, 3), p.reshape(self.R, -1, 3)


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return bool(ok)


def main():
    rng = np.random.default_rng(1)
    R, M, T, dt = 4, 6, 8001, 0.25
    fake = Fake(R, M, rng)
    Q = np.empty((R, T, 3 * M, 3)); P = np.empty((R, T, 3 * M, 3))
    for f in range(T):
        Q[:, f], P[:, f] = fake.state(f * dt)
    cell = np.array([50.0, 50.0, 50.0])
    step = 4.0
    # ---- single steps: planted bond error e = 0.002 + 0.004 cos(2 pi position at the start), planted shrink of every swing by 3%
    times = np.arange(0.0, 1700.0, 37.0)
    one_q = np.empty((len(times), R, 3 * M, 3)); one_p = np.empty_like(one_q)
    for i, t in enumerate(times):
        pos0 = ((t / fake.Tb) + fake.phb / vb.TWO_PI) % 1.0                    # true position of every bond in its cycle at the start
        extra = 0.002 + 0.004 * np.cos(vb.TWO_PI * pos0)
        one_q[i], one_p[i] = fake.state(t + step, bond_scale=0.97, angle_scale=0.97, bond_extra=extra)
    # ---- rollout: swing 1% smaller per step, bonds 0.05 fs further ahead per step
    starts = np.array([100.0, 600.0, 1100.0, 1600.0]); n_steps = 40
    run = np.repeat(np.arange(R), len(starts)); start = np.tile(starts, R)
    RQ = np.empty((n_steps + 1, len(run), 3 * M, 3)); RP = np.empty_like(RQ)
    for k in range(n_steps + 1):
        for j, s0 in enumerate(starts):
            q, p = fake.state(s0 + k * step, bond_scale=1.0 - 0.01 * k, bond_shift=0.05 * k, angle_scale=1.0 - 0.01 * k)
            RQ[k, j::len(starts)], RP[k, j::len(starts)] = q, p
    q0 = RQ[0].copy()
    mf = {"step_fs": np.array(step), "momentum_as_difference": np.array(False), "one_times_fs": times, "one_q": one_q, "one_p": one_p,
          "roll_run": run, "roll_start_fs": start, "roll_dq": (RQ - q0[None]).astype(np.float32), "roll_p": RP.astype(np.float32), "roll_q0": q0}
    res = analyse(Q, P, fake.numbers, cell, fake.masses, {"4fs": mf}, log=lambda *a: None)

    ok = True
    kb, ka = res["kinds"]["O-H"], res["kinds"]["H-O-H"]
    ok &= check(f"kinds found: O-H main cycle time {kb['cycle_time_fs']:.2f} fs (9.0 to 9.6), H-O-H {ka['cycle_time_fs']:.2f} fs (19 to 21)",
                9.0 <= kb["cycle_time_fs"] <= 9.6 and 19.0 <= ka["cycle_time_fs"] <= 21.0 and kb["coordinates"] == R * 2 * M and ka["coordinates"] == R * M)
    ok &= check("perfect springs are all kept as clean", kb["share_of_coordinates_kept"] == 1.0 and ka["share_of_coordinates_kept"] == 1.0)
    pc = res["check_position_from_peaks"]
    ok &= check(f"position from the state agrees with position from the peaks (median difference {pc['median_difference_cycles']:.3f} of a cycle)",
                pc["median_difference_cycles"] < 0.02 and pc["share_within_a_tenth_of_a_cycle"] > 0.95)
    g = res["models"]["4fs"]["one_step"]["O-H"]
    w = g["value_error"]["waves"]
    ok &= check(f"planted bond error recovered: average {w['average']:.4f} (0.0020 plus the shrink's part), once per cycle {w['once']:.4f} (about 0.004)",
                abs(w["once"] - 0.004) < 0.0012 and abs(w["average"] - 0.002) < 0.0006)
    # the shrink by 3% moves the value by -0.03 * A * cos(position at the END of the step): that is a once-per-cycle part too,
    # so only a loose limit on `once`; the swing itself is tested directly below
    ws = res["models"]["4fs"]["one_step"]["H-O-H"]["swing_error"]["waves"]
    typical = res["models"]["4fs"]["one_step"]["H-O-H"]["typical_true_swing"]
    ok &= check(f"planted 3% shrink of the angle's swing recovered: average swing error {ws['average']:.4f} degrees against a typical swing {typical:.2f} "
                f"(ratio {ws['average'] / typical:.3f}, planted -0.03)", abs(ws["average"] / typical + 0.03) < 0.012)
    rm = g["root_mean_square"]
    ok &= check(f"own spring predicts a perfect spring almost exactly (error {rm['own_spring']:.1e} A against a change of {rm['change_during_the_step']:.3f} A)",
                rm["own_spring"] < 0.05 * rm["change_during_the_step"])
    ok &= check("kind spring is worse than own spring, straight line is worse than both", rm["own_spring"] < rm["kind_spring"] < rm["straight_line"])
    ok &= check("cycles per step", abs(g["cycles_per_step"] - step / kb["cycle_time_fs"]) < 1e-9)
    ok &= check("one-step times near the ends of the runs are left out", min(res["models"]["4fs"]["one_step_times_used_fs"]) >= 37.0
                and res["models"]["4fs"]["one_step_times_used_fs"][0] == 74.0)
    r2 = res["models"]["4fs"]["rollout"]["O-H"]
    ratio = np.array(r2["swing_model_mean"]) / np.array(r2["swing_true_mean"])
    ok &= check(f"rollout: swing of the model over the truth after 0, 20, 40 steps: {ratio[0]:.3f}, {ratio[20]:.3f}, {ratio[40]:.3f} (planted 1.00, 0.80, 0.60)",
                abs(ratio[0] - 1) < 0.01 and abs(ratio[20] - 0.80) < 0.03 and abs(ratio[40] - 0.60) < 0.03)
    te = np.array(r2["timing_error_fs_median"])
    ok &= check(f"rollout: the model is ahead by {te[20]:.2f} fs after 20 steps and {te[40]:.2f} fs after 40 (planted 1.0 and 2.0)",
                abs(te[0]) < 0.05 and abs(te[20] - 1.0) < 0.15 and abs(te[40] - 2.0) < 0.2)
    ok &= check("rollout starts on the truth", res["models"]["4fs"]["rollout_start_differs_from_truth_by"] < 1e-6)
    ex = r2["examples"]
    ok &= check("examples: three per kind, model dots on the model's times, true path every 0.25 fs",
                len(ex) == 3 and len(ex[0]["model_value"]) == n_steps + 1 and len(ex[0]["true_value"]) == frame_of(n_steps * step) + 1
                and abs(ex[0]["model_value"][0] - ex[0]["true_value"][0]) < 1e-6)
    own = np.array(ex[0]["own_spring_value"]); tv = np.array(ex[0]["true_value"])
    ok &= check(f"examples: the own spring follows a perfect spring for the first 40 fs (largest gap {np.abs(own - tv)[:160].max():.4f} A)", np.abs(own - tv)[:160].max() < 0.004)
    # ---- what the independent review asked to add
    al = res["models"]["4fs"]["one_step"]["H-O-H"]["swing_change_along"]["waves_by_group"]
    ok &= check(f"change of swing size along the swing, per run: average {al['average']:.4f} +- {al['average_uncertainty']:.4f} degrees "
                f"(planted -0.03 x {typical:.2f} = {-0.03 * typical:.4f}), from {al['groups']} runs",
                al["groups"] == R and abs(al["average"] / typical + 0.03) < 0.012 and al["average_uncertainty"] < 0.02)
    gv = g["value_error"]["waves_by_group"]
    big = max(("once", "twice"), key=lambda k_: gv[k_])
    ok &= check(f"the planted pattern stands far above its uncertainty: {big} per cycle {gv[big]:.4f} +- {gv[big + '_uncertainty']:.5f} A",
                gv[big] > 20 * gv[big + "_uncertainty"])
    rest = res["kinds"]["O-H"]["resting_value_difference_between_two_times"]
    ok &= check(f"how much the resting value differs between two times is stored ({rest['time_between_fs']} fs: {['%.4f' % v for v in rest['root_mean_square']]} A)",
                len(rest["time_between_fs"]) >= 2 and all(np.isfinite(rest["root_mean_square"])))
    pl = res["models"]["4fs"]["one_step"]["H-O-H"]["swing_error"]["waves_by_group"]
    ok &= check(f"the plain swing difference per run is stored too ({pl['average']:.4f} +- {pl['average_uncertainty']:.4f} degrees) and is not below the part along the swing",
                pl["average"] >= al["average"] - 1e-9)
    ctl = res["models"]["4fs"]["rollout_control"]["O-H"]
    cr = np.array(ctl["swing_model_mean"]) / np.array(ctl["swing_true_mean"])
    out_share = np.array(ctl["share_more_than_a_quarter_cycle_out"])
    ok &= check(f"control (true path from another start time): swing ratio stays near 1 ({cr.min():.3f} to {cr.max():.3f}) and about half are more than a "
                f"quarter cycle out ({out_share.mean():.2f})", abs(cr - 1).max() < 0.03 and 0.35 < out_share.mean() < 0.65 and "examples" not in ctl)
    own = res["models"]["4fs"]["rollout"]["H-O-H"].get("own_resting_value")
    ok &= check("swing about the model's own resting value: given for the angle (4 fs is under a quarter of its cycle), not for the bond",
                own is not None and "own_resting_value" not in r2)
    k20 = 20
    ok &= check(f"swing about its own resting value after 20 steps: model over truth {own['swing_model_mean'][k20] / own['swing_true_mean'][k20]:.3f} (planted 0.80); "
                f"not given near the ends", abs(own["swing_model_mean"][k20] / own["swing_true_mean"][k20] - 0.80) < 0.04
                and own["swing_model_mean"][0] is None and own["swing_model_mean"][-1] is None)
    ok &= check("medians are stored beside the means", len(r2["swing_model_median"]) == n_steps + 1)
    # the rounding of the stored truth: about zero for this exact made-up truth, and found when the truth is rounded to 6 figures as the stored runs are
    from eval.vib_analyse_water import prepare_truth
    wb_, wa_ = vb.water_coordinates(3 * M)
    exact_floor = kb["rounding_of_the_stored_truth"]
    Q6 = np.vectorize(lambda v: float(f"{v:.5e}"))(Q[:1, :2000])
    tr6 = prepare_truth(Q6, P[:1, :2000], fake.numbers, cell, fake.masses, wb_, wa_, log=lambda *a: None)
    ok &= check(f"rounding of the stored truth: {exact_floor:.1e} A for the exact made-up truth, {tr6['kind']['O-H']['rounding_of_the_stored_truth']:.1e} A once it is "
                f"rounded to 6 figures (expected between 4e-6 and 4e-5: the last digit kept is 1e-5 A below 10 A and 1e-4 A above)",
                exact_floor < 2e-6 and 4e-6 < tr6["kind"]["O-H"]["rounding_of_the_stored_truth"] < 4e-5)
    import json
    from eval.vib_analyse_water import clean_json
    res = clean_json(res)
    json.dumps(res, allow_nan=False)
    if len(sys.argv) > 1:                               # python checks/test_vib_analyse_water.py some.json : keep the result, to try the plots on
        json.dump(res, open(sys.argv[1], "w"))
    ok &= check("the result is valid JSON (no values that are not numbers)", True)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
