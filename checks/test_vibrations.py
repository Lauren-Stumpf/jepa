"""
Tests for eval/vibrations.py (R14), on systems with a known answer. No model, no cluster.

  python checks/test_vibrations.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import vibrations as vb  # noqa: E402


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return bool(ok)


def diatomic_spring(period_fs, mean, amp, masses, t):
    """Two atoms on the x axis joined by a perfect spring, centre of mass at rest. Returns q [T, 2, 3]
    and p [T, 2, 3] (ASE units) at the times t (fs): the bond length is mean + amp * cos(2 pi t / period)."""
    w = vb.TWO_PI / period_fs
    r = mean + amp * np.cos(w * t)
    rdot = -amp * w * np.sin(w * t)                    # Angstrom per fs
    m1, m2 = masses
    x1, x2 = -r * m2 / (m1 + m2), r * m1 / (m1 + m2)
    v1, v2 = -rdot * m2 / (m1 + m2), rdot * m1 / (m1 + m2)
    q = np.zeros((len(t), 2, 3)); p = np.zeros((len(t), 2, 3))
    q[:, 0, 0], q[:, 1, 0] = x1, x2
    p[:, 0, 0], p[:, 1, 0] = v1 * m1 / vb.FS, v2 * m2 / vb.FS
    return q, p, r, rdot


def main():
    ok = True
    rng = np.random.default_rng(0)

    # 1. constants agree with the rest of the repository
    from eval.breakdown_organic import BOND_FACTOR, RADIUS
    from eval.breakdown_water import FS
    ok &= check("constants equal those of breakdown_water / breakdown_organic", vb.FS == FS and vb.RADIUS == RADIUS and vb.BOND_FACTOR == BOND_FACTOR)

    # 2. values and rates of a bond against the exact formula
    masses = np.array([15.9994, 1.00794])
    t = np.arange(0, 200, 0.25)
    q, p, r, rdot = diatomic_spring(9.26, 0.963, 0.03, masses, t)
    bonds, angles = np.array([[0, 1]]), np.zeros((0, 3), int)
    x = vb.values(q, bonds, angles)[:, 0]
    xr = vb.rates(q, p, masses, bonds, angles)[:, 0]
    ok &= check("bond length of a diatomic", np.allclose(x, r, atol=1e-12))
    ok &= check("bond rate of a diatomic (Angstrom per fs)", np.allclose(xr, rdot, atol=1e-9))

    # 3. an angle and its rate: a rigid arm turning about the centre atom at a known speed
    arm = np.radians(100.0 + 0.5 * t)                 # the angle opens by 0.5 degrees per fs
    q3 = np.zeros((len(t), 3, 3)); p3 = np.zeros((len(t), 3, 3))
    q3[:, 0] = [1.0, 0.0, 0.0]
    q3[:, 2, 0], q3[:, 2, 1] = np.cos(arm), np.sin(arm)
    m3 = np.array([1.0, 16.0, 1.0])
    wdeg = np.radians(0.5)
    p3[:, 2, 0], p3[:, 2, 1] = -np.sin(arm) * wdeg * m3[2] / vb.FS, np.cos(arm) * wdeg * m3[2] / vb.FS
    a_ = np.array([[0, 1, 2]])
    ang = vb.values(q3, np.zeros((0, 2), int), a_)[:, 0]
    angr = vb.rates(q3, p3, m3, np.zeros((0, 2), int), a_)[:, 0]
    inside = np.degrees(arm) < 175.0               # beyond a straight line the angle folds back
    ok &= check("angle of three atoms (degrees)", np.allclose(ang[inside], np.degrees(arm)[inside], atol=1e-9))
    ok &= check("angle rate (degrees per fs)", np.allclose(angr[inside], 0.5, atol=1e-6))

    # 4. periodic copies: a bond across the box edge has its true length
    box = np.array([12.4, 12.4, 12.4])
    qb = np.array([[[0.2, 5.0, 5.0], [12.4 - 0.7, 5.0, 5.0]]])
    ok &= check("bond across the box edge", abs(vb.values(qb, bonds, angles, box)[0, 0] - 0.9) < 1e-12)

    # 5. mean, cycle time and clean share of a clean vibration, long and short paths
    mean, period, clean = vb.mean_and_period(x[:, None], 0.25)
    ok &= check(f"cycle time from a 200 fs path at 0.25 fs: {period[0]:.4f} fs (true 9.26)", abs(period[0] - 9.26) < 0.02 and abs(mean[0] - 0.963) < 1e-3 and clean[0] > 0.95)
    t1 = np.arange(0, 200, 1.0)
    x1 = 1.09 + 0.03 * np.cos(vb.TWO_PI * t1 / 11.1 + 0.7)
    mean1, period1, clean1 = vb.mean_and_period(x1[:, None], 1.0)
    ok &= check(f"cycle time from a 200 fs path at 1 fs: {period1[0]:.3f} fs (true 11.1)", abs(period1[0] - 11.1) < 0.1 and clean1[0] > 0.95)
    drift = np.cumsum(rng.standard_normal(len(t1))) * 0.01
    _, _, clean_d = vb.mean_and_period(drift[:, None], 1.0)
    ok &= check(f"a path that only drifts has a small clean share ({clean_d[0]:.2f})", clean_d[0] < 0.5)
    two = np.stack([x1, 1.5 + 0.02 * np.cos(vb.TWO_PI * t1 / 30.0)], 1)
    _, period2, _ = vb.mean_and_period(two, 1.0)
    ok &= check("two coordinates at once keep their own cycle times", abs(period2[0] - 11.1) < 0.1 and abs(period2[1] - 30.0) < 0.5)

    # 6. position in the cycle advances by time / period; swing size is constant; 0 is fully stretched
    pos = vb.cycle_position(x, xr, 0.963, 9.26)
    want = (t / 9.26) % 1.0
    ok &= check("position in the cycle of a perfect spring", np.allclose(vb.cycle_difference(pos, want), 0.0, atol=1e-6))
    ok &= check("swing size of a perfect spring is its amplitude", np.allclose(vb.swing_size(x, xr, 0.963, 9.26), 0.03, atol=1e-9))
    ok &= check("position 0 is fully stretched, 0.5 fully squeezed",
                abs(vb.cycle_position(1.0, 0.0, 0.9, 9.0)) < 1e-12 and abs(vb.cycle_position(0.8, 0.0, 0.9, 9.0) - 0.5) < 1e-12
                and abs(vb.cycle_position(0.9, -0.1, 0.9, 9.0) - 0.25) < 1e-12)

    # 7. the two definitions of the position in the cycle agree on a clean vibration
    idx = np.arange(60, 700, 37)
    a = np.array([vb.cycle_position_from_peaks(x, 0.25, int(i)) for i in idx])
    ok &= check("position from peaks of the path agrees with position from the state", np.nanmax(np.abs(vb.cycle_difference(a, pos[idx]))) < 0.01)

    # 8. the perfect spring predictor is exact for a perfect spring, at any jump
    for tau in (1.0, 4.0, 16.0, 64.0):
        k = int(round(tau / 0.25))
        xs, rs = vb.spring(x[:-k], xr[:-k], 0.963, 9.26, tau)
        ok &= check(f"spring predictor over {tau:g} fs", np.allclose(xs, x[k:], atol=1e-9) and np.allclose(rs, xr[k:], atol=1e-9))

    # 9. the straight-line predictor moves atoms along their velocities
    qs = vb.straight_line(q[0], p[0], masses, 2.0)
    ok &= check("straight-line predictor", np.allclose(qs[:, 0], q[0, :, 0] + 2.0 * vb.FS * p[0, :, 0] / masses, atol=1e-12))

    # 10. bonds, angles and kind names of a small molecule (methanol-like: C, O, 4 H)
    numbers = np.array([6, 8, 1, 1, 1, 1])
    qm = np.array([[0.0, 0.0, 0.0], [1.43, 0.0, 0.0], [-0.36, 1.03, 0.0], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89], [1.75, 0.90, 0.0]])
    b = vb.find_bonds(qm[None], numbers)
    an = vb.find_angles(b, len(numbers))
    names = vb.kinds(numbers, b, an)
    ok &= check("methanol: 5 bonds (C-O, three C-H, O-H)", sorted(names[:len(b)]) == ["C-H", "C-H", "C-H", "C-O", "O-H"])
    ok &= check("methanol: 7 angles (3 H-C-H, 3 O-C-H, 1 C-O-H)", sorted(names[len(b):]) == ["C-O-H"] + ["H-C-H"] * 3 + ["O-C-H"] * 3)
    wb, wa = vb.water_coordinates(6)
    ok &= check("water triplets: 4 bonds, 2 angles", wb.tolist() == [[0, 1], [3, 4], [0, 2], [3, 5]] and wa.tolist() == [[1, 0, 2], [4, 3, 5]])

    # 11. averages along the cycle and the "once / twice per cycle" summary recover a planted pattern
    pos_r = rng.random(20000)
    y = 0.3 + 2.0 * np.cos(vb.TWO_PI * (pos_r - 0.1)) + 0.5 * np.cos(2 * vb.TWO_PI * (pos_r - 0.3)) + 0.2 * rng.standard_normal(20000)
    w = vb.first_two_waves(pos_r, y)
    ok &= check(f"planted pattern: average {w['average']:.2f} (0.3), once {w['once']:.2f} (2.0), twice {w['twice']:.2f} (0.5)",
                abs(w["average"] - 0.3) < 0.02 and abs(w["once"] - 2.0) < 0.02 and abs(w["twice"] - 0.5) < 0.02)
    bn = vb.binned(pos_r, y, 24)
    truth = 0.3 + 2.0 * np.cos(vb.TWO_PI * (np.array(bn["centre"]) - 0.1)) + 0.5 * np.cos(2 * vb.TWO_PI * (np.array(bn["centre"]) - 0.3))
    ok &= check("binned averages follow the planted pattern", np.max(np.abs(np.array(bn["mean"]) - truth)) < 0.1 and sum(bn["count"]) == 20000)
    flat = vb.first_two_waves(pos_r, 0.2 * rng.standard_normal(20000))
    ok &= check("no pattern: once and twice are near zero", flat["once"] < 0.01 and flat["twice"] < 0.01)

    # 12. a vibration whose resting value drifts slowly: the local mean follows the drift, and the position in
    #     the cycle computed about the local mean is the true one (about the overall mean it would be wrong)
    tt = np.arange(0, 2000, 0.25)
    rest = 0.963 + 0.02 * np.sin(vb.TWO_PI * tt / 900.0)                       # slow drift of the resting length
    xd = rest + 0.03 * np.cos(vb.TWO_PI * tt / 9.26)
    vd = np.gradient(xd, 0.25)
    lm = vb.local_mean(xd[:, None], 0.25, 4 * 9.26)[:, 0]
    inner = (tt > 100) & (tt < 1900)
    ok &= check("local mean follows a slow drift of the resting value", np.max(np.abs(lm[inner] - rest[inner])) < 2e-3)
    pos_local = vb.cycle_position(xd, vd, lm, 9.26)
    err_local = np.abs(vb.cycle_difference(pos_local, (tt / 9.26) % 1.0))[inner]
    err_global = np.abs(vb.cycle_difference(vb.cycle_position(xd, vd, xd.mean(), 9.26), (tt / 9.26) % 1.0))[inner]
    ok &= check(f"position in the cycle about the local mean: largest error {err_local.max():.3f} of a cycle (about the overall mean {err_global.max():.3f})",
                err_local.max() < 0.02 and err_global.max() > 0.05)
    ok &= check("local mean of a constant is that constant, ends included", np.allclose(vb.local_mean(np.full((50, 2), 3.0), 1.0, 9.0), 3.0))
    ok &= check("local mean at the first point is the average of the first half window",
                abs(vb.local_mean(np.arange(20.0)[:, None], 1.0, 8.0)[0, 0] - 2.0) < 1e-12)

    # 13. the main cycle time of a kind, from several coordinates with slightly different cycle times
    many = np.stack([0.96 + 0.03 * np.cos(vb.TWO_PI * tt / T0 + ph) for T0, ph in zip(np.linspace(9.0, 9.5, 12), rng.random(12) * 6)], 1)
    Tk = vb.main_period([many[:, :6], many[:, 6:]], 0.25)
    ok &= check(f"main cycle time of a kind: {Tk:.2f} fs (coordinates between 9.0 and 9.5)", 9.0 <= Tk <= 9.5)

    # 14. once / twice per cycle with their uncertainty from groups: a planted pattern is found well above its
    #     uncertainty; with no pattern, once and twice are within about twice their uncertainty
    grp = rng.integers(0, 20, 20000)
    wg = vb.waves_by_group(pos_r, y, grp)
    ok &= check(f"by group, planted pattern: once {wg['once']:.2f} +- {wg['once_uncertainty']:.3f} (2.0), twice {wg['twice']:.2f} +- {wg['twice_uncertainty']:.3f} (0.5)",
                abs(wg["once"] - 2.0) < 0.03 and abs(wg["twice"] - 0.5) < 0.03 and wg["once"] > 20 * wg["once_uncertainty"] and wg["groups"] == 20)
    noise = 0.2 * rng.standard_normal(20000)
    wn = vb.waves_by_group(pos_r, noise, grp)
    ok &= check(f"by group, no pattern: once {wn['once']:.4f} +- {wn['once_uncertainty']:.4f}, twice {wn['twice']:.4f} +- {wn['twice_uncertainty']:.4f}",
                wn["once"] < 3 * wn["once_uncertainty"] and wn["twice"] < 3 * wn["twice_uncertainty"] and abs(wn["average"]) < 3 * wn["average_uncertainty"])
    bu = vb.binned_uncertainty(pos_r, noise, grp, 24)
    ok &= check("uncertainty of the binned averages from groups is near the expected 0.2 / sqrt(20000 / 24)", all(0.003 < u < 0.012 for u in bu))

    # 15. the change of swing size along the swing: exact for a scaled swing, zero on average for random error
    #     (where the plain difference of swing sizes is pushed upwards)
    xs_, rs_ = 0.963 + 0.03 * np.cos(vb.TWO_PI * pos_r), -0.03 * (vb.TWO_PI / 9.26) * np.sin(vb.TWO_PI * pos_r)
    al = vb.swing_change_along(0.963 + 0.97 * (xs_ - 0.963), 0.97 * rs_, xs_, rs_, 0.963, 9.26)
    ok &= check("swing change along the swing for a swing scaled by 0.97 is -0.03 x the swing", np.allclose(al, -0.03 * 0.03, atol=1e-12))
    ex, er = 0.008 * rng.standard_normal(20000), 0.008 * (vb.TWO_PI / 9.26) * rng.standard_normal(20000)
    al = vb.swing_change_along(xs_ + ex, rs_ + er, xs_, rs_, 0.963, 9.26)
    plain = vb.swing_size(xs_ + ex, rs_ + er, 0.963, 9.26) - vb.swing_size(xs_, rs_, 0.963, 9.26)
    ok &= check(f"random error: along the swing averages {al.mean():+.5f} (zero), the plain difference {plain.mean():+.5f} (pushed up)",
                abs(al.mean()) < 4 * al.std() / np.sqrt(20000) and plain.mean() > 0.0005)

    # 16. the truth moved in time by 0.5 fs (same swing, wrong timing): the plain difference is zero, the part along the
    #     swing is negative by swing x (1 - cos(2 pi x 0.5 / cycle time)), whichever way the shift goes (second review)
    for tau in (0.5, -0.5):
        ps = pos_r + tau / 9.26
        xm, rm_ = 0.963 + 0.03 * np.cos(vb.TWO_PI * ps), -0.03 * (vb.TWO_PI / 9.26) * np.sin(vb.TWO_PI * ps)
        al = vb.swing_change_along(xm, rm_, xs_, rs_, 0.963, 9.26)
        plain = vb.swing_size(xm, rm_, 0.963, 9.26) - vb.swing_size(xs_, rs_, 0.963, 9.26)
        want = -0.03 * (1.0 - np.cos(vb.TWO_PI * tau / 9.26))
        ok &= check(f"truth moved by {tau:+.1f} fs: plain swing difference {np.abs(plain).max():.1e} (zero), along the swing {al.mean():+.6f} (expected {want:+.6f})",
                    np.abs(plain).max() < 1e-12 and np.allclose(al, want, atol=1e-12))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
