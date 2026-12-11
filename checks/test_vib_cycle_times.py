"""
Tests of eval/vib_cycle_times.py on made-up motions with known answers. No model, no cluster.
  python checks/test_vib_cycle_times.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval import vibrations as vb  # noqa: E402
from eval import vib_cycle_times as ct  # noqa: E402


def check(text, cond):
    print(("PASS  " if cond else "FAIL  ") + text)
    return bool(cond)


def main():
    ok = True
    t = np.arange(0.0, 900.0, 1.0)
    T0 = 10.7
    # 1. a perfect spring: value and rate known exactly
    x = 1.09 + 0.04 * np.cos(vb.TWO_PI * t / T0 + 0.3); r = -0.04 * (vb.TWO_PI / T0) * np.sin(vb.TWO_PI * t / T0 + 0.3)
    place = ct.counted_place(x, r, 1.09, T0)
    ok &= check(f"perfect spring: the counted place rises by one per cycle (slope {np.polyfit(t, place, 1)[0] * T0:.6f})", abs(np.polyfit(t, place, 1)[0] * T0 - 1) < 1e-6)
    L = ct.cycle_lengths(t, place)
    ok &= check(f"perfect spring: {len(L)} single cycles of {L.mean():.4f} fs, spread {L.std(ddof=1):.1e} fs", len(L) > 75 and abs(L.mean() - T0) < 1e-3 and L.std(ddof=1) < 1e-2)
    med, most, m = ct.steps_in_line(t, place, T0, T0)
    ok &= check(f"perfect spring, step = cycle: in line for as long as the path allows from the middle start ({med:.0f} steps, most {most}), m = {m}", m == 1 and med >= 35 and most >= 80)
    # a step 0.5 fs shorter than the cycle: the place slips by 0.5/10.7 of a cycle per step, so 5 steps stay within a quarter (5 x 0.0467 = 0.234), the 6th does not
    med, _, _ = ct.steps_in_line(t, place, T0, T0 - 0.5)
    ok &= check(f"perfect spring, step 0.5 fs short of the cycle: {med:.0f} steps in line (expected 5)", med == 5)
    med, _, m = ct.steps_in_line(t, place, T0, 2 * T0 + 0.5)
    ok &= check(f"perfect spring, step = two cycles + 0.5 fs: m = {m}, {med:.0f} steps in line (expected 5)", m == 2 and med == 5)
    med, _, m = ct.steps_in_line(t, place, T0, 4.0)
    ok &= check(f"perfect spring, step 4 fs (0.37 of a cycle, compared with one cycle per step): {med:.0f} steps in line (expected 0)", m == 1 and med == 0)

    # 2. a cycle time that wanders slowly between 10.2 and 11.2 fs (period 300 fs)
    rate_of_count = 1.0 / (T0 + 0.5 * np.sin(vb.TWO_PI * t / 300.0))
    count = np.cumsum(rate_of_count) - rate_of_count[0]
    x = 1.09 + 0.04 * np.cos(vb.TWO_PI * count); r = -0.04 * vb.TWO_PI * rate_of_count * np.sin(vb.TWO_PI * count)
    place = ct.counted_place(x, r, 1.09, T0)
    L = ct.cycle_lengths(t, place)
    ok &= check(f"wandering cycle time: single cycles from {L.min():.2f} to {L.max():.2f} fs (made with 10.2 to 11.2), spread {L.std(ddof=1):.2f} fs (expected 0.35)",
                abs(L.min() - 10.2) < 0.08 and abs(L.max() - 11.2) < 0.08 and abs(L.std(ddof=1) - 0.354) < 0.03)
    med, _, _ = ct.steps_in_line(t, place, T0, T0)
    # the count runs ahead of a steady clock by up to 0.5 * 300 / (2 pi * 10.7^2) x 2 = 0.42 cycles peak to peak: out of line by a quarter after some tens of fs
    ok &= check(f"wandering cycle time, step = mean cycle: {med:.0f} steps in line (between 3 and 15: it does leave the quarter cycle)", 3 <= med <= 15)

    # 3. names
    numbers = np.array([6, 8, 8, 1, 6, 1, 1, 1])          # acetic acid: C(=O)(O-H)-CH3
    bonds = np.array([[0, 1], [0, 2], [2, 3], [0, 4], [4, 5], [4, 6], [4, 7]])
    angles = vb.find_angles(bonds, 8)
    names = ct.names_with_neighbours(numbers, bonds, angles)
    ok &= check(f"names of the bonds of acetic acid: {names[:7]}", names[:7] == ["O1-C3", "O2-C3", "O2-H1", "C4-C3", "C4-H1", "C4-H1", "C4-H1"])
    ok &= check(f"names of two of its angles: {sorted(set(names[7:]))[:3]} ...", "O-C3-O" in names[7:] and "H-C4-H" in names[7:] and "C-O2-H" in names[7:])

    # 4. the whole measurement on a made-up three-atom molecule (two C-H like bonds with different cycle times, exact momenta)
    tt = np.arange(-60.0, 700.0, 1.0)
    T1, T2 = 10.9, 12.3
    d1 = 1.09 + 0.05 * np.cos(vb.TWO_PI * tt / T1); v1 = -0.05 * vb.TWO_PI / T1 * np.sin(vb.TWO_PI * tt / T1)
    d2 = 1.09 + 0.03 * np.cos(vb.TWO_PI * tt / T2 + 1.0); v2 = -0.03 * vb.TWO_PI / T2 * np.sin(vb.TWO_PI * tt / T2 + 1.0)
    q = np.zeros((len(tt), 3, 3)); vel = np.zeros_like(q)
    q[:, 1, 0], vel[:, 1, 0] = d1, v1                      # hydrogen 1 along x from a carbon held at the origin
    q[:, 2, 1], vel[:, 2, 1] = d2, v2                      # hydrogen 2 along y
    numbers = np.array([6, 1, 1])
    p = vel * np.array([ct.MASS[6], ct.MASS[1], ct.MASS[1]])[None, :, None] / vb.FS
    rows = ct.measure(tt, q, p, numbers, [10.9, 12.3, 8.0])
    b = [r for r in rows if r["is_bond"]]
    ok &= check(f"made-up molecule: two bonds named {[r['name'] for r in b]}, cycle times {[round(r['cycle_time_fs'], 2) for r in b]} fs (made with 10.9 and 12.3)",
                len(b) == 2 and b[0]["name"] == "C2-H1" and abs(b[0]["cycle_time_fs"] - T1) < 0.05 and abs(b[1]["cycle_time_fs"] - T2) < 0.05)
    ok &= check(f"made-up molecule: clean shares {[round(r['clean_share'], 2) for r in b]}, single-cycle spreads {[round(r['single_cycle_spread_fs'], 3) for r in b]} fs, swings {[round(r['swing_size'], 3) for r in b]} A",
                all(r["clean_share"] > 0.9 and r["single_cycle_spread_fs"] < 0.05 for r in b) and abs(b[0]["swing_size"] - 0.05) < 0.003 and abs(b[1]["swing_size"] - 0.03) < 0.003)
    s1 = b[0]["steps_in_line"]; s2 = b[1]["steps_in_line"]
    ok &= check(f"made-up molecule, step 10.9 fs: bond 1 in line for {s1['10.9']['median']:.0f} steps (the path's limit), bond 2 for {s2['10.9']['median']:.0f} (expected 2: it slips 1.4/12.3 of a cycle per step)",
                s1["10.9"]["median"] >= 20 and s2["10.9"]["median"] == 2)
    ok &= check(f"made-up molecule, step 12.3 fs: bond 2 in line for {s2['12.3']['median']:.0f} steps, bond 1 for {s1['12.3']['median']:.0f} (expected 1)", s2["12.3"]["median"] >= 20 and s1["12.3"]["median"] == 1)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
