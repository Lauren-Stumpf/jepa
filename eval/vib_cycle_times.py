"""
R14, second part: how long is one cycle of each bond, and how steady is it? See experiments/R14/card.md.

Why. The failure looked for is narrow: a model whose step is as long as one cycle of a bond lands that bond on
nearly the same place of its swing at every step, so an error that depends on the place in the swing would point
the same way step after step and add up. To look for it, models are to be trained with a step equal to a bond's
cycle time. This file measures, from true paths only (no model), what those cycle times are and whether a bond
keeps its cycle time for long enough that "a step as long as one cycle" means anything.

Input: the true paths of eval/vib_run_organic.py (stage truth): positions and momenta every 1 fs.

For every bond (and angle) of every start:
  name            the two elements, each with its number of bonded neighbours: "C4-H1" is a hydrogen on a carbon
                  with four neighbours, "C3-O1" a carbonyl, "C4-O2" an alcohol or ether carbon-oxygen bond. (Named by
                  elements alone, single and double bonds would be mixed.) Angles: the three elements, centre in the
                  middle, the centre with its number of neighbours.
  cycle time      first the largest peak of the spectrum between 5 and 60 fs; then the resting value is taken as
                  the average over 4 such cycles around each time (at most 160 fs), removed, and the peak found again
                  within 0.7 to 1.4 times the first value.
  clean share     the share of the bond's fast movement that lies within 20% of that cycle time. Near 1: the bond
                  moves as one vibration. Low: several vibrations of the molecule move this bond at once, and "its
                  cycle" is not well defined.
  place in the cycle at every saved time, from the value and its rate of change (eval/vibrations.cycle_position),
                  counted on through the cycles (1.0 = one full cycle later).
  time of each cycle    the times at which the count passes a whole number; the differences are the lengths of the
                  single cycles. Their spread (standard deviation) says how much the cycle time wanders.
  steps in line   for a step length h: start at some time, look at the place in the cycle after 1, 2, 3, ... steps
                  of h. A whole number m of cycles is expected per step (m = h / cycle time, rounded, at least 1). The
                  number of steps before the place has moved by more than a quarter of a cycle from where "m cycles
                  per step" would put it. The median over start times 10 fs apart. At most 100, and limited by the
                  length of the path (then a lower limit).
                  This is the number that decides whether a model with step h could hit this bond at the same place
                  often enough for an error to add up.

Output: a JSON file with, per kind, the spread of cycle times between bonds, the wander within a bond, and the
steps in line for each candidate step length; and per bond the numbers behind it (for the scatter picture).

  python eval/vib_cycle_times.py --truth results/eval/r14/organic_truth.npz --out results/eval/r14/organic_cycle_times.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval import vibrations as vb  # noqa: E402

MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}
SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O"}
SEARCH_FS = (5.0, 60.0)
BAND = (0.7, 1.4)
WINDOW_CYCLES, MAX_WINDOW_FS = 4.0, 160.0
QUARTER = 0.25


def names_with_neighbours(numbers, bonds, angles):
    """One name per bond, then per angle (see the top of the file)."""
    deg = np.bincount(np.asarray(bonds).reshape(-1), minlength=len(numbers))
    tag = [f"{SYMBOL[int(z)]}{int(d)}" for z, d in zip(numbers, deg)]
    key = lambda i: (-int(numbers[i]), -int(deg[i]))                      # noqa: E731  heavier element first, then more neighbours
    out = []
    for i, j in np.asarray(bonds).reshape(-1, 2):
        a, b = sorted((int(i), int(j)), key=key)
        out.append(f"{tag[a]}-{tag[b]}")
    for i, c, j in np.asarray(angles).reshape(-1, 3):
        a, b = sorted((int(i), int(j)), key=lambda k: -int(numbers[k]))
        out.append(f"{SYMBOL[int(numbers[a])]}-{tag[int(c)]}-{SYMBOL[int(numbers[b])]}")
    return out


def counted_place(x, rate, mean, period_fs):
    """Place in the cycle counted on through the cycles: [T] -> [T], starting between 0 and 1, +1 per full cycle."""
    pos = vb.cycle_position(x, rate, mean, period_fs)
    return np.unwrap(vb.TWO_PI * pos) / vb.TWO_PI


def cycle_lengths(t, place):
    """The lengths (fs) of the single cycles: differences of the times at which the counted place passes a whole
    number going up (linear between saved times)."""
    k = np.floor(place)
    up = np.where(k[1:] > k[:-1])[0]
    if len(up) < 2:
        return np.array([])
    frac = (k[up + 1] - place[up]) / (place[up + 1] - place[up])
    cross = t[up] + frac * (t[up + 1] - t[up])
    whole = k[up + 1]
    d = np.diff(cross)
    return d[np.diff(whole) == 1]                                          # only neighbouring whole numbers


def steps_in_line(t, place, period_fs, step_fs, every_fs=10.0, max_steps=100):
    """See the top of the file. Returns (median over the start times of the number of steps in line, the largest
    number of steps the path allows, m). A start time counts only if the path allows at least 4 steps from it; where
    the place never leaves the quarter cycle, the number of steps the path allows from that start is used, so the
    result is then a lower limit."""
    m = max(1, int(round(step_fs / period_fs)))
    t0 = np.arange(t[0], t[-1] - 4.0 * step_fs + 1e-9, every_fs)
    if len(t0) == 0:
        return None, 0, m
    n = np.arange(1, max_steps + 1)
    when = t0[:, None] + n[None, :] * step_fs                                # [A, N]
    inside = when <= t[-1] + 1e-9
    landed = np.interp(when, t, place) - np.interp(t0, t, place)[:, None] - n[None, :] * m
    bad = (np.abs(landed) > QUARTER) & inside
    allowed = inside.sum(1)
    first_bad = np.where(bad.any(1), bad.argmax(1), allowed)                 # index of the first step out of line = steps in line
    return float(np.median(first_bad)), int(allowed.max()), m


def measure(times, q, p, numbers, steps_fs, log=print):
    """times [T] fs; q, p [T, n, 3] of one start; numbers [n]. Returns a list of dicts, one per bond and angle."""
    dt = float(times[1] - times[0])
    m = np.array([MASS[int(z)] for z in numbers])
    bonds = vb.find_bonds(q, numbers)
    angles = vb.find_angles(bonds, len(numbers))
    names = names_with_neighbours(numbers, bonds, angles)
    X = vb.values(q, bonds, angles); V = vb.rates(q, p, m, bonds, angles)
    T = X.shape[0]
    _, first, _ = vb.mean_and_period(X, dt, SEARCH_FS[0], SEARCH_FS[1], pad=4)
    rows = []
    for c in range(X.shape[1]):
        window = min(WINDOW_CYCLES * first[c], MAX_WINDOW_FS)
        L = vb.local_mean(X[:, [c]], dt, window)
        _, per, clean = vb.mean_and_period(X[:, [c]] - L, dt, max(BAND[0] * first[c], 2.5 * dt), BAND[1] * first[c], pad=4)
        per, clean = float(per[0]), float(clean[0])
        h = max(1, int(round(0.5 * window / dt)))
        sl = slice(h, T - h)                                               # where the resting value is a centred average
        if sl.stop - sl.start < 8 * per / dt:
            continue
        t = times[sl]
        place = counted_place(X[sl, c], V[sl, c], L[sl, 0], per)
        fit = np.polyfit(t, place, 1)
        lengths = cycle_lengths(t, place)
        row = {"name": names[c], "is_bond": bool(c < len(bonds)), "mean_value": float(X[:, c].mean()),
               "cycle_time_fs": per, "clean_share": clean,
               "cycle_time_from_the_count_fs": float(1.0 / fit[0]) if fit[0] > 0 else None,
               "swing_size": float(np.mean(vb.swing_size(X[sl, c], V[sl, c], L[sl, 0], per))),
               "cycles_seen": int(len(lengths)),
               "single_cycle_mean_fs": float(lengths.mean()) if len(lengths) else None,
               "single_cycle_spread_fs": float(lengths.std(ddof=1)) if len(lengths) > 2 else None,
               "steps_in_line": {}}
        for s_fs in steps_fs:
            med, most, mm = steps_in_line(t, place, per, s_fs)
            row["steps_in_line"][f"{s_fs:g}"] = {"median": med, "most_the_path_allows": most, "cycles_per_step": mm}
        # a step exactly as long as this bond's own cycle: the best any single step length could do for it
        med, most, _ = steps_in_line(t, place, per, per)
        row["steps_in_line_at_its_own_cycle_time"] = {"median": med, "most_the_path_allows": most}
        rows.append(row)
    return rows


def _one(job):
    s, times, q, p, numbers, steps_fs = job
    return s, measure(times, q, p, numbers, steps_fs)


def pct(a, qs=(10, 25, 50, 75, 90)):
    a = np.asarray([x for x in a if x is not None], float)
    return [float(np.percentile(a, q)) for q in qs] if len(a) else None


def summarise(rows, steps_fs, min_coordinates=20):
    kinds = {}
    for name in sorted({r["name"] for r in rows}):
        rs = [r for r in rows if r["name"] == name]
        k = {"coordinates": len(rs), "is_bond": rs[0]["is_bond"], "molecules": len({r["molecule"] for r in rs}),
             "mean_value": float(np.mean([r["mean_value"] for r in rs])),
             "cycle_time_fs_10_25_50_75_90": pct([r["cycle_time_fs"] for r in rs]),
             "clean_share_10_25_50_75_90": pct([r["clean_share"] for r in rs]),
             "single_cycle_spread_fs_10_25_50_75_90": pct([r["single_cycle_spread_fs"] for r in rs]),
             "swing_size_10_25_50_75_90": pct([r["swing_size"] for r in rs]),
             "steps_in_line_at_its_own_cycle_time_10_25_50_75_90": pct([r["steps_in_line_at_its_own_cycle_time"]["median"] for r in rs]),
             "enough_to_report": len(rs) >= min_coordinates,
             "steps_in_line_by_step_fs": {}}
        for s_fs in steps_fs:
            key = f"{s_fs:g}"
            k["steps_in_line_by_step_fs"][key] = pct([r["steps_in_line"][key]["median"] for r in rs], (25, 50, 75))
        kinds[name] = k
    return kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--steps_from_fs", type=float, default=4.0)
    ap.add_argument("--steps_to_fs", type=float, default=40.0)
    ap.add_argument("--steps_every_fs", type=float, default=0.5)
    ap.add_argument("--max_starts", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with np.load(args.truth, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    checks = json.loads(str(z["checks"])) if "checks" in z else {}
    if checks and not (checks.get("agrees_with_r04") and checks.get("backwards_agrees_with_the_stored_frame", True)):
        print("the true-path file says one of its checks failed; not analysed"); return 1
    times, numbers = z["times_fs"], z["numbers"]
    S = numbers.shape[0] if not args.max_starts else min(numbers.shape[0], args.max_starts)
    steps_fs = np.round(np.arange(args.steps_from_fs, args.steps_to_fs + 1e-9, args.steps_every_fs), 6).tolist()
    jobs = []
    for s in range(S):
        n = int((numbers[s] > 0).sum())
        q, p = z["q"][:, s, :n], z["p"][:, s, :n]
        if not (np.isfinite(q).all() and np.isfinite(p).all()):
            print(f"start {s}: the true path has values that are not numbers; left out"); continue
        jobs.append((s, times, q, p, numbers[s, :n], steps_fs))
    rows = []
    if args.workers > 1:
        import multiprocessing as mp
        with mp.Pool(args.workers) as pool:
            results = pool.map(_one, jobs)
    else:
        results = [_one(j) for j in jobs]
    for s, rs in results:
        for r in rs:
            r.update({"start": int(s), "molecule": str(z["molecule"][s]), "split": str(z["split"][s])})
            rows.append(r)
    print(f"{len(jobs)} starts, {len(rows)} bonds and angles", flush=True)
    kinds = summarise(rows, steps_fs)
    for name, k in kinds.items():
        if k["enough_to_report"] and k["is_bond"]:
            c, sp, own = k["cycle_time_fs_10_25_50_75_90"], k["single_cycle_spread_fs_10_25_50_75_90"], k["steps_in_line_at_its_own_cycle_time_10_25_50_75_90"]
            print(f"{name}: {k['coordinates']} bonds in {k['molecules']} molecules, {k['mean_value']:.3f} A; cycle time {c[2]:.2f} fs (middle half of the bonds {c[1]:.2f} to {c[3]:.2f}); "
                  f"one bond's cycles differ by {sp[2]:.2f} fs; clean share {k['clean_share_10_25_50_75_90'][2]:.2f}; "
                  f"steps in line with a step of its own cycle time: {own[2]:.0f} (middle half {own[1]:.0f} to {own[3]:.0f})")
    out = {"truth": args.truth, "path_fs": [float(times[0]), float(times[-1])], "starts": S, "steps_fs": steps_fs,
           "tested_on": "true paths only (PET-MAD dynamics of R04's starts: 63 states of 21 molecules our 8 fs model was trained on, 63 of 21 it never saw); no model",
           "kinds": kinds, "coordinates": rows}
    with open(args.out, "w") as f:
        json.dump(out, f, allow_nan=False)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
