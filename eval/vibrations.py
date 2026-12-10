"""
R14: fast vibrations (bond stretches and angle bends) in the true data and in the models.
See experiments/R14/card.md.

This file holds the pieces that need no model and no simulation, only arrays of positions and
momenta. They are used by the scripts that make the two graphs Lauren asked for on 8 Dec 2026:

  graph 1   the error of ONE model step, against where the bond (or angle) was in its vibration
            cycle when the step started;
  graph 2   single bonds and angles followed through a rollout, against the true path, with a
            perfect spring for comparison.

Words used here.
  coordinate      one bond length (Angstrom) or one angle between two bonds (degrees).
  rate            how fast a coordinate is changing (Angstrom per fs, or degrees per fs),
                  computed from the positions and the momenta of the same state.
  mean, period    of one coordinate, measured from its own TRUE path: the time average, and the
                  time of one cycle (from the largest peak of the spectrum of the path).
  position in the cycle
                  a number from 0 to 1 computed from one state (value and rate):
                  0 = fully stretched (the value is at its largest and about to fall),
                  0.25 = passing the mean on the way in, 0.5 = fully squeezed,
                  0.75 = passing the mean on the way out. For a perfect spring it advances by
                  (time / period) and so tells where in its swing the coordinate is.
  swing size      the largest distance from the mean that a perfect spring with this value and
                  rate would reach (same unit as the coordinate). For a perfect spring it is
                  constant in time.
  clean share     the share of a coordinate's FAST movement that happens at its main cycle time
                  (within 20% of it). The analysis scripts compute it after the slow drift of the
                  resting value (the local mean) has been taken out, so it does not ask "does this
                  coordinate drift?" but "is what is left one vibration, or several mixed?".
                  Near 1: one clean vibration. Small: several motions mixed, and "position in the
                  cycle" means little.

Units: positions in Angstrom; momenta in ASE units (sqrt(eV amu)); masses in amu; time in fs.
A velocity in Angstrom per fs is FS * p / m.
"""

import numpy as np

FS = 0.09822694788464063      # one femtosecond in ASE time units (the same constant as eval/breakdown_water.py)
RADIUS = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}     # covalent radii (A), Cordero et al. 2008 (as eval/breakdown_organic.py)
BOND_FACTOR = 1.3             # a pair is a bond if its mean true distance is below this x the sum of the radii
SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O"}
ORDER = {6: 0, 7: 1, 8: 2, 1: 3}                  # element order inside a kind name: C, N, O, H
CLEAN_BAND = 0.2              # "within 20% of the main cycle time"
TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------- which bonds and angles
def water_coordinates(n_atoms):
    """Bonds and angles of water stored as O H H triplets. Returns bonds [2M, 2] (O, H) and
    angles [M, 3] (H, O, H), as atom indices."""
    assert n_atoms % 3 == 0
    o = np.arange(0, n_atoms, 3)
    bonds = np.concatenate([np.stack([o, o + 1], 1), np.stack([o, o + 2], 1)])
    angles = np.stack([o + 1, o, o + 2], 1)
    return bonds, angles


def find_bonds(q, numbers):
    """q [T, n, 3]: true positions of one molecule at T times; numbers [n]. A pair of atoms is a
    bond if its distance, averaged over the T times, is below BOND_FACTOR x (sum of covalent
    radii): the rule of eval/breakdown_organic.find_bonds. Returns bonds [B, 2] with i < j."""
    q = np.asarray(q, float)
    d = np.linalg.norm(q[:, :, None] - q[:, None], axis=-1).mean(0)
    r = np.array([RADIUS[int(z)] for z in numbers])
    i, j = np.triu_indices(len(numbers), 1)
    keep = d[i, j] < BOND_FACTOR * (r[i] + r[j])
    return np.stack([i[keep], j[keep]], 1)


def find_angles(bonds, n_atoms):
    """Every pair of bonds that share an atom. Returns angles [A, 3] as (end, centre, end) with
    the first end index below the second."""
    nb = [[] for _ in range(n_atoms)]
    for i, j in np.asarray(bonds).reshape(-1, 2):
        nb[int(i)].append(int(j))
        nb[int(j)].append(int(i))
    out = []
    for c in range(n_atoms):
        s = sorted(nb[c])
        for x in range(len(s)):
            for y in range(x + 1, len(s)):
                out.append((s[x], c, s[y]))
    return np.array(out, dtype=int).reshape(-1, 3)


def bond_kind(z1, z2):
    """Name of a kind of bond from its two elements, for example 'C-H' or 'O-H'."""
    a, b = sorted((int(z1), int(z2)), key=lambda z: ORDER[z])
    return f"{SYMBOL[a]}-{SYMBOL[b]}"


def angle_kind(z_end1, z_centre, z_end2):
    """Name of a kind of angle: end-centre-end, for example 'H-O-H' or 'C-C-H'."""
    a, b = sorted((int(z_end1), int(z_end2)), key=lambda z: ORDER[z])
    return f"{SYMBOL[a]}-{SYMBOL[int(z_centre)]}-{SYMBOL[b]}"


def kinds(numbers, bonds, angles):
    """Kind names of the coordinates, bonds first and then angles (the order of values())."""
    numbers = np.asarray(numbers)
    return ([bond_kind(numbers[i], numbers[j]) for i, j in bonds]
            + [angle_kind(numbers[a], numbers[c], numbers[b]) for a, c, b in angles])


# ---------------------------------------------------------------- values and rates
def _vec(q, i, j, box):
    u = q[..., j, :] - q[..., i, :]
    if box is not None:
        box = np.asarray(box, float)
        u = u - box * np.round(u / box)        # nearest periodic copy (a cubic or brick-shaped box)
    return u


def values(q, bonds, angles, box=None):
    """q [..., n, 3]. Returns [..., B + A]: the B bond lengths (Angstrom), then the A angles
    (degrees). box: the three box lengths, or None for no periodic copies."""
    q = np.asarray(q, float)
    out = []
    if len(bonds):
        out.append(np.linalg.norm(_vec(q, bonds[:, 0], bonds[:, 1], box), axis=-1))
    if len(angles):
        u = _vec(q, angles[:, 1], angles[:, 0], box)
        v = _vec(q, angles[:, 1], angles[:, 2], box)
        c = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
        out.append(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    return np.concatenate(out, -1)


def rates(q, p, masses, bonds, angles, box=None, eps_fs=1e-3):
    """How fast every coordinate is changing in the state (q, p): [..., B + A] in Angstrom per fs
    (bonds) and degrees per fs (angles). Computed as the change of the coordinate when every
    atom is moved along its own velocity for eps_fs forwards and backwards (central difference)."""
    q, p = np.asarray(q, float), np.asarray(p, float)
    v = FS * p / np.asarray(masses, float)[:, None]          # Angstrom per fs
    return (values(q + eps_fs * v, bonds, angles, box) - values(q - eps_fs * v, bonds, angles, box)) / (2.0 * eps_fs)


def straight_line(q, p, masses, tau_fs):
    """Positions after tau_fs if every atom kept its present velocity (the straight-line predictor)."""
    return np.asarray(q, float) + tau_fs * FS * np.asarray(p, float) / np.asarray(masses, float)[:, None]


# ---------------------------------------------------------------- mean and cycle time of a true path
def mean_and_period(series, dt_fs, min_period_fs=4.0, max_period_fs=None, pad=8):
    """series [T, K]: K coordinates along one true path, dt_fs apart. Returns, per coordinate:
      mean          the time average;
      period_fs     the time of one cycle: the largest peak of the spectrum of (series - mean)
                    between min_period_fs and max_period_fs (default: a third of the path, so that
                    at least three cycles are seen), refined between frequency points;
      clean_share   the share of the movement (power at all cycle times shorter than half the path)
                    that lies within CLEAN_BAND of the main cycle time."""
    x = np.asarray(series, float)
    T = x.shape[0]
    assert x.ndim == 2 and T >= 16
    total_fs = T * dt_fs
    if max_period_fs is None:
        max_period_fs = total_fs / 3.0
    assert 2.0 * dt_fs < min_period_fs < max_period_fs, "the path is too coarse or too short for these cycle times"
    mean = x.mean(0)
    n = pad * T
    spec = np.abs(np.fft.rfft((x - mean) * np.hanning(T)[:, None], n=n, axis=0)) ** 2        # [F, K]
    f = np.fft.rfftfreq(n, d=dt_fs)                                                           # cycles per fs
    sel = np.where((f >= 1.0 / max_period_fs) & (f <= 1.0 / min_period_fs))[0]
    lo, hi = sel[0], sel[-1]
    k = lo + np.argmax(spec[lo:hi + 1], axis=0)                                               # [K]
    cols = np.arange(x.shape[1])
    # refine the peak with a parabola through the log of the three points around it
    km, kp = np.clip(k - 1, 0, len(f) - 1), np.clip(k + 1, 0, len(f) - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b, c = np.log(spec[km, cols]), np.log(spec[k, cols]), np.log(spec[kp, cols])
        shift = 0.5 * (a - c) / (a - 2.0 * b + c)
    shift = np.where(np.isfinite(shift) & (np.abs(shift) <= 1.0), shift, 0.0)
    f_peak = (k + shift) * (f[1] - f[0])
    period = 1.0 / f_peak
    # clean share: power within CLEAN_BAND of the peak, over the power at cycle times below half the path
    csum = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(spec, axis=0)])              # csum[i] = sum of spec[:i]
    df = f[1] - f[0]
    i_lo = np.clip(np.ceil((1.0 - CLEAN_BAND) * f_peak / df).astype(int), 0, len(f))
    i_hi = np.clip(np.floor((1.0 + CLEAN_BAND) * f_peak / df).astype(int) + 1, 0, len(f))
    i_all = int(np.ceil((2.0 / total_fs) / df))
    band = csum[i_hi, cols] - csum[np.maximum(i_lo, i_all), cols]
    total = csum[len(f), cols] - csum[i_all, cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        clean = np.where(total > 0, band / total, 0.0)
    return mean, period, np.clip(clean, 0.0, 1.0)


def local_mean(series, dt_fs, window_fs):
    """The average of each coordinate over the window_fs around every time (a centred moving
    average). series [T, K], dt_fs apart. Within half a window of either end of the path the
    window is cut off at that end, so it is no longer centred there. Used as the "mean" of a
    vibration whose resting value itself drifts slowly (a bond whose surroundings change)."""
    x = np.asarray(series, float)
    T = x.shape[0]
    h = max(1, int(round(0.5 * window_fs / dt_fs)))
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    i = np.arange(T)
    lo, hi = np.maximum(i - h, 0), np.minimum(i + h, T - 1)
    return (c[hi + 1] - c[lo]) / (hi + 1 - lo).reshape((T,) + (1,) * (x.ndim - 1))


def main_period(series_list, dt_fs, min_period_fs=4.0, max_period_fs=None, pad=2):
    """The main cycle time of a KIND of coordinate: the largest peak of the spectrum averaged
    over all its coordinates. series_list: arrays [T, K_i] with the same T (for example one per
    run). Returns the cycle time in fs."""
    T = series_list[0].shape[0]
    assert all(s.shape[0] == T for s in series_list)
    if max_period_fs is None:
        max_period_fs = T * dt_fs / 3.0
    n = pad * T
    f = np.fft.rfftfreq(n, d=dt_fs)
    power = np.zeros(len(f))
    for s in series_list:
        x = np.asarray(s, float)
        power += (np.abs(np.fft.rfft((x - x.mean(0)) * np.hanning(T)[:, None], n=n, axis=0)) ** 2).sum(1)
    sel = np.where((f >= 1.0 / max_period_fs) & (f <= 1.0 / min_period_fs))[0]
    k = sel[0] + int(np.argmax(power[sel[0]:sel[-1] + 1]))
    a, b, c = np.log(power[k - 1]), np.log(power[k]), np.log(power[min(k + 1, len(f) - 1)])
    den = a - 2.0 * b + c
    shift = 0.5 * (a - c) / den if den != 0 and np.isfinite(den) else 0.0
    shift = shift if abs(shift) <= 1.0 else 0.0
    return float(1.0 / ((k + shift) * (f[1] - f[0])))


# ---------------------------------------------------------------- where in the cycle, and how big the swing
def cycle_position(x, rate, mean, period_fs):
    """Position in the cycle, 0 to 1, of a coordinate with value x and rate `rate`, for a vibration
    about `mean` with cycle time period_fs. 0 = fully stretched, 0.5 = fully squeezed."""
    return (np.arctan2(-np.asarray(rate, float) * period_fs / TWO_PI, np.asarray(x, float) - mean) / TWO_PI) % 1.0


def swing_size(x, rate, mean, period_fs):
    """Swing size (same unit as x): the largest distance from the mean that a perfect spring with
    this value and rate would reach."""
    return np.sqrt((np.asarray(x, float) - mean) ** 2 + (np.asarray(rate, float) * period_fs / TWO_PI) ** 2)


def cycle_difference(a, b):
    """a - b for two positions in the cycle, as the shorter way round: between -0.5 and 0.5."""
    return (np.asarray(a, float) - np.asarray(b, float) + 0.5) % 1.0 - 0.5


def spring(x0, rate0, mean, period_fs, tau_fs):
    """A perfect spring about `mean` with cycle time period_fs, started with value x0 and rate
    rate0: its value and rate after tau_fs. Exact for any tau_fs."""
    w = TWO_PI / period_fs
    c, s = np.cos(w * tau_fs), np.sin(w * tau_fs)
    d = np.asarray(x0, float) - mean
    r = np.asarray(rate0, float)
    return mean + d * c + (r / w) * s, -d * w * s + r * c


def cycle_position_from_peaks(series, dt_fs, index):
    """A second, independent way to find the position in the cycle, used as a check: the time
    since the coordinate was last at a local maximum of its true path, as a share of the time
    between that maximum and the next. series [T]: one coordinate along a true path, dt_fs apart.
    Returns NaN if there is no maximum on both sides of `index`."""
    y = np.asarray(series, float)
    i = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    if len(i) == 0:
        return float("nan")
    den = y[i - 1] - 2.0 * y[i] + y[i + 1]
    t_peak = (i + np.where(den != 0, 0.5 * (y[i - 1] - y[i + 1]) / np.where(den != 0, den, 1.0), 0.0)) * dt_fs
    t = index * dt_fs
    before, after = t_peak[t_peak <= t], t_peak[t_peak > t]
    if len(before) == 0 or len(after) == 0:
        return float("nan")
    return float((t - before[-1]) / (after[0] - before[-1]))


# ---------------------------------------------------------------- averages along the cycle
def binned(position, y, n_bins=24):
    """Averages of y in n_bins equal parts of the cycle. position, y: 1-D arrays (values that are
    not numbers are left out). Returns a dict of lists: centre, mean, median, quarter (25%),
    three_quarters (75%), count, and standard_error of the mean."""
    position, y = np.asarray(position, float), np.asarray(y, float)
    ok = np.isfinite(position) & np.isfinite(y)
    position, y = position[ok], y[ok]
    which = np.minimum((position * n_bins).astype(int), n_bins - 1)
    out = {k: [] for k in ("centre", "mean", "median", "quarter", "three_quarters", "count", "standard_error")}
    for b in range(n_bins):
        v = y[which == b]
        out["centre"].append((b + 0.5) / n_bins)
        out["count"].append(int(len(v)))
        if len(v) == 0:
            for k in ("mean", "median", "quarter", "three_quarters", "standard_error"):
                out[k].append(None)
            continue
        out["mean"].append(float(v.mean()))
        out["median"].append(float(np.median(v)))
        out["quarter"].append(float(np.percentile(v, 25)))
        out["three_quarters"].append(float(np.percentile(v, 75)))
        out["standard_error"].append(float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None)
    return out


def wave_coefficients(position, y):
    """Least-squares fit of  y = a0 + a1 cos(2 pi x) + b1 sin(2 pi x) + a2 cos(4 pi x) + b2 sin(4 pi x)
    with x the position in the cycle. Returns the five numbers [a0, a1, b1, a2, b2] and the number of
    values used, or (None, n) with fewer than 8 values. Values that are not numbers are left out."""
    position, y = np.asarray(position, float), np.asarray(y, float)
    ok = np.isfinite(position) & np.isfinite(y)
    position, y = position[ok], y[ok]
    if len(y) < 8:
        return None, int(len(y))
    a = TWO_PI * position
    A = np.stack([np.ones_like(a), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef, int(len(y))


def first_two_waves(position, y):
    """How y depends on the position in the cycle, summarised by three numbers (wave_coefficients):
      average   the part of y that is the same everywhere in the cycle;
      once      the size of the part that goes up and down ONCE per cycle (opposite sign at
                opposite places in the cycle);
      twice     the size of the part that goes up and down TWICE per cycle (the same at opposite
                places in the cycle).
    Also returns `spread`, the standard deviation of y. `once` and `twice` are sizes, so they are
    never exactly zero even when there is no pattern: use waves_by_group for how well they are known."""
    coef, n = wave_coefficients(position, y)
    if coef is None:
        return {"average": None, "once": None, "twice": None, "spread": None, "count": n}
    y = np.asarray(y, float)
    ok = np.isfinite(np.asarray(position, float)) & np.isfinite(y)
    return {"average": float(coef[0]), "once": float(np.hypot(coef[1], coef[2])), "twice": float(np.hypot(coef[3], coef[4])),
            "spread": float(y[ok].std()), "count": n}


def _weighted_mean_and_error(values, counts):
    """Mean across groups with every group weighted by its number of values, and the standard error
    of that mean from the spread across groups (the usual formula for a ratio of sums over groups:
    G / (G - 1) x sum of (n_g x (value_g - mean))^2 / (sum of n_g)^2). With groups of equal size it
    is the plain mean and the plain standard error across groups. values [G, ...], counts [G]."""
    values, counts = np.asarray(values, float), np.asarray(counts, float)
    G = len(counts)
    w = counts.reshape((G,) + (1,) * (values.ndim - 1))
    mean = (w * values).sum(0) / counts.sum()
    var = G / (G - 1.0) * ((w * (values - mean)) ** 2).sum(0) / counts.sum() ** 2
    return mean, np.sqrt(var)


def waves_by_group(position, y, group):
    """The fit of wave_coefficients made separately in every group (a run of the liquid, a molecule).
    Samples inside one group are not independent of each other (the same bonds are seen many times);
    different groups are. So the spread of the fitted numbers across groups says how well they are
    known. Returns the mean across groups of average, once and twice (once and twice from the mean
    coefficients, so a pattern that points different ways in different groups cancels), and for each
    its uncertainty: the standard error across groups (for once and twice: of the two coefficients,
    combined, which overstates it by up to the square root of 2). Every group counts in proportion
    to its number of values, so a molecule with one such bond does not count as much as a molecule
    with ten (for the water runs, which are all nearly the same size, this changes almost nothing).
    A `once` or `twice` below about twice its uncertainty cannot be told from no pattern. When a few
    groups hold most of the values, the uncertainty rests on those few groups and is itself less
    well known (checked with 30 groups of 8, 200 and 3,000 values and no pattern: `once` was above
    twice its uncertainty in 3.5 of 100 trials, |average| in 9 of 100 where 5 would be exact)."""
    position, y, group = np.asarray(position, float), np.asarray(y, float), np.asarray(group)
    coefs, counts = [], []
    for g in np.unique(group):
        sel = group == g
        c, n = wave_coefficients(position[sel], y[sel])
        if c is not None:
            coefs.append(c); counts.append(n)
    out = {"groups": len(coefs), "values_in_the_smallest_and_largest_group": [int(min(counts)), int(max(counts))] if counts else None}
    if len(coefs) < 3:
        out.update({k: None for k in ("average", "average_uncertainty", "once", "once_uncertainty", "twice", "twice_uncertainty")})
        return out
    m, se = _weighted_mean_and_error(np.stack(coefs), counts)
    out.update({"average": float(m[0]), "average_uncertainty": float(se[0]),
                "once": float(np.hypot(m[1], m[2])), "once_uncertainty": float(np.hypot(se[1], se[2])),
                "twice": float(np.hypot(m[3], m[4])), "twice_uncertainty": float(np.hypot(se[3], se[4]))})
    return out


def binned_uncertainty(position, y, group, n_bins=24):
    """For the averages of `binned`: how well each is known, from the spread across groups. For every
    part of the cycle, the standard error across groups of the groups' own averages there, every group
    weighted by its number of values in that part (so it belongs to the pooled average that `binned`
    gives). None where fewer than 3 groups have values. It contains the differences between groups in
    their overall level, so it says how well the LEVEL of each point is known, not the shape of the
    line: for "is there a pattern along the cycle" use waves_by_group."""
    position, y, group = np.asarray(position, float), np.asarray(y, float), np.asarray(group)
    ok = np.isfinite(position) & np.isfinite(y)
    position, y, group = position[ok], y[ok], group[ok]
    which = np.minimum((position * n_bins).astype(int), n_bins - 1)
    labels = np.unique(group)
    means = np.full((len(labels), n_bins), np.nan); counts = np.zeros((len(labels), n_bins))
    for i, g in enumerate(labels):
        sel = group == g
        cnt = np.bincount(which[sel], minlength=n_bins)
        tot = np.bincount(which[sel], weights=y[sel], minlength=n_bins)
        means[i] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan); counts[i] = cnt
    out = []
    for b in range(n_bins):
        has = counts[:, b] > 0
        out.append(float(_weighted_mean_and_error(means[has, b], counts[has, b])[1]) if has.sum() >= 3 else None)
    return out


def swing_change_along(x_model, rate_model, x_true, rate_true, mean, period_fs):
    """The part of the model's error that points along the swing. Same unit as x. It is exactly
        swing of the model x cos(timing difference between model and truth) - swing of the truth,
    so it is never above the plain difference swing_size(model) - swing_size(truth), and the two
    numbers err in opposite directions:
      * random error with no preferred direction pushes the PLAIN difference upwards (a distance
        grows on average when noise is added to it) and leaves the average of this one at zero;
      * a model that keeps every swing but is out of time leaves the plain difference at zero and
        makes THIS one negative, by swing x (1 - cos(2 pi x timing error / cycle time)).
    So "is the swing smaller after one step" is read from the plain difference (below zero means
    smaller, whatever this number says), and this number is given beside it. For the PATTERN along
    the cycle (once or twice per cycle) this number is the better of the two, because random error
    that is larger in the value than in the rate gives the plain difference a twice-per-cycle part
    of its own. For a model whose swing is the truth's times a factor f, in time with the truth,
    both numbers are exactly (f - 1) x the true swing."""
    k = period_fs / TWO_PI
    d, r = np.asarray(x_true, float) - mean, np.asarray(rate_true, float) * k
    size = np.sqrt(d ** 2 + r ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((np.asarray(x_model, float) - x_true) * d + (np.asarray(rate_model, float) - rate_true) * k * r) / size
