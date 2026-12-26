"""
Read-out for the figure of experiments/pump_lifetime: the same quantities as result.json, run by run.
No new measurement: it only averages arrays that eval/pump_lifetime_water.py saved, and stops if the
means over runs do not reproduce result.json.

  python experiments/pump_lifetime/export_per_run.py OUT/exact_features.npz OUT/pump.npz OUT/result.json OUT/per_run.json

Per run and per property (the seven, then the two combinations):
  measured   mean over the rollout window minus the long-run mean of exact dynamics from the same start
  pump       mean of (state k+1 of the rollout) minus (16 fs of exact dynamics from state k), steps from pump_from on
  predicted  the memory table G of all runs (headline lag) applied to that run's pump
The rollout's properties at step k+1 are read from the pump file (its "model_next" of pair k), which
holds every step when the rollout was saved at every step.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import eval.pump_lifetime_water as P  # noqa: E402


def main(exact_path, pump_path, result_path, out_path):
    res = json.load(open(result_path))
    e = np.load(exact_path, allow_pickle=True)
    z = np.load(pump_path, allow_pickle=True)
    X, energy = e["feat"], e["total_energy_eV"]
    B, d = X.shape[0], X.shape[2]
    lo, hi = res["window_steps"]
    step, run = z["pair_step"], z["pair_run"]
    assert len(step) == B * (hi - 0), "the pump file does not hold every step of every run"
    W = P.combos(int(e["n_mol"]))
    ext = lambda v: np.concatenate([v, np.stack([v @ w for w in W.values()], -1)], -1)  # noqa: E731
    names = P.NAMES + list(W.keys())
    assert names == res["names"]
    assert [str(x) for x in z["runs"]] == [str(x) for x in e["runs"]], "the pump file and the exact file do not hold the same runs in the same order"
    diff = z["model_next"] - z["exact_next"]
    measured = np.empty((B, d)); pump = np.empty((B, d))
    for b in range(B):
        in_win = (run == b) & (step + 1 >= lo) & (step + 1 <= hi)
        assert in_win.sum() == hi - lo + 1
        measured[b] = z["model_next"][in_win].mean(0) - X[b, lo:].mean(0)
        pump[b] = diff[(run == b) & (step >= res["pump_from_step"])].mean(0)
    G = P.gain(P.corr_runs(P.centre_runs(X, energy), res["headline_lag"]).mean(0), res["headline_lag"])
    predicted = pump @ G.T
    measured, pump, predicted = ext(measured), ext(pump), ext(predicted)
    # the means over runs must be the numbers of result.json, property by property, and so must the spread
    # of the measured error between runs (a rollout paired with another run's exact mean would change it)
    head = res["predicted_bias_from_fluctuations"][str(res["headline_lag"])]["value"]
    se = measured.std(0, ddof=1) / np.sqrt(B)
    for label, got, ref in (("measured", measured.mean(0), res["measured_bias"]["value"]), ("pump", pump.mean(0), res["pump_per_step"]["value"]),
                            ("predicted", predicted.mean(0), head), ("spread of measured between runs", se, res["measured_bias_se_over_runs"])):
        ref = np.array([ref[n] for n in names])
        worst = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-12)))     # NaN anywhere makes this NaN
        print(f"{label}: largest difference from result.json, as a share of the value: {worst:.2e}")
        assert worst <= 1e-6, f"{label} does not reproduce result.json"
    json.dump({"names": names, "runs": [str(r) for r in e["runs"]], "total_energy_eV": energy.tolist(), "measured": measured.tolist(),
               "pump": pump.tolist(), "predicted": predicted.tolist(), "headline_lag": res["headline_lag"]}, open(out_path, "w"))
    print(f"written {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
