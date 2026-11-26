"""Run-length cost of a conversion safety margin (author-side calibration of the 1 % gap)."""
import json
import numpy as np
import design_opt
from common import TRUTH, NAMES, load_industrial

spec, bed = load_industrial()
lim = spec["design_limits"]
theta = tuple(json.load(open(TRUTH / "constants.json"))["convention_constants"][k] for k in NAMES)
best = json.load(open(TRUTH / "design.json"))["best_known"]
v0 = best["temperature_K"] + best["time_day"][1:]
for m in [1e-4, 5e-4, 1e-3, 2e-3, 3e-3]:
    res, (tp, Tp) = design_opt.optimise(theta, bed, lim, v0, margin=m)
    tq, Tq = design_opt.snap(tp, Tp, lim)
    xmin = design_opt.exact_check(tq, Tq, theta, bed, lim)[0]
    print(f"margin {m:.0e}: run length {tq[-1]:.3f} d ({100 * (1 - tq[-1] / best['run_length_day']):.2f} % below best), "
          f"min X {xmin:.6f}", flush=True)
