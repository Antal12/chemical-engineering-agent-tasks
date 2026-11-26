"""Simple heuristic designs used to probe how discriminating the design problem is."""
import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

from common import TRUTH, plant
from design_tools import Evaluator, load_design_spec, y0_of


def greedy_do_tracking(ev, durs, margin=0.0, t_batch=None):
    """Feed each segment at the largest rate keeping its DO minimum at the limit (sequentially)."""
    spec = ev.spec
    clim = spec["DO_min_mg_per_L"] * (1 + margin)
    y = np.array(y0_of(spec), float)
    t0 = 0.0
    Fs = []
    for i, d in enumerate(durs):
        def cmin(F):
            sol = plant._segment(y, t0, d, F, spec["kLa_max_per_h"], spec["S_F_g_per_L"], ev.k)
            return plant._segment_do_min(sol, t0, d)[0] - clim
        if i == 0 and t_batch is not None:
            F = 0.0
        elif cmin(spec["feed_max_L_per_h"]) >= 0:
            F = spec["feed_max_L_per_h"]
        elif cmin(0.0) < 0:
            F = 0.0
        else:
            F = brentq(cmin, 0.0, spec["feed_max_L_per_h"], xtol=1e-10)
        # volume cap
        Vnow = plant.fed_volume(spec["V0_L"], list(zip(durs[:i], Fs)))
        F = min(F, max(0.0, (spec["V_max_L"] - Vnow) / d))
        Fs.append(F)
        sol = plant._segment(y, t0, d, F, spec["kLa_max_per_h"], spec["S_F_g_per_L"], ev.k)
        y = sol.y[:, -1].copy()
        t0 += d
    return list(durs) + Fs


if __name__ == "__main__":
    with open(os.path.join(TRUTH, "constants.json")) as fh:
        k = plant.full_constants(json.load(fh)["identified"])
    spec = load_design_spec()
    if len(sys.argv) > 1:
        spec["V_max_L"] = float(sys.argv[1])
    ev = Evaluator(k, spec)
    for tb in (4.9, 5.0):
        for durs in ([tb, 30 - tb], [tb] + [(30 - tb) / 5] * 5, [tb, 3, 4, 5, 6, 30 - tb - 18]):
            z = greedy_do_tracking(ev, durs, t_batch=tb)
            r = ev(z)
            print(np.round(z, 5).tolist(), "PV", round(r["PV"], 4), "V", round(r["V"], 4), "S", round(r["S"], 4),
                  "cmin", np.round(r["cmin"], 4).tolist())
