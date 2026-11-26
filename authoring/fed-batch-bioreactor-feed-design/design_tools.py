"""Author-side design helpers (best-known feed profile search) built on tests/plant.py."""
import json
import os
import time

import numpy as np
from scipy.optimize import minimize

from common import plant, DATA

NSEG = 6


def load_design_spec():
    with open(os.path.join(DATA, "design_spec.json")) as fh:
        return json.load(fh)


def y0_of(spec):
    return [spec["X0_g_per_L"], spec["S0_g_per_L"], spec["P0_g_per_L"], spec["C0_mg_per_L"], spec["V0_L"]]


class Evaluator:
    """Caches plant simulations of a 6-segment design z = [d1..d6, F1..F6].

    The search runs the plant at rtol = 1e-8 (6x faster than the verifier's 1e-9; finite-difference
    noise about 0.3 % at a 1e-5 step in scaled variables); every candidate is re-checked at 1e-9
    by make_truth.py.
    """

    def __init__(self, k, spec, rtol=1e-8):
        plant.RTOL = rtol
        self.k, self.spec = k, spec
        self.cache = {}
        self.nsim = 0

    def segments(self, z):
        d = np.clip(np.asarray(z[:NSEG], float), 0.0, None)
        F = np.clip(np.asarray(z[NSEG:], float), self.spec["feed_min_L_per_h"], self.spec["feed_max_L_per_h"])
        return list(zip(d, F))

    def __call__(self, z):
        key = tuple(np.asarray(z, float).round(13))
        if key in self.cache:
            return self.cache[key]
        segs = self.segments(z)
        y = np.array(y0_of(self.spec), float)
        t0 = 0.0
        cmins = []
        try:
            for d, F in segs:
                if d <= 1e-10:
                    cmins.append(self.spec["C0_mg_per_L"])
                    continue
                sol = plant._segment(y, t0, d, F, self.spec["kLa_max_per_h"], self.spec["S_F_g_per_L"], self.k)
                cmins.append(plant._segment_do_min(sol, t0, d)[0])
                y = sol.y[:, -1].copy()
                t0 += d
            res = {"PV": y[2] * y[4], "cmin": np.array(cmins), "S": y[1], "X": y[0], "P": y[2],
                   "V": plant.fed_volume(self.spec["V0_L"], segs)}
        except RuntimeError:
            res = {"PV": 0.0, "cmin": np.full(NSEG, -10.0), "S": 100.0, "X": 0, "P": 0, "V": 99.0}
        self.nsim += 1
        self.cache[key] = res
        return res

    def constraints(self, z, margin=0.0):
        r = self(z)
        s = self.spec
        clim = s["DO_min_mg_per_L"] * (1.0 + margin)
        # relative margin on the oxygen and sugar limits; the volume is exact arithmetic, so it
        # only gets a 1e-6 L guard when a margin is requested
        vguard = 1e-6 if margin > 0 else 0.0
        return np.concatenate([(r["cmin"] - clim) * 10.0,
                               [(s["V_max_L"] - vguard - r["V"]) * 100.0,
                                (s["S_final_max_g_per_L"] * (1 - margin) - r["S"]) * 10.0]])

    def feasible(self, z, margin=0.0):
        return bool(np.all(self.constraints(z, margin) >= 0.0))


def polish(ev, z0, margin=0.0, maxiter=200, eps=1e-5):
    """SLSQP in scaled variables u = [d / t_f, F / F_max] (all in [0, 1])."""
    s = ev.spec
    tf, Fm = s["final_time_h"], s["feed_max_L_per_h"]
    scale = np.array([tf] * NSEG + [Fm] * NSEG)
    to_z = lambda u: np.asarray(u, float) * scale
    cons = [{"type": "ineq", "fun": lambda u: ev.constraints(to_z(u), margin)},
            {"type": "eq", "fun": lambda u: np.sum(u[:NSEG]) - 1.0}]
    u0 = np.clip(np.asarray(z0, float) / scale, 0.0, 1.0)
    r = minimize(lambda u: -ev(to_z(u))["PV"] / 10.0, u0, method="SLSQP", bounds=[(0.0, 1.0)] * (2 * NSEG),
                 constraints=cons, options={"maxiter": maxiter, "ftol": 1e-10, "eps": eps})
    r.x = to_z(r.x)
    return r


def report(ev, z):
    r = ev(z)
    segs = ev.segments(z)
    return {"segments": [{"duration_h": float(d), "feed_L_per_h": float(F)} for d, F in segs],
            "PV_g": float(r["PV"]), "X": float(r["X"]), "P": float(r["P"]), "S_end": float(r["S"]),
            "V_end": float(r["V"]), "cmin": [float(c) for c in r["cmin"]]}
