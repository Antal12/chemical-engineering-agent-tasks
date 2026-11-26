"""Helpers shared by the wrong-method controls (author side).

The controls reuse the plant-model code for convenience; each one changes exactly one modelling
or method choice and writes predictions.json and feed_profile.json to controls/out/<name>/.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(HERE))
from common import NAMES, PKG, fit, load_data, plant  # noqa: E402,F401
from design_tools import Evaluator, load_design_spec, polish, y0_of  # noqa: E402,F401
from heuristics import greedy_do_tracking  # noqa: E402,F401

DATA = os.path.join(PKG, "environment", "data")


def outdir(name):
    d = os.path.join(HERE, "out", name)
    os.makedirs(d, exist_ok=True)
    return d


def validation(k):
    with open(os.path.join(DATA, "validation_run.json")) as fh:
        v = json.load(fh)
    y0 = [v["X0_g_per_L"], v["S0_g_per_L"], v["P0_g_per_L"], v["C0_mg_per_L"], v["V0_L"]]
    segs = [(s["duration_h"], s["feed_L_per_h"]) for s in v["segments"]]
    plant.RTOL = 1e-9
    r = plant.simulate_reactor(y0, segs, v["kLa_per_h"], v["S_F_g_per_L"], k)
    return {"X_final_g_per_L": r["X"], "S_final_g_per_L": r["S"], "P_final_g_per_L": r["P"],
            "V_final_L": plant.fed_volume(v["V0_L"], segs), "DO_min_mg_per_L": r["DO_min"],
            "t_DO_min_h": r["t_DO_min"]}


def clean(segs, tf):
    out = []
    for d, F in segs:
        d, F = float(d), float(F)
        if d < 1e-6:
            continue
        if out and abs(out[-1][1] - F) < 1e-12:
            out[-1] = (out[-1][0] + d, F)
        else:
            out.append((d, F))
    total = math.fsum(d for d, _ in out)
    out[-1] = (out[-1][0] + (tf - total), out[-1][1])
    return out


def optimise_design(k, spec, margin=0.003, splits=([3, 4, 5, 6, 7], [2, 3, 4, 6, 10]), maxiter=150):
    """Same design method as the reference solution (greedy DO tracking + SLSQP), for a given model."""
    best = None
    for rest in splits:
        ev = Evaluator(k, spec)
        durs = [5.0] + [r / sum(rest) * (spec["final_time_h"] - 5.0) for r in rest]
        z0 = greedy_do_tracking(ev, durs, margin=margin, t_batch=5.0)
        r = polish(ev, z0, margin=margin, maxiter=maxiter)
        # SLSQP on the adaptive-step objective can end below its start: keep the better one
        for z in (np.asarray(z0, float), r.x):
            res = ev(z)
            if ev.feasible(z, margin * 0.5) and (best is None or res["PV"] > best[0]):
                best = (res["PV"], clean(ev.segments(z), spec["final_time_h"]))
    return best


def write(name, theta, valpred, segs):
    d = outdir(name)
    c = {"mu_max_per_h": theta["mu_max"], "K_i_g_per_L": theta["K_i"], "Y_xs_g_per_g": theta["Y_xs"],
         "alpha_g_per_g": theta["alpha"], "beta_g_per_g_h": theta["beta"]}
    with open(os.path.join(d, "predictions.json"), "w") as fh:
        json.dump({"constants": {a: float(b) for a, b in c.items()},
                   "validation_run": {a: float(b) for a, b in valpred.items()}}, fh, indent=2)
    with open(os.path.join(d, "feed_profile.json"), "w") as fh:
        json.dump({"segments": [{"duration_h": float(a), "feed_L_per_h": float(b)} for a, b in segs]}, fh, indent=2)
    print(name, "written", d)


def convention_fit():
    runs, do = load_data()
    r = fit([0.4, 20.0, 0.4, 0.2, 0.02], runs, do)
    return dict(zip(NAMES, r.x))
