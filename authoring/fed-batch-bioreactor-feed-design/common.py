"""Shared author-side helpers: load the task data and evaluate the identification convention."""
import csv
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", "..", "tasks", "fed-batch-bioreactor-feed-design"))
DATA = os.path.join(PKG, "environment", "data")
TRUTH = os.path.join(PKG, "tests", "truth")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(PKG, "tests"))
import plant  # noqa: E402

NAMES = list(plant.IDENTIFIED)


def load_data(data_dir=DATA):
    with open(os.path.join(data_dir, "batch_conditions.json")) as fh:
        cond = json.load(fh)
    runs = {}
    with open(os.path.join(data_dir, "batch_runs.csv")) as fh:
        for row in csv.DictReader(fh):
            r = runs.setdefault(row["run"], {k: [] for k in ("t", "X", "S", "P", "sX", "sS", "sP")})
            r["t"].append(float(row["t_h"]))
            r["X"].append(float(row["X_g_per_L"]))
            r["S"].append(float(row["S_g_per_L"]))
            r["P"].append(float(row["P_g_per_L"]))
            r["sX"].append(float(row["sigma_X_g_per_L"]))
            r["sS"].append(float(row["sigma_S_g_per_L"]))
            r["sP"].append(float(row["sigma_P_g_per_L"]))
    for name, r in runs.items():
        for key in r:
            r[key] = np.array(r[key])
        r.update(cond[name])
    with open(os.path.join(data_dir, "do_trace_conditions.json")) as fh:
        dcond = json.load(fh)
    t, c = [], []
    with open(os.path.join(data_dir, "do_trace.csv")) as fh:
        for row in csv.DictReader(fh):
            t.append(float(row["t_h"]))
            c.append(float(row["C_mg_per_L"]))
    do = dict(dcond, t=np.array(t), C=np.array(c))
    return runs, do


def residuals(theta, runs, do, names=NAMES, fixed=None, weighted=True, use_do=True, run_ids=None):
    ident = dict(zip(names, theta))
    if fixed:
        ident.update(fixed)
    k = plant.full_constants(ident)
    res = []
    for name in sorted(runs):
        if run_ids is not None and name not in run_ids:
            continue
        r = runs[name]
        tt = np.concatenate([[0.0], r["t"]])
        Y = plant.simulate_dostat_batch(r["X0_g_per_L"], r["S0_g_per_L"], r["P0_g_per_L"],
                                        r["C_held_mg_per_L"], tt, k)[:, 1:]
        for j, (m, s) in enumerate((("X", "sX"), ("S", "sS"), ("P", "sP"))):
            div = r[s] if weighted else 1.0
            res.append((r[m] - Y[j]) / div)
    if use_do:
        y0 = [do["X0_g_per_L"], do["S0_g_per_L"], do["P0_g_per_L"], do["C0_mg_per_L"], do["V_L"]]
        C = plant.reactor_states_at(y0, [(float(do["t"][-1]), 0.0)], do["kLa_per_h"], 0.0, k, do["t"])[3]
        div = do["sigma_C_mg_per_L"] if weighted else 1.0
        res.append((do["C"] - C) / div)
    return np.concatenate(res)


def fit(x0, runs, do, names=NAMES, fixed=None, lb=None, ub=None, **kw):
    lb = lb if lb is not None else [0.05, 1.0, 0.05, 0.0, 0.0][:len(names)]
    ub = ub if ub is not None else [3.0, 1e4, 1.0, 3.0, 0.5][:len(names)]
    scale = np.maximum(np.abs(np.asarray(x0, float)), 1e-3)
    r = least_squares(residuals, x0, args=(runs, do, names, fixed), kwargs=kw, bounds=(lb, ub),
                      x_scale=scale, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
    return r


def objective(theta, runs, do, **kw):
    f = residuals(theta, runs, do, **kw)
    return float(f @ f)


def load_spec(data_dir=DATA):
    with open(os.path.join(data_dir, "validation_run.json")) as fh:
        val = json.load(fh)
    with open(os.path.join(data_dir, "design_spec.json")) as fh:
        spec = json.load(fh)
    return val, spec
