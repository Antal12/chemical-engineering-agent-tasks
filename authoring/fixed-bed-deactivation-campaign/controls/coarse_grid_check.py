#!/usr/bin/env python3
"""Sensitivity of the convention constants and predictions to a coarse axial grid (stated model,
trapezoid rule with n intervals). Shows how much numerical error the stated tolerances absorb.

Usage: python coarse_grid_check.py <data_dir> <truth_expected.json>
"""
import json
import sys

import ctl_model as M

KEYS = ["k_ref_m3_per_kg_s", "E_J_per_mol", "kd_ref_per_day", "Ed_J_per_mol", "d"]
data, exp_path = sys.argv[1], sys.argv[2]
exp = json.load(open(exp_path))
runs, obs, spec, ind = M.load(data)
for n in (5, 10, 20, 50):
    m = M.Model("pf", n=n)
    th, S = M.fit(m, runs, obs)
    X, a = M.predict(m, th, spec, ind)
    dc = {k: (th[i] - exp["constants"][k]) / (exp["constants"][k] if i in (0, 2) else 1.0)
          for i, k in enumerate(KEYS)}
    dX = {k: X[k] - exp["exit_conversion"][k] for k in X}
    da = {k: a[k] - exp["activity_at_300_day"][k] for k in a}
    print(f"n={n:3d}  S={S:.3f}  dconst(rel k, abs E/Ed/d)=" + ", ".join(f"{k.split('_')[0]}:{v:+.2e}" for k, v in dc.items()))
    print(f"        max|dX|={max(map(abs, dX.values())):.2e}  max|da|={max(map(abs, da.values())):.2e}", flush=True)
