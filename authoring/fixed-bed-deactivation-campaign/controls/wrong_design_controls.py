#!/usr/bin/env python3
"""Wrong-design controls: correct constants and predictions (copied from the reference solution's
predictions.json), but a structurally poor temperature program, each designed in the stated
model with a conversion margin of 1e-4 so that it is feasible:

  tmax_hold      hold T_max = 700 K from day 0 until the conversion falls to the target
  constant_T     the best constant temperature (scan of 630-700 K, 0.5 K steps)
  single_ramp    the best 2-point program (one linear ramp)
  three_point    the best 3-point program

Usage: python wrong_design_controls.py <data_dir> <oracle_predictions.json> <out_root> <name> ...
"""
import json
import sys
import time

import numpy as np

import ctl_model as M

KEYS = ["k_ref_m3_per_kg_s", "E_J_per_mol", "kd_ref_per_day", "Ed_J_per_mol", "d"]


def main():
    data, pred_path, out_root = sys.argv[1], sys.argv[2], sys.argv[3]
    runs, obs, spec, ind = M.load(data)
    pred = json.load(open(pred_path))
    th = tuple(pred["constants"][k] for k in KEYS)
    lim = spec["design_limits"]
    pm = M.Model("pf")
    for name in sys.argv[4:]:
        t0 = time.time()
        if name == "tmax_hold":
            T = lim["T_max_K"]
            tp, Tp = [0.0, M.constant_T_run(pm, th, ind, T, lim["X_target"])], [T, T]
        elif name == "constant_T":
            scan = [(M.constant_T_run(pm, th, ind, T, lim["X_target"]), T)
                    for T in np.arange(lim["T_min_K"], lim["T_max_K"] + 0.25, 0.5)]
            t_end, T = max(scan)
            tp, Tp = [0.0, t_end], [float(T), float(T)]
        elif name == "single_ramp":
            tp, Tp = M.design_npoint(pm, th, spec, ind, n=2)
        elif name == "three_point":
            tp, Tp = M.design_npoint(pm, th, spec, ind, n=3)
        else:
            raise ValueError(name)
        M.write(f"{out_root}/{name}", th, pred["exit_conversion"], pred["activity_at_300_day"], tp, Tp)
        print(f"{name}: program t={tp} T={Tp} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
