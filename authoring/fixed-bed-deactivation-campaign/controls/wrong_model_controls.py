#!/usr/bin/env python3
"""Wrong-model controls: the whole pipeline (WLS fit on the same data with the same convention,
predictions, 4-point program optimised in that model) with one physical simplification.

  uniform        concentration-independent fouling (da/dt = -kd a^d everywhere in the bed)
  lumped         lab and plant beds treated as uniformly deactivating at the FEED concentration
                 (axial C_A profile ignored in the fouling rate)
  lumped_lab     lab bed analysed as uniform at feed concentration (as "lumped"), but the plant
                 predicted and designed with the stated axial model
  fixed_gas      stated fouling law, but gas velocity and feed concentration at 650 K for every
                 temperature (ideal-gas temperature dependence ignored)

Usage: python wrong_model_controls.py <data_dir> <out_root> <name> [<name> ...]
"""
import sys
import time

import ctl_model as M

NAMES = {"uniform": ("uniform", "uniform"), "lumped": ("lumped", "lumped"),
         "lumped_lab": ("lumped", "pf"), "fixed_gas": ("pf_fixed_gas", "pf_fixed_gas")}


def main():
    data, out_root = sys.argv[1], sys.argv[2]
    runs, obs, spec, ind = M.load(data)
    for name in sys.argv[3:]:
        t0 = time.time()
        fit_mode, plant_mode = NAMES[name]
        th, S = M.fit(M.Model(fit_mode), runs, obs)
        pm = M.Model(plant_mode)
        X, act = M.predict(pm, th, spec, ind)
        tp, Tp = M.design_npoint(pm, th, spec, ind, n=4)
        M.write(f"{out_root}/{name}", th, X, act, tp, Tp)
        print(f"{name}: S={S:.1f} theta={th}\n  X={X}\n  a={act}\n  program t={tp} T={Tp}"
              f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
