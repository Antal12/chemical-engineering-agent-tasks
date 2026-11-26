"""Generate the lab data for the batch rectifier task.

Hidden generator constants (never shipped): van Laar A12, A21 and the tray Murphree vapour
efficiency E. The scored truth is NOT these values; it is the minimiser of the stated
identification convention (see make_truth.py).

Usage: python make_data.py <task package dir>
Writes <pkg>/environment/data/vle_txy.csv and <pkg>/environment/data/pilot_run.csv.
"""
import os
import sys

import numpy as np

PKG = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.join(PKG, "tests"))
import plant  # noqa: E402

THETA_GEN = (0.34, 0.71, 0.61)      # A12, A21, E (hidden)
SIGMA_T, SIGMA_Y, SIGMA_XD = 0.15, 0.006, 0.004
SEED_VLE, SEED_PILOT = 20261126, 7310

X_VLE = [0.030, 0.070, 0.120, 0.180, 0.250, 0.320, 0.400, 0.480,
         0.560, 0.640, 0.720, 0.790, 0.850, 0.900, 0.940, 0.970]
PILOT = dict(S0=25.0, x0=0.40, V=10.0, R=2.0)
D_PILOT = [0.3, 1.1, 1.9, 2.7, 3.5, 4.3, 5.1, 5.9, 6.7, 7.5, 8.3, 9.1]


def main():
    out = os.path.join(PKG, "environment", "data")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED_VLE)
    rows = []
    for x in X_VLE:
        T, y = plant.bubble_point(x, THETA_GEN[0], THETA_GEN[1])
        rows.append((x, T + SIGMA_T * rng.standard_normal(), y + SIGMA_Y * rng.standard_normal()))
    with open(os.path.join(out, "vle_txy.csv"), "w") as fh:
        fh.write("x_A,T_degC,y_A\n")
        for x, T, y in rows:
            fh.write(f"{x:.3f},{T:.2f},{y:.4f}\n")
    rng = np.random.default_rng(SEED_PILOT)
    _, xd = plant.constant_reflux_profile(PILOT["S0"], PILOT["x0"], PILOT["V"], PILOT["R"],
                                          THETA_GEN, D_PILOT, max(D_PILOT))
    with open(os.path.join(out, "pilot_run.csv"), "w") as fh:
        fh.write("distillate_collected_kmol,time_h,xD_A\n")
        for d, v in zip(D_PILOT, xd):
            t = d * (PILOT["R"] + 1.0) / PILOT["V"]
            fh.write(f"{d:.2f},{t:.3f},{v + SIGMA_XD * rng.standard_normal():.4f}\n")
    print("noise-free pilot xD:", np.round(xd, 4))


if __name__ == "__main__":
    main()
