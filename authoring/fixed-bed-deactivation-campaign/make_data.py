"""Generate the laboratory data and the industrial-bed specification of the task.

The generator constants below are the "true" kinetics used to synthesise the noisy laboratory
data. They are NOT the scored truth: the scored constants are the minimiser of the stated
weighted-least-squares convention on these data (make_truth.py).

Run from anywhere:  python make_data.py
Writes:  <package>/environment/data/{lab_runs.csv, lab_conversion.csv, industrial_bed.json}
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1] / "tasks" / "fixed-bed-deactivation-campaign"
sys.path.insert(0, str(PKG / "tests"))
import plant  # noqa: E402

# ---- generator ("true") constants, never shipped --------------------------------------------
K_REF = 1.9e-4      # m3/(kg s) at 650 K
E_A = 92.0e3        # J/mol
KD_REF = 1.5e-3     # 1/day at 650 K and C_A = 10 mol/m3
E_D = 150.0e3       # J/mol
D_ORDER = 1.6
THETA_GEN = (K_REF, E_A, KD_REF, E_D, D_ORDER)

SEED = 20261126

# ---- laboratory bed ----------------------------------------------------------------------------
W_LAB_G = 1.50
P_LAB_BAR = 4.0
SIGMA_DEACT = 0.004
SIGMA_INIT = 0.003
# deactivation runs: (T_K, duration_day, sampling interval_day, total flow umol/s)
DEACT = [(650.0, 30.0, 0.5, 20.1), (670.0, 24.0, 0.5, 32.4),
         (690.0, 18.0, 1.0 / 3.0, 50.8), (710.0, 14.0, 1.0 / 3.0, 77.5)]
Y_LEVELS = (0.15, 0.60)
# initial-activity runs: fresh charges, one sample after 1.0 h on stream
INIT_T = (620.0, 640.0, 660.0, 680.0, 700.0, 720.0)
INIT_F = 40.0
INIT_Y = 0.15
INIT_T_DAY = 1.0 / 24.0

# ---- industrial bed and design limits ----------------------------------------------------------
INDUSTRIAL = {
    "bed": {"length_m": 5.5, "diameter_m": 2.8, "bulk_density_kg_m3": 720.0},
    "feed": {"total_molar_flow_mol_s": 260.0, "pressure_bar": 10.0, "y_A": 0.35},
    "operating_plan": {"time_day": [0.0, 90.0, 270.0, 300.0],
                       "temperature_K": [645.0, 645.0, 675.0, 675.0]},
    "prediction_times_day": [0.0, 90.0, 180.0, 270.0, 300.0],
    "design_limits": {"X_target": 0.92, "T_min_K": 630.0, "T_max_K": 700.0,
                      "max_ramp_K_per_day": 0.30, "max_points": 4, "max_end_time_day": 1000.0},
}


def main():
    rng = np.random.default_rng(SEED)
    runs, points = [], []
    n = 0
    for T, dur, dt, F in DEACT:
        for y in Y_LEVELS:
            n += 1
            rid = f"D{n}"
            runs.append((rid, "deactivation", T, P_LAB_BAR, y, F, W_LAB_G))
            nominal = np.arange(dt, dur + 1e-9, dt)
            jitter = rng.uniform(-0.03, 0.03, nominal.size)
            times = np.round(nominal + jitter, 3)
            bed = plant.Bed(W_LAB_G * 1e-3, F * 1e-6, P_LAB_BAR * 1e5, y)
            X = plant.simulate_constant(T, times, THETA_GEN, bed)
            Xn = X + rng.normal(0.0, SIGMA_DEACT, X.size)
            points += [(rid, t, x, SIGMA_DEACT) for t, x in zip(times, Xn)]
    for i, T in enumerate(INIT_T, start=1):
        rid = f"I{i}"
        runs.append((rid, "initial", T, P_LAB_BAR, INIT_Y, INIT_F, W_LAB_G))
        bed = plant.Bed(W_LAB_G * 1e-3, INIT_F * 1e-6, P_LAB_BAR * 1e5, INIT_Y)
        X = plant.simulate_constant(T, [INIT_T_DAY], THETA_GEN, bed)
        Xn = X + rng.normal(0.0, SIGMA_INIT, X.size)
        points.append((rid, round(INIT_T_DAY, 6), float(Xn[0]), SIGMA_INIT))

    out = PKG / "environment" / "data"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "lab_runs.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run_id", "kind", "T_K", "P_bar", "y_A_feed", "F_total_umol_s", "W_cat_g"])
        for r in runs:
            w.writerow([r[0], r[1], f"{r[2]:.1f}", f"{r[3]:.2f}", f"{r[4]:.3f}", f"{r[5]:.1f}",
                        f"{r[6]:.3f}"])
    with open(out / "lab_conversion.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run_id", "t_day", "X_A", "sigma_X"])
        for rid, t, x, s in points:
            w.writerow([rid, f"{t:.6f}".rstrip("0").rstrip("."), f"{x:.4f}", f"{s:.3f}"])
    with open(out / "industrial_bed.json", "w") as fh:
        json.dump(INDUSTRIAL, fh, indent=2)
        fh.write("\n")
    print(f"wrote {len(runs)} runs, {len(points)} points to {out}")


if __name__ == "__main__":
    main()
