"""Reference solution for adsorption-column-cycle-design.

Steps
1. Read the isotherm points and the two lab breakthrough curves.
2. Solve the stated column model by the method of lines: cell-centred finite volumes (0.5 mm
   cells), central differences, Danckwerts faces, BDF with an analytic sparse Jacobian.
3. Identify (q_max, K_ref, dH_ads, k_ldf) by the stated weighted least-squares convention:
   isotherm-only fit for a starting point, then the joint fit of all residuals.
4. Predict the fresh plant column (t05, t50, loading front at 4.0 h).
5. Design the two-bed cycle: for each bed length the best step time is the shortest one the cycle
   allows (step = regeneration time), because the outlet only rises during the step. Bisect the
   shortest bed length that meets both outlet limits, then add a 0.5 % length margin.

Usage: python solve.py <data_dir> <predictions.json> <design.json>
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

R = 8.314462618
T_REF = 298.15
DZ = 5.0e-4


class Bed:
    def __init__(self, setup):
        b = setup["adsorbent_bed"]
        self.eps = b["voidage"]
        self.rho = b["bulk_density_kg_per_m3"]
        self.dp = b["particle_diameter_m"]


def K_of(T, K_ref, dH):
    return K_ref * math.exp(-dH / R * (1.0 / T - 1.0 / T_REF))


def run_column(bed, theta, L, u_s, T, c_F, q0, t_end):
    """Returns (solution, N, dz, q_max). States: x = c/c_F, w = q/q_max, integral of x_out (h)."""
    q_max, K_ref, dH, k = theta
    N = max(40, int(math.ceil(L / DZ - 1e-9)))
    dz = L / N
    Kc = K_of(T, K_ref, dH) * c_F
    a = u_s / (bed.eps * dz)
    d = 0.5 * bed.dp * (u_s / bed.eps) / dz ** 2
    cap = bed.rho * q_max / (bed.eps * c_F)
    # Face fluxes F_{i+1/2} = u_s (x_i + x_{i+1})/2 - eps D (x_{i+1} - x_i)/dz; inlet flux u_s;
    # outlet flux u_s x_L with x_L = x_N + (x_N - x_{N-1})/8 (zero slope at z = L).
    lo = np.full(N - 1, 0.5 * a + d)
    up = np.full(N - 1, d - 0.5 * a)
    di = np.full(N, -2.0 * d)
    di[0] = -0.5 * a - d
    di[-1] = 0.5 * a - d - 1.125 * a
    lo[-1] += 0.125 * a
    T_op = sparse.diags([lo, di, up], [-1, 0, 1], format="csr")
    src = np.zeros(N)
    src[0] = a
    I_N = sparse.identity(N, format="csr")
    row = sparse.csr_matrix(([-0.125 / 3600.0, 1.125 / 3600.0], ([0, 0], [N - 2, N - 1])),
                            shape=(1, N))

    def f(t, y):
        x, w = y[:N], y[N:2 * N]
        xp = np.maximum(x, 0.0)
        r = k * (Kc * xp / (1.0 + Kc * xp) - w)
        return np.concatenate([T_op @ x + src - cap * r, r, [(1.125 * x[-1] - 0.125 * x[-2]) / 3600.0]])

    def jac(t, y):
        x = y[:N]
        xp = np.maximum(x, 0.0)
        g = sparse.diags(np.where(x > 0, k * Kc / (1.0 + Kc * xp) ** 2, k * Kc))
        return sparse.bmat([[T_op - cap * g, cap * k * I_N, None], [g, -k * I_N, None],
                            [row, None, sparse.csr_matrix((1, 1))]], format="csc")

    y0 = np.concatenate([np.zeros(N), np.full(N, q0 / q_max), [0.0]])
    sol = solve_ivp(f, (0.0, t_end), y0, method="BDF", jac=jac, rtol=1e-8, atol=1e-11,
                    dense_output=True)
    assert sol.success, sol.message
    return sol, N, dz, q_max


def outlet(sol, N, t):
    Y = sol.sol(np.atleast_1d(t))
    return 1.125 * Y[N - 1] - 0.125 * Y[N - 2]


def read_data(d):
    with open(os.path.join(d, "setup.json")) as fh:
        setup = json.load(fh)
    iso = np.array([[float(r["T_K"]), float(r["c_mol_per_m3"]), float(r["q_mol_per_kg"]),
                     float(r["sigma_q_mol_per_kg"])]
                    for r in csv.DictReader(open(os.path.join(d, "isotherms.csv")))])
    runs = {}
    for r in csv.DictReader(open(os.path.join(d, "breakthrough_lab.csv"))):
        e = runs.setdefault(r["run"], {"u_s": float(r["u_s_m_per_s"]), "rows": []})
        e["rows"].append((float(r["t_h"]) * 3600.0, float(r["y_out"]), float(r["sigma_y"])))
    for e in runs.values():
        e["rows"] = np.array(e["rows"])
    return setup, iso, [runs[k] for k in sorted(runs)]


def theta_of(p):
    return (p[0], math.exp(p[1]), 1.0e4 * p[2], math.exp(p[3]))


def main(data_dir, pred_path, design_path):
    setup, iso, runs = read_data(data_dir)
    bed = Bed(setup)
    lab = setup["lab_column"]
    plant = setup["plant"]
    cyc = setup["cycle"]

    def q_star(c, T, th):
        K = th[1] * np.exp(-th[2] / R * (1.0 / T - 1.0 / T_REF))
        return th[0] * K * c / (1.0 + K * c)

    def r_iso(p):
        th = theta_of(p)
        return (iso[:, 2] - q_star(iso[:, 1], iso[:, 0], th)) / iso[:, 3]

    def r_all(p):
        th = theta_of(p)
        parts = [r_iso(p)]
        for run in runs:
            t, y, s = run["rows"].T
            sol, N, _, _ = run_column(bed, th, lab["length_m"], run["u_s"], lab["temperature_K"],
                                      lab["feed_concentration_mol_per_m3"], 0.0, float(t[-1]))
            parts.append((y - outlet(sol, N, t)) / s)
        return np.concatenate(parts)

    p0 = np.array([3.0, math.log(50.0), -4.0, math.log(1.0e-3)])
    s_iso = least_squares(lambda q: r_iso(np.r_[q, p0[3]]), p0[:3], method="lm")
    p1 = np.r_[s_iso.x, p0[3]]
    fit = least_squares(r_all, p1, method="trf", x_scale="jac", diff_step=1e-5, xtol=1e-12,
                        ftol=1e-12, gtol=1e-12)
    th = theta_of(fit.x)
    print("constants", th, "objective", float(np.sum(fit.fun ** 2)))

    # Plant prediction (fresh bed).
    T, u_s, c_F = plant["temperature_K"], plant["superficial_velocity_m_per_s"], \
        plant["feed_concentration_mol_per_m3"]
    pc = setup["prediction_column"]
    L = pc["length_m"]
    q_F = float(q_star(c_F, T, th))
    t_end = 2.0 * L * bed.rho * q_F / (u_s * c_F)
    sol, N, dz, q_max = run_column(bed, th, L, u_s, T, c_F, pc["initial_loading_mol_per_kg"], t_end)
    tt = np.linspace(0.0, t_end, 4001)
    yy = outlet(sol, N, tt)

    def crossing(level):
        i = int(np.nonzero(yy >= level)[0][0])
        return brentq(lambda s: outlet(sol, N, s)[0] - level, tt[i - 1], tt[i], xtol=1e-6) / 3600.0

    z = (np.arange(N) + 0.5) * dz
    s = sol.sol(pc["profile_time_h"] * 3600.0)[N:2 * N] * q_max / q_F

    def z_at(f):
        i = int(np.nonzero(s < f)[0][0])
        return z[i - 1] + (s[i - 1] - f) / (s[i - 1] - s[i]) * dz

    pred = {"t05_h": crossing(0.05), "t50_h": crossing(0.50), "z50_m": z_at(0.5),
            "mtz_width_m": z_at(0.1) - z_at(0.9)}
    print("prediction", pred)

    # Cycle design.
    q_res = cyc["residual_loading_mol_per_kg"]

    def t_reg(Lb):
        return cyc["regeneration_time_fixed_h"] + cyc["regeneration_time_per_m_bed_h"] * Lb

    def margin(Lb):
        t_A = t_reg(Lb) * 3600.0
        sol, N, _, _ = run_column(bed, th, Lb, u_s, T, c_F, q_res, t_A)
        t = np.union1d(np.linspace(0.0, t_A, int(t_A / 30.0) + 1), sol.t)
        peak = float(np.max(outlet(sol, N, t)))
        avg = float(sol.y[-1, -1] * 3600.0 / t_A)
        return max(peak / cyc["max_outlet_fraction"], avg / cyc["max_time_average_outlet_fraction"]) - 1.0

    L_min = brentq(margin, 0.3, cyc["max_bed_length_m"], xtol=1e-6)
    L_d = 1.005 * L_min
    design = {"bed_length_m": L_d, "adsorption_step_h": t_reg(L_d)}
    print("design", design, "margin at design", margin(L_d))

    os.makedirs(os.path.dirname(os.path.abspath(pred_path)), exist_ok=True)
    with open(pred_path, "w") as fh:
        json.dump({"constants": {"q_max_mol_per_kg": th[0], "K_ref_m3_per_mol": th[1],
                                 "dH_ads_J_per_mol": th[2], "k_ldf_per_s": th[3]},
                   "plant_prediction": pred}, fh, indent=2)
    with open(design_path, "w") as fh:
        json.dump(design, fh, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
