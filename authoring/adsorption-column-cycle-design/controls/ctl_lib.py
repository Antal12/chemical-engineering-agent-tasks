"""Shared helpers for the wrong-method controls (author-side). Reads only the shipped data.

A configurable method-of-lines column solver: scheme 'central' (second order, Danckwerts faces)
or 'upwind' (first-order upwind convection), a fixed number of cells, optional override of the
plant isotherm temperature and of the residual loading. Each control script picks one wrong
choice and writes predictions.json and design.json like an agent would.
"""
import csv
import json
import math
import os

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

R = 8.314462618
T_REF = 298.15
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks",
                    "adsorption-column-cycle-design", "environment", "data")


def read_data(d=DATA):
    setup = json.load(open(os.path.join(d, "setup.json")))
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


def K_of(T, th):
    return th[1] * np.exp(-th[2] / R * (1.0 / T - 1.0 / T_REF))


def q_star(c, T, th):
    K = K_of(T, th)
    return th[0] * K * c / (1.0 + K * c)


class Solver:
    def __init__(self, setup, scheme="central", n_cells=None, cell_size=5e-4):
        b = setup["adsorbent_bed"]
        self.eps, self.rho, self.dp = b["voidage"], b["bulk_density_kg_per_m3"], b["particle_diameter_m"]
        self.scheme, self.n_cells, self.cell_size = scheme, n_cells, cell_size

    def run(self, th, L, u_s, T, c_F, q0, t_end):
        N = self.n_cells or max(40, int(math.ceil(L / self.cell_size - 1e-9)))
        dz = L / N
        Kc = float(K_of(T, th)) * c_F
        a = u_s / (self.eps * dz)
        d = 0.5 * self.dp * (u_s / self.eps) / dz ** 2
        cap = self.rho * th[0] / (self.eps * c_F)
        k = th[3]
        if self.scheme == "central":
            lo = np.full(N - 1, 0.5 * a + d); up = np.full(N - 1, d - 0.5 * a)
            di = np.full(N, -2.0 * d); di[0] = -0.5 * a - d
            di[-1] = 0.5 * a - d - 1.125 * a; lo[-1] += 0.125 * a
            wout = (-0.125, 1.125)
        else:
            lo = np.full(N - 1, a + d); up = np.full(N - 1, d)
            di = np.full(N, -a - 2.0 * d); di[0] = -a - d; di[-1] = -a - d
            wout = (0.0, 1.0)
        A = sparse.diags([lo, di, up], [-1, 0, 1], format="csr")
        src = np.zeros(N); src[0] = a
        I_N = sparse.identity(N, format="csr")
        row = sparse.csr_matrix((np.array(wout) / 3600.0, ([0, 0], [N - 2, N - 1])), shape=(1, N))

        def f(t, y):
            x, w = y[:N], y[N:2 * N]
            xp = np.maximum(x, 0.0)
            r = k * (Kc * xp / (1.0 + Kc * xp) - w)
            return np.concatenate([A @ x + src - cap * r, r, [(wout[0] * x[-2] + wout[1] * x[-1]) / 3600.0]])

        def jac(t, y):
            x = y[:N]; xp = np.maximum(x, 0.0)
            g = sparse.diags(np.where(x > 0, k * Kc / (1.0 + Kc * xp) ** 2, k * Kc))
            return sparse.bmat([[A - cap * g, cap * k * I_N, None], [g, -k * I_N, None],
                                [row, None, sparse.csr_matrix((1, 1))]], format="csc")

        y0 = np.concatenate([np.zeros(N), np.full(N, q0 / th[0]), [0.0]])
        sol = solve_ivp(f, (0.0, t_end), y0, method="BDF", jac=jac, rtol=1e-8, atol=1e-11,
                        dense_output=True)
        assert sol.success
        out = lambda t: wout[0] * sol.sol(np.atleast_1d(t))[N - 2] + wout[1] * sol.sol(np.atleast_1d(t))[N - 1]  # noqa
        return {"sol": sol, "N": N, "dz": dz, "out": out, "t_end": t_end}


def theta_of(p):
    return (p[0], math.exp(p[1]), 1.0e4 * p[2], math.exp(p[3]))


def fit_isotherm(iso):
    def r(p):
        th = theta_of(np.r_[p, 0.0])
        return (iso[:, 2] - q_star(iso[:, 1], iso[:, 0], th)) / iso[:, 3]
    s = least_squares(r, [3.0, math.log(50.0), -4.0], method="lm")
    return s.x


def fit_convention(setup, iso, runs, solver):
    lab = setup["lab_column"]

    def r_all(p):
        th = theta_of(p)
        parts = [(iso[:, 2] - q_star(iso[:, 1], iso[:, 0], th)) / iso[:, 3]]
        for run in runs:
            t, y, s = run["rows"].T
            res = solver.run(th, lab["length_m"], run["u_s"], lab["temperature_K"],
                             lab["feed_concentration_mol_per_m3"], 0.0, float(t[-1]))
            parts.append((y - res["out"](t)) / s)
        return np.concatenate(parts)

    p1 = np.r_[fit_isotherm(iso), math.log(1.0e-3)]
    fit = least_squares(r_all, p1, method="trf", x_scale="jac", diff_step=1e-5, xtol=1e-12,
                        ftol=1e-12, gtol=1e-12)
    return theta_of(fit.x)


def predict(setup, th, solver, T_iso=None):
    """Fresh plant column. T_iso overrides the temperature used for the isotherm."""
    pl, pc = setup["plant"], setup["prediction_column"]
    T = pl["temperature_K"] if T_iso is None else T_iso
    u_s, c_F, L = pl["superficial_velocity_m_per_s"], pl["feed_concentration_mol_per_m3"], pc["length_m"]
    q_F = float(q_star(c_F, T, th))
    t_end = 2.0 * L * solver.rho * q_F / (u_s * c_F)
    res = solver.run(th, L, u_s, T, c_F, pc["initial_loading_mol_per_kg"], t_end)
    tt = np.linspace(0.0, t_end, 4001); yy = res["out"](tt)

    def cross(level):
        i = int(np.nonzero(yy >= level)[0][0])
        return brentq(lambda s: res["out"](s)[0] - level, tt[i - 1], tt[i], xtol=1e-6) / 3600.0

    N, dz = res["N"], res["dz"]
    z = (np.arange(N) + 0.5) * dz
    s = res["sol"].sol(pc["profile_time_h"] * 3600.0)[N:2 * N] * th[0] / q_F

    def z_at(f):
        i = int(np.nonzero(s < f)[0][0])
        return z[i - 1] + (s[i - 1] - f) / (s[i - 1] - s[i]) * dz

    return {"t05_h": cross(0.05), "t50_h": cross(0.5), "z50_m": z_at(0.5),
            "mtz_width_m": z_at(0.1) - z_at(0.9)}


def design(setup, th, solver, T_iso=None, q_res=None, margin=0.005):
    pl, cyc = setup["plant"], setup["cycle"]
    T = pl["temperature_K"] if T_iso is None else T_iso
    u_s, c_F = pl["superficial_velocity_m_per_s"], pl["feed_concentration_mol_per_m3"]
    q0 = cyc["residual_loading_mol_per_kg"] if q_res is None else q_res
    t_reg = lambda L: cyc["regeneration_time_fixed_h"] + cyc["regeneration_time_per_m_bed_h"] * L  # noqa

    def g(L):
        t_A = t_reg(L) * 3600.0
        res = solver.run(th, L, u_s, T, c_F, q0, t_A)
        t = np.union1d(np.linspace(0.0, t_A, int(t_A / 30.0) + 1), res["sol"].t)
        peak = float(np.max(res["out"](t)))
        avg = float(res["sol"].y[-1, -1] * 3600.0 / t_A)
        return max(peak / cyc["max_outlet_fraction"], avg / cyc["max_time_average_outlet_fraction"]) - 1.0

    L_min = brentq(g, 0.25, cyc["max_bed_length_m"], xtol=1e-6)
    L_d = (1.0 + margin) * L_min
    return {"bed_length_m": L_d, "adsorption_step_h": t_reg(L_d)}


def write(out_dir, th, pred, des):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "predictions.json"), "w") as fh:
        json.dump({"constants": {"q_max_mol_per_kg": float(th[0]), "K_ref_m3_per_mol": float(th[1]),
                                 "dH_ads_J_per_mol": float(th[2]), "k_ldf_per_s": float(th[3])},
                   "plant_prediction": {k: float(v) for k, v in pred.items()}}, fh, indent=2)
    with open(os.path.join(out_dir, "design.json"), "w") as fh:
        json.dump({k: float(v) for k, v in des.items()}, fh, indent=2)
    print(out_dir, th, pred, des)
