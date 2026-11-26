"""Independent correct method (written separately from solution/solve.py).

Differences from the reference solution:
- State vector interleaved per cell [c_1, q_1, c_2, q_2, ...] in physical units (mol/m3, mol/kg).
- Convection by a third-order upwind-biased Koren-limited (TVD) face reconstruction; dispersion by
  central differences; Danckwerts inlet through the face value c_0f that satisfies
  u_s c_F = u_s c_0f - eps D_L (c_1 - c_0f) / (dz/2); outlet c(L) = c_N (zero-gradient ghost).
- Cell size 0.4 mm (lab) and 1.0 mm (plant); LSODA with a banded finite-difference Jacobian.
- Time average of the outlet by Simpson quadrature on a 10 s grid of the dense output.
- Levenberg-Marquardt on linear-scaled parameters instead of trust-region on logs.
- Design: coarse scan of bed length in 2 cm steps, then bisection, then a 1 % length margin.

Usage: python independent_method.py <data_dir> <out_dir>
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.optimize import least_squares

RG = 8.314462618


def load(d):
    setup = json.load(open(os.path.join(d, "setup.json")))
    iso = []
    for r in csv.DictReader(open(os.path.join(d, "isotherms.csv"))):
        iso.append([float(r[k]) for k in ("T_K", "c_mol_per_m3", "q_mol_per_kg", "sigma_q_mol_per_kg")])
    bt = {}
    for r in csv.DictReader(open(os.path.join(d, "breakthrough_lab.csv"))):
        bt.setdefault(r["run"], []).append([float(r["u_s_m_per_s"]), float(r["t_h"]),
                                            float(r["y_out"]), float(r["sigma_y"])])
    return setup, np.array(iso), {k: np.array(v) for k, v in bt.items()}


class Column:
    def __init__(self, setup):
        b = setup["adsorbent_bed"]
        self.eps, self.rho, self.dp = b["voidage"], b["bulk_density_kg_per_m3"], b["particle_diameter_m"]

    @staticmethod
    def koren(r):
        return np.maximum(0.0, np.minimum(np.minimum(2.0 * r, (1.0 + 2.0 * r) / 3.0), 2.0))

    def simulate(self, qmax, K, k, L, u_s, c_F, q0, t_end, dz_target):
        eps, rho = self.eps, self.rho
        N = int(math.ceil(L / dz_target))
        dz = L / N
        D = 0.5 * self.dp * u_s / eps
        tiny = 1e-30

        def rhs(t, y):
            c = y[0::2]
            q = y[1::2]
            c0f = (u_s * c_F + 2.0 * eps * D * c[0] / dz) / (u_s + 2.0 * eps * D / dz)
            # ghost cells: upstream c_{-1} by linear extension through the inlet face value
            g_in = 2.0 * c0f - c[0]
            ext = np.concatenate([[g_in], c, [c[-1]]])          # indices -1 .. N
            # face i+1/2 for i = 0..N-1 (upwind cell i, upstream i-1, downstream i+1)
            ci = ext[1:-1]
            cm = ext[:-2]
            cp = ext[2:]
            num = cp - ci
            den = ci - cm
            r = num / np.where(np.abs(den) > tiny, den, np.copysign(tiny, den + tiny))
            cf = ci + 0.5 * self.koren(r) * den
            cf[-1] = c[-1]                                          # outlet face value
            Fconv = u_s * cf
            Fdisp = np.zeros(N)
            Fdisp[:-1] = -eps * D * (c[1:] - c[:-1]) / dz           # outlet dispersive flux 0
            F_out = Fconv + Fdisp
            F_in = np.concatenate([[u_s * c_F], F_out[:-1]])
            cpos = np.maximum(c, 0.0)
            dq = k * (qmax * K * cpos / (1.0 + K * cpos) - q)
            dc = (F_in - F_out) / (eps * dz) - rho * dq / eps
            out = np.empty(2 * N)
            out[0::2] = dc
            out[1::2] = dq
            return out

        y0 = np.zeros(2 * N)
        y0[1::2] = q0
        sol = solve_ivp(rhs, (0.0, t_end), y0, method="LSODA", lband=4, uband=3, rtol=1e-8,
                        atol=1e-12, dense_output=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol, N, dz


def main(data_dir, out_dir):
    t_start = time.time()
    setup, iso, bt = load(data_dir)
    col = Column(setup)
    lab, pl, pc, cyc = setup["lab_column"], setup["plant"], setup["prediction_column"], setup["cycle"]
    T_REF = 298.15

    def unpack(p):   # linear scaling: q_max, K_ref/100, dH/1e4, k*1e4
        return p[0], 100.0 * p[1], 1.0e4 * p[2], 1.0e-4 * p[3]

    def Kt(T, Kref, dH):
        return Kref * np.exp(-dH / RG * (1.0 / T - 1.0 / T_REF))

    def resid(p):
        qmax, Kref, dH, k = unpack(p)
        Kiso = Kt(iso[:, 0], Kref, dH)
        r = [(iso[:, 2] - qmax * Kiso * iso[:, 1] / (1 + Kiso * iso[:, 1])) / iso[:, 3]]
        Klab = Kt(lab["temperature_K"], Kref, dH)
        cF = lab["feed_concentration_mol_per_m3"]
        for key in sorted(bt):
            u, th, y, s = bt[key].T
            sol, N, dz = col.simulate(qmax, Klab, k, lab["length_m"], u[0], cF, 0.0,
                                      th[-1] * 3600.0, 4.0e-4)
            yo = sol.sol(th * 3600.0)[2 * (N - 1)] / cF
            r.append((y - yo) / s)
        return np.concatenate(r)

    # Forward-difference step 3e-5 (relative): well above the ~1e-8 integration noise.
    fit = least_squares(resid, [3.3, 1.0, -4.0, 5.0], method="lm", xtol=1e-12, ftol=1e-12,
                        diff_step=3e-5)
    qmax, Kref, dH, k = unpack(fit.x)
    print("fit", qmax, Kref, dH, k, "chi2", float(fit.fun @ fit.fun), "nfev", fit.nfev,
          f"{time.time() - t_start:.0f}s")

    T, u_s, cF = pl["temperature_K"], pl["superficial_velocity_m_per_s"], pl["feed_concentration_mol_per_m3"]
    K = Kt(T, Kref, dH)
    qF = qmax * K * cF / (1 + K * cF)
    L = pc["length_m"]
    t_end = 2.0 * L * col.rho * qF / (u_s * cF)
    sol, N, dz = col.simulate(qmax, K, k, L, u_s, cF, pc["initial_loading_mol_per_kg"], t_end, 1.0e-3)
    tt = np.linspace(0.0, t_end, 20001)
    yy = sol.sol(tt)[2 * (N - 1)] / cF

    def first(level):
        i = int(np.argmax(yy >= level))
        lo, hi = tt[i - 1], tt[i]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if sol.sol(mid)[2 * (N - 1)] / cF >= level:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi) / 3600.0

    prof = sol.sol(pc["profile_time_h"] * 3600.0)[1::2] / qF
    zc = (np.arange(N) + 0.5) * dz
    order = np.argsort(prof)                       # monotone decreasing profile -> sort ascending

    def zf(f):
        return float(np.interp(f, prof[order], zc[order]))

    pred = {"t05_h": first(0.05), "t50_h": first(0.5), "z50_m": zf(0.5),
            "mtz_width_m": zf(0.1) - zf(0.9)}
    print("prediction", pred)

    t0, tau = cyc["regeneration_time_fixed_h"], cyc["regeneration_time_per_m_bed_h"]

    def ok(Lb):
        tA = (t0 + tau * Lb) * 3600.0
        s, n, _ = col.simulate(qmax, K, k, Lb, u_s, cF, cyc["residual_loading_mol_per_kg"], tA, 1.0e-3)
        tg = np.linspace(0.0, tA, int(tA / 10.0) + 1)
        y = s.sol(tg)[2 * (n - 1)] / cF
        return (y.max() <= cyc["max_outlet_fraction"]
                and simpson(y, x=tg) / tA <= cyc["max_time_average_outlet_fraction"])

    grid = np.arange(0.30, cyc["max_bed_length_m"] + 1e-9, 0.02)
    hi = next(Lb for Lb in grid if ok(Lb))
    lo = hi - 0.02
    while hi - lo > 1e-5:
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    L_d = 1.01 * hi
    des = {"bed_length_m": L_d, "adsorption_step_h": t0 + tau * L_d}
    print("design", des, "shortest feasible", hi, f"total {time.time() - t_start:.0f}s")
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"constants": {"q_max_mol_per_kg": qmax, "K_ref_m3_per_mol": Kref,
                             "dH_ads_J_per_mol": dH, "k_ldf_per_s": k},
               "plant_prediction": pred}, open(os.path.join(out_dir, "predictions.json"), "w"), indent=2)
    json.dump(des, open(os.path.join(out_dir, "design.json"), "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
