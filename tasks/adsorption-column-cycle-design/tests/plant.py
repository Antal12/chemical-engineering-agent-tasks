"""Plant model for the adsorption-column-cycle-design task.

Isothermal fixed bed of activated-carbon-like granules removing a dilute solvent vapour from air:

    eps dc/dt = -u_s dc/dz + eps D_L d2c/dz2 - rho_b dq/dt
    dq/dt     = k_ldf (q*(c, T) - q)
    q*(c, T)  = q_max K(T) c / (1 + K(T) c)
    K(T)      = K_ref exp[(-dH_ads / R) (1/T - 1/T_ref)]
    D_L       = d_p v / 2,  v = u_s / eps          (particle Peclet number 2)
    z = 0:  u_s c_F = u_s c - eps D_L dc/dz        (Danckwerts inlet)
    z = L:  dc/dz = 0                               (Danckwerts outlet)

Numerical method (the reference convention): cell-centred finite volumes on a uniform grid of
cell size CELL_SIZE_M (0.5 mm), central differences for convection and dispersion at interior
faces, the exact Danckwerts total flux u_s c_F at the inlet face, a zero-gradient quadratic
extrapolation c_L = c_N + (c_N - c_{N-1})/8 at the outlet face, and the stiff BDF integrator of
scipy with an analytic sparse Jacobian (rtol 1e-8). Halving the cell size changes breakthrough
times by less than 1e-5 h (see the task README for the grid study).

This file is used by the author to compute the convention constants and the expected values, and
by the verifier to re-simulate a submitted cycle design.
"""
import math

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

R_GAS = 8.314462618       # J/(mol K)
T_REF = 298.15            # K, reference temperature of the affinity K_ref
CELL_SIZE_M = 5.0e-4      # m, reference finite-volume cell size

# Adsorbent bed (same granules in the lab column and in the plant).
EPS = 0.40                # bed voidage (inter-particle), -
RHO_B = 450.0             # bed bulk density, kg adsorbent per m3 of bed
D_P = 3.0e-3              # particle diameter, m

# Lab breakthrough column (clean bed, isothermal).
LAB = {"L": 0.100, "T": 298.15, "c_F": 0.050, "u_s": {"B1": 0.10, "B2": 0.25}}

# Plant conditions (both the prediction column and the cycle design).
PLANT = {"T": 318.15, "u_s": 0.40, "c_F": 0.100}
PREDICTION = {"L": 0.80, "q0": 0.0, "t_profile_h": 4.0}
CYCLE = {
    "q_res": 0.15,             # mol/kg, uniform residual loading at the start of a step
    "t_reg_fixed_h": 2.0,      # h, regeneration time = 2.0 h + 3.0 h/m * L
    "t_reg_per_m_h": 3.0,
    "L_min": 0.10,             # m, allowed bed lengths are [L_min, L_max]
    "L_max": 1.20,             # m
    "y_peak_max": 0.050,       # max of c_out/c_F over the step
    "y_avg_max": 0.014,        # time average of c_out/c_F over the step
    "productivity_gap": 0.03,  # required: P >= (1 - gap) * P_best
}


def affinity(T, K_ref, dH):
    """Langmuir affinity K(T) in m3/mol (van 't Hoff, dH in J/mol, negative for adsorption)."""
    return K_ref * np.exp(-dH / R_GAS * (1.0 / T - 1.0 / T_REF))


def q_eq(c, T, theta):
    """Equilibrium loading q*(c, T) in mol/kg; theta = (q_max, K_ref, dH, k_ldf)."""
    q_max, K_ref, dH, _ = theta
    K = affinity(T, K_ref, dH)
    return q_max * K * c / (1.0 + K * c)


def n_cells_for(L):
    return max(40, int(math.ceil(L / CELL_SIZE_M - 1e-9)))


class ColumnRun:
    """One isothermal column run solved by the method of lines.

    State (scaled): x_i = c_i / c_F, w_i = q_i / q_max for i = 1..N, and
    J = integral of x_out dt / 3600 (hours).
    """

    def __init__(self, theta, L, u_s, T, c_F, q0, t_end_s, n_cells=None, rtol=1e-8, atol=1e-11,
                 t_eval=None):
        q_max, K_ref, dH, k = (float(v) for v in theta)
        if not (q_max > 0 and K_ref > 0 and k > 0 and L > 0 and u_s > 0 and c_F > 0):
            raise ValueError("non-physical parameters")
        N = n_cells or n_cells_for(L)
        self.N, self.L, self.T, self.c_F, self.q_max = N, L, T, c_F, q_max
        self.dz = L / N
        self.z = (np.arange(N) + 0.5) * self.dz
        Kc = float(affinity(T, K_ref, dH)) * c_F
        self.Kc = Kc
        v = u_s / EPS
        D_L = 0.5 * D_P * v
        a = u_s / (EPS * self.dz)
        d = D_L / self.dz ** 2
        cap = RHO_B * q_max / (EPS * c_F)

        # Linear transport operator on x (central differences, Danckwerts faces).
        main = np.full(N, -2.0 * d)
        lower = np.full(N - 1, 0.5 * a + d)     # coefficient of x_{i-1} in row i
        upper = np.full(N - 1, -0.5 * a + d)    # coefficient of x_{i+1} in row i
        main[0] = -0.5 * a - d                  # inlet face carries the fixed flux u_s c_F
        main[-1] = 0.5 * a - d - a * (1.0 + 1.0 / 8.0)   # outlet face: convective flux of c_L
        lower = lower.copy()
        lower[-1] += a / 8.0
        A = sparse.diags([lower, main, upper], [-1, 0, 1], shape=(N, N), format="csr")
        b = np.zeros(N)
        b[0] = a

        def x_out(x):
            return x[-1] + (x[-1] - x[-2]) / 8.0

        def rhs(t, y):
            x = y[:N]
            w = y[N:2 * N]
            xp = np.maximum(x, 0.0)
            r = k * (Kc * xp / (1.0 + Kc * xp) - w)
            dx = A @ x + b - cap * r
            return np.concatenate([dx, r, [x_out(x) / 3600.0]])

        eye = sparse.identity(N, format="csr")
        out_row = sparse.csr_matrix(
            (np.array([-1.0 / 8.0, 1.0 + 1.0 / 8.0]) / 3600.0, ([0, 0], [N - 2, N - 1])),
            shape=(1, N))

        def jac(t, y):
            x = y[:N]
            xp = np.maximum(x, 0.0)
            g = np.where(x > 0.0, k * Kc / (1.0 + Kc * xp) ** 2, k * Kc)
            Dg = sparse.diags(g)
            return sparse.bmat([[A - cap * Dg, cap * k * eye, None],
                                [Dg, -k * eye, None],
                                [out_row, None, sparse.csr_matrix((1, 1))]], format="csc")

        y0 = np.concatenate([np.zeros(N), np.full(N, q0 / q_max), [0.0]])
        self.sol = solve_ivp(rhs, (0.0, float(t_end_s)), y0, method="BDF", jac=jac, rtol=rtol,
                             atol=atol, dense_output=True, t_eval=t_eval)
        if not self.sol.success:
            raise RuntimeError(f"integration failed: {self.sol.message}")
        self.t_end = float(t_end_s)

    def y_out(self, t_s):
        """Outlet c(L, t)/c_F at times t_s (seconds)."""
        Y = self.sol.sol(np.atleast_1d(np.asarray(t_s, dtype=float)))
        N = self.N
        return Y[N - 1] + (Y[N - 1] - Y[N - 2]) / 8.0

    def time_average_y_out(self):
        """Time average of c_out/c_F over [0, t_end]."""
        return float(self.sol.y[-1, -1] * 3600.0 / self.t_end)

    def loading_profile(self, t_s):
        """Cell-centre positions (m) and loadings q (mol/kg) at time t_s."""
        Y = self.sol.sol(float(t_s))
        return self.z.copy(), Y[self.N:2 * self.N] * self.q_max

    def first_crossing_s(self, level, n_grid=4000):
        """First time (s) at which c_out/c_F reaches `level`; None if not reached."""
        tt = np.linspace(0.0, self.t_end, n_grid + 1)
        yy = self.y_out(tt)
        idx = np.nonzero(yy >= level)[0]
        if idx.size == 0:
            return None
        i = int(idx[0])
        if i == 0:
            return 0.0
        return brentq(lambda s: float(self.y_out(s)[0]) - level, tt[i - 1], tt[i], xtol=1e-6,
                      rtol=1e-12)


def front_positions(z, q, q_feed, fractions):
    """Positions where q(z)/q_feed first falls through each fraction (linear interpolation
    between cell centres, scanning from the inlet)."""
    s = q / q_feed
    out = []
    for f in fractions:
        idx = np.nonzero(s < f)[0]
        if idx.size == 0 or idx[0] == 0:
            out.append(float("nan"))
            continue
        i = int(idx[0])
        out.append(float(z[i - 1] + (s[i - 1] - f) / (s[i - 1] - s[i]) * (z[i] - z[i - 1])))
    return out


def plant_prediction(theta, n_cells=None):
    """Fresh plant column: t05, t50 (h) and the loading-front summary at t_profile_h."""
    L = PREDICTION["L"]
    T, u_s, c_F = PLANT["T"], PLANT["u_s"], PLANT["c_F"]
    q_max, K_ref, dH, k = theta
    q_feed = float(q_eq(c_F, T, theta))
    t_st = L * (RHO_B * q_feed + EPS * c_F) / (u_s * c_F)
    run = ColumnRun(theta, L, u_s, T, c_F, PREDICTION["q0"], 2.0 * t_st, n_cells=n_cells)
    t05 = run.first_crossing_s(0.05)
    t50 = run.first_crossing_s(0.50)
    z, q = run.loading_profile(PREDICTION["t_profile_h"] * 3600.0)
    z90, z50, z10 = front_positions(z, q, q_feed, [0.90, 0.50, 0.10])
    return {"t05_h": t05 / 3600.0, "t50_h": t50 / 3600.0, "z50_m": z50,
            "mtz_width_m": z10 - z90}


def regeneration_time_h(L):
    return CYCLE["t_reg_fixed_h"] + CYCLE["t_reg_per_m_h"] * L


def productivity(L):
    """Feed treated per kg of adsorbent (both beds) per hour, m3/(kg h)."""
    return PLANT["u_s"] * 3600.0 / (2.0 * RHO_B * L)


def evaluate_design(theta, L, t_step_h, n_cells=None):
    """Simulate one adsorption step of the two-bed cycle and return the limit quantities."""
    t_end = float(t_step_h) * 3600.0
    run = ColumnRun(theta, float(L), PLANT["u_s"], PLANT["T"], PLANT["c_F"], CYCLE["q_res"], t_end,
                    n_cells=n_cells)
    n = int(math.ceil(t_end / 30.0))
    times = np.union1d(np.linspace(0.0, t_end, n + 1), run.sol.t)
    y = run.y_out(times)
    return {"y_peak": float(np.max(y)), "y_avg": run.time_average_y_out(),
            "t_reg_h": regeneration_time_h(float(L)), "productivity": productivity(float(L))}


def convention_residuals(theta, iso, runs, n_cells=None):
    """Weighted residuals of the identification convention.

    iso:  arrays T, c, q, sigma (isotherm points)
    runs: list of dicts with u_s, t_s (array), y (array), sigma (array) for the lab column
    Returns the concatenated vector (q_obs - q_model)/sigma_q and (y_obs - y_model)/sigma_y.
    """
    r_iso = (iso["q"] - q_eq(iso["c"], iso["T"], theta)) / iso["sigma"]
    parts = [r_iso]
    for run in runs:
        col = ColumnRun(theta, LAB["L"], run["u_s"], LAB["T"], LAB["c_F"], 0.0,
                        float(np.max(run["t_s"])), n_cells=n_cells)
        parts.append((run["y"] - col.y_out(run["t_s"])) / run["sigma"])
    return np.concatenate(parts)
