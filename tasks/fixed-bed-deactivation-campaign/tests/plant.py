"""Plant model of the fixed-bed deactivation campaign (used only on the checking side).

Isothermal, pseudo-steady plug flow of the first-order gas reaction A -> B (equimolar, so the
volumetric flow does not change along the bed) through a catalyst bed whose local activity
a(zeta, t) decays by parallel fouling from A:

    dC/dzeta = -Da(T) a C,                 C(0, t) = C0(T) = y P / (R T)
    da/dt    = -kd(T) (C / C_REF) a**d,     a(zeta, 0) = 1
    Da(T)    = k(T) W P / (F R T)          (= rho_b k L / u, with u = F R T / (P A))
    k(T)     = k_ref  exp(-E/R  (1/T - 1/T_REF))     [m3 / (kg s)]
    kd(T)    = kd_ref exp(-Ed/R (1/T - 1/T_REF))     [1 / day]
    X(t)     = 1 - C(1, t) / C0 = 1 - exp(-Da(T) * integral_0^1 a dzeta)

zeta = z / L is the dimensionless bed position and t is time on stream in days. The bed
temperature T(t) is uniform and is either constant (laboratory runs) or a piecewise-linear
program (industrial bed).

Numerics: method of lines on a uniform grid of N_AXIAL intervals in zeta; the cumulative integral
of a that gives ln(C/C0), and the bed-average activity, use a fourth-order cubic rule; time
integration with DOP853 (rtol 1e-10). With N_AXIAL = 400 the conversion agrees with a
1600-interval solution to better than 1e-9 (see the task README).
"""
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

R = 8.314462618          # J / (mol K)
T_REF = 650.0            # K
C_REF = 10.0             # mol / m3
N_AXIAL = 400
RTOL = 1e-10
ATOL = 1e-13


class Bed:
    """Catalyst mass W [kg], total molar feed F [mol/s], pressure P [Pa], feed mole fraction y."""

    def __init__(self, W, F, P, y):
        self.W, self.F, self.P, self.y = float(W), float(F), float(P), float(y)

    @classmethod
    def from_geometry(cls, L, D, rho_b, F, P, y):
        return cls(rho_b * math.pi * D ** 2 / 4.0 * L, F, P, y)

    def damkohler(self, T, k_ref, E):
        k = k_ref * np.exp(-E / R * (1.0 / T - 1.0 / T_REF))
        return k * self.W * self.P / (self.F * R * T)

    def feed_conc(self, T):
        return self.y * self.P / (R * T)


def _kd(T, kd_ref, Ed):
    return kd_ref * np.exp(-Ed / R * (1.0 / T - 1.0 / T_REF))


class _Grid:
    def __init__(self, n):
        self.n = int(n)
        self.h = 1.0 / self.n
        self.zeta = np.linspace(0.0, 1.0, self.n + 1)

    def cumulative(self, a):
        """Integral of a from zeta = 0 to each node (axis 0), fourth order: each interval is
        integrated exactly for the cubic through the four nearest nodes."""
        h = self.h
        f = a
        parts = np.empty((self.n,) + a.shape[1:])
        parts[0] = h / 24.0 * (9.0 * f[0] + 19.0 * f[1] - 5.0 * f[2] + f[3])
        parts[1:-1] = h / 24.0 * (-f[:-3] + 13.0 * f[1:-2] + 13.0 * f[2:-1] - f[3:])
        parts[-1] = h / 24.0 * (f[-4] - 5.0 * f[-3] + 19.0 * f[-2] + 9.0 * f[-1])
        c = np.zeros_like(a)
        c[1:] = np.cumsum(parts, axis=0)
        return c

    def mean(self, a):
        """Bed average of a (axis 0), the same fourth-order rule over the whole bed."""
        return self.cumulative(a)[-1]


def _rhs(grid, Tfun, theta, bed):
    k_ref, E, kd_ref, Ed, d = theta

    def f(t, a):
        T = Tfun(t)
        ap = np.maximum(a, 0.0)
        Da = bed.damkohler(T, k_ref, E)
        C = bed.feed_conc(T) * np.exp(-Da * grid.cumulative(ap))
        return -_kd(T, kd_ref, Ed) * (C / C_REF) * ap ** d
    return f


def _conversion(grid, A, T, theta, bed):
    """Exit conversion for activity profile(s) A (nodes along axis 0) at temperature(s) T."""
    Da = bed.damkohler(np.asarray(T, float), theta[0], theta[1])
    return 1.0 - np.exp(-Da * grid.mean(np.maximum(A, 0.0)))


def simulate_constant(T, times, theta, bed, n_axial=N_AXIAL, rtol=RTOL, atol=ATOL):
    """Exit conversion of a fresh bed held at constant T, at each time in `times` [day]."""
    times = np.asarray(times, float)
    grid = _Grid(n_axial)
    order = np.argsort(times)
    ts = times[order]
    a0 = np.ones(grid.n + 1)
    if ts[-1] <= 0.0:
        A = np.repeat(a0[:, None], len(ts), axis=1)
    else:
        sol = solve_ivp(_rhs(grid, lambda t: T, theta, bed), (0.0, ts[-1]), a0, method="DOP853",
                        rtol=rtol, atol=atol, dense_output=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        A = sol.sol(ts)
        A[:, ts <= 0.0] = 1.0
    X = np.empty_like(times)
    X[order] = _conversion(grid, A, T, theta, bed)
    return X


class ProgramRun:
    """Solution of the bed under a piecewise-linear temperature program."""

    def __init__(self, time_pts, temp_pts, theta, bed, n_axial=N_AXIAL, rtol=RTOL, atol=ATOL):
        self.tp = [float(v) for v in time_pts]
        self.Tp = [float(v) for v in temp_pts]
        self.theta, self.bed = tuple(float(v) for v in theta), bed
        self.grid = _Grid(n_axial)
        self.segments = []
        a = np.ones(self.grid.n + 1)
        for i in range(len(self.tp) - 1):
            t0, t1, T0, T1 = self.tp[i], self.tp[i + 1], self.Tp[i], self.Tp[i + 1]
            if not t1 > t0:
                raise ValueError("program times must increase strictly")
            Tf = self._segment_temperature(t0, t1, T0, T1)
            sol = solve_ivp(_rhs(self.grid, Tf, self.theta, bed), (t0, t1), a, method="DOP853",
                            rtol=rtol, atol=atol, dense_output=True)
            if not sol.success:
                raise RuntimeError(sol.message)
            self.segments.append((t0, t1, Tf, sol.sol))
            a = sol.y[:, -1]

    @staticmethod
    def _segment_temperature(t0, t1, T0, T1):
        slope = (T1 - T0) / (t1 - t0)
        return lambda t: T0 + slope * (np.asarray(t, float) - t0)

    def _segment(self, t):
        for seg in self.segments:
            if t <= seg[1]:
                return seg
        return self.segments[-1]

    def profile(self, t):
        """Activity at the grid nodes zeta = 0 ... 1 at time t."""
        t0, t1, Tf, s = self._segment(t)
        return s(min(max(t, t0), t1))

    def activity(self, t, zeta):
        return float(np.interp(zeta, self.grid.zeta, self.profile(t)))

    def conversion(self, t):
        t0, t1, Tf, s = self._segment(t)
        t = min(max(t, t0), t1)
        return float(_conversion(self.grid, s(t), Tf(t), self.theta, self.bed))

    def min_conversion(self, spacing=0.05, min_points=201):
        """Minimum of X(t) over the whole program: dense sampling of every segment (at most
        `spacing` days apart), then a bounded Brent refinement around each of the (at most 20)
        deepest sampled local minima of the segment. Returns (X_min, t_at_min)."""
        best = (math.inf, None)
        for t0, t1, Tf, s in self.segments:
            n = max(min_points, int(math.ceil((t1 - t0) / spacing)) + 1)
            tt = np.linspace(t0, t1, n)
            X = np.concatenate([_conversion(self.grid, s(tt[i:i + 2000]), Tf(tt[i:i + 2000]),
                                            self.theta, self.bed) for i in range(0, n, 2000)])
            j = int(np.argmin(X))
            if X[j] < best[0]:
                best = (float(X[j]), float(tt[j]))
            interior = np.where((X[1:-1] < X[:-2]) & (X[1:-1] <= X[2:]))[0] + 1
            interior = interior[np.argsort(X[interior])][:20]   # the 20 deepest sampled minima
            for j in interior:
                f = (lambda t: float(_conversion(self.grid, s(t), Tf(t), self.theta, self.bed)))
                r = minimize_scalar(f, bounds=(tt[j - 1], tt[j + 1]), method="bounded",
                                    options={"xatol": 1e-9})
                if r.fun < best[0]:
                    best = (float(r.fun), float(r.x))
        return best


def lab_residuals(theta, runs, points, n_axial=N_AXIAL, rtol=RTOL, atol=ATOL):
    """Weighted residuals (X_measured - X_model) / sigma of the identification convention.

    runs:   dict run_id -> {"T_K", "P_bar", "y_A", "F_umol_s", "W_g"}
    points: list of (run_id, t_day, X, sigma) in file order."""
    out = np.empty(len(points))
    by_run = {}
    for i, (rid, t, X, s) in enumerate(points):
        by_run.setdefault(rid, []).append(i)
    for rid, idx in by_run.items():
        r = runs[rid]
        bed = Bed(r["W_g"] * 1e-3, r["F_umol_s"] * 1e-6, r["P_bar"] * 1e5, r["y_A"])
        times = np.array([points[i][1] for i in idx])
        Xm = simulate_constant(r["T_K"], times, theta, bed, n_axial, rtol, atol)
        for j, i in enumerate(idx):
            out[i] = (points[i][2] - Xm[j]) / points[i][3]
    return out
