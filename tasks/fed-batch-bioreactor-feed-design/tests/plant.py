"""Plant model of the aerobic fed-batch stirred tank (verifier copy).

States: X biomass [g/L], S sugar [g/L], P product [g/L], C dissolved oxygen [mg/L], V volume [L].
Every law here is the one stated in instruction.md. The same file is used author-side to compute
the identification-convention constants (truth/constants.json), the validation-run predictions
(truth/expected.json) and the best-known feed design.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

# Given (not identified) properties.
GIVEN = {
    "K_s": 0.20,      # g/L, growth saturation constant
    "K_m": 0.010,     # g/L, saturation constant of the non-growth (maintenance, product) terms
    "K_O": 0.10,      # mg/L, oxygen saturation constant
    "Y_ps": 0.55,     # g product / g sugar
    "m_s": 0.022,     # g sugar / (g biomass h)
    "Y_xo": 1.05,     # g biomass / g O2
    "m_o": 0.023,     # g O2 / (g biomass h)
    "C_sat": 7.00,    # mg/L, dissolved-oxygen saturation with air
}
IDENTIFIED = ("mu_max", "K_i", "Y_xs", "alpha", "beta")

RTOL = 1e-9
ATOL = np.array([1e-9, 1e-10, 1e-9, 1e-9, 1e-11])


def full_constants(identified):
    k = dict(GIVEN)
    for name in IDENTIFIED:
        k[name] = float(identified[name])
    return k


def rates(S, C, k):
    """Specific rates (mu, q_P, q_S, q_O) in 1/h, g/(g h), g/(g h), g O2/(g h)."""
    S = S if S > 0.0 else 0.0
    C = C if C > 0.0 else 0.0
    g = C / (k["K_O"] + C)
    mu = k["mu_max"] * S / (k["K_s"] + S + S * S / k["K_i"]) * g
    sig = S / (k["K_m"] + S) * g
    qp = k["alpha"] * mu + k["beta"] * sig
    qs = mu / k["Y_xs"] + qp / k["Y_ps"] + k["m_s"] * sig
    qo = mu / k["Y_xo"] + k["m_o"] * sig
    return mu, qp, qs, qo


def _rhs_reactor(t, y, F, kla, SF, k):
    X, S, P, C, V = y
    mu, qp, qs, qo = rates(S, C, k)
    D = F / V
    return [mu * X - D * X,
            -qs * X + D * (SF - S),
            qp * X - D * P,
            kla * (k["C_sat"] - C) - 1000.0 * qo * X - D * C,
            F]


def _rhs_dostat(t, y, Cfix, k):
    X, S, P = y
    mu, qp, qs, qo = rates(S, Cfix, k)
    return [mu * X, -qs * X, qp * X]


def simulate_dostat_batch(X0, S0, P0, Cfix, times, k):
    """Batch run with dissolved oxygen held at Cfix (no oxygen balance). Returns 3 x len(times)."""
    times = np.asarray(times, float)
    sol = solve_ivp(_rhs_dostat, (0.0, float(times[-1])), [X0, S0, P0], args=(Cfix, k),
                    method="LSODA", rtol=RTOL, atol=ATOL[:3], dense_output=True)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return sol.sol(times)


def _segment(y, t0, dur, F, kla, SF, k):
    sol = solve_ivp(_rhs_reactor, (t0, t0 + dur), y, args=(F, kla, SF, k), method="LSODA",
                    rtol=RTOL, atol=ATOL, dense_output=True)
    if sol.status != 0 or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(f"integration failed: {sol.message}")
    return sol


def _segment_do_min(sol, t0, dur):
    """Minimum of C over one segment: solver steps, a dense grid, then a bounded refinement."""
    n = max(41, int(math.ceil(200.0 * dur)) + 1)
    tg = np.unique(np.concatenate([np.linspace(t0, t0 + dur, n), sol.t]))
    cg = sol.sol(tg)[3]
    j = int(np.argmin(cg))
    best_c, best_t = float(cg[j]), float(tg[j])
    lo, hi = tg[max(j - 1, 0)], tg[min(j + 1, len(tg) - 1)]
    if hi > lo:
        r = minimize_scalar(lambda s: float(sol.sol(s)[3]), bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-9})
        if r.fun < best_c:
            best_c, best_t = float(r.fun), float(r.x)
    return best_c, best_t


def simulate_reactor(y0, segments, kla, SF, k, grid_per_h=None):
    """Fed-batch (or batch) run in the stirred tank with piecewise-constant feed.

    y0 = [X, S, P, C, V] at t = 0; segments = [(duration_h, F_L_per_h), ...].
    Returns dict with final state, DO minimum (value, time) over the whole run, and optionally a
    trajectory sampled at grid_per_h points per hour.
    """
    y = np.array(y0, float)
    t0 = 0.0
    do_min, t_do_min = float(y[3]), 0.0
    traj_t, traj_y = [], []
    for dur, F in segments:
        dur = float(dur)
        F = float(F)
        if dur <= 0.0:
            continue
        sol = _segment(y, t0, dur, F, kla, SF, k)
        c, tc = _segment_do_min(sol, t0, dur)
        if c < do_min:
            do_min, t_do_min = c, tc
        if grid_per_h:
            tt = np.linspace(t0, t0 + dur, max(2, int(round(grid_per_h * dur)) + 1))
            traj_t.append(tt)
            traj_y.append(sol.sol(tt))
        y = sol.y[:, -1].copy()
        t0 += dur
    out = {"t_end": t0, "X": float(y[0]), "S": float(y[1]), "P": float(y[2]), "C": float(y[3]),
           "V": float(y[4]), "DO_min": do_min, "t_DO_min": t_do_min}
    if grid_per_h:
        out["traj_t"] = np.concatenate(traj_t)
        out["traj_y"] = np.concatenate(traj_y, axis=1)
    return out


def reactor_states_at(y0, segments, kla, SF, k, times):
    """States (5 x len(times)) of a stirred-tank run at the requested times (sorted, >= 0)."""
    times = np.asarray(times, float)
    out = np.full((5, times.size), np.nan)
    y = np.array(y0, float)
    t0 = 0.0
    for dur, F in segments:
        dur = float(dur)
        if dur <= 0.0:
            continue
        sol = _segment(y, t0, dur, float(F), kla, SF, k)
        m = (times >= t0) & (times <= t0 + dur)
        if np.any(m):
            out[:, m] = sol.sol(times[m])
        y = sol.y[:, -1].copy()
        t0 += dur
    return out


def fed_volume(V0, segments):
    """Exact final volume V0 + sum(F_i * d_i) (the volume is non-decreasing)."""
    return math.fsum([float(V0)] + [float(d) * float(F) for d, F in segments])
