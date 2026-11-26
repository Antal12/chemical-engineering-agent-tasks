"""Plant model for the batch rectifier task (verifier copy).

Binary A (light) / B (heavy) at a uniform column pressure of 101.325 kPa.

* Vapour pressure (Antoine, base 10): log10(P/kPa) = a - b / (T/degC + c).
* Liquid activity coefficients: van Laar with two temperature-independent constants
      ln gA = A12 * (A21 xB / (A12 xA + A21 xB))**2
      ln gB = A21 * (A12 xA / (A12 xA + A21 xB))**2
  Ideal vapour (modified Raoult law): y_i P = x_i g_i Psat_i(T).
* Column: still pot (one equilibrium stage) + N_TRAYS trays with one Murphree vapour efficiency
  E for every tray + total condenser (saturated-liquid reflux). Trays are numbered 1 (top) to
  N_TRAYS (bottom). Constant molar overflow, negligible holdup, constant boil-up V.
* Quasi-steady column: for the current still composition xS and reflux ratio R the distillate
  composition xD is the root of the stage-to-stage calculation
      y_{N+1} = y*(xS)                                  (vapour from the pot)
      x_n     = ((R+1) y_{n+1} - xD) / R                 (operating line, n = N..1)
      y_n     = y_{n+1} + E (y*(x_n) - y_{n+1})           (Murphree vapour efficiency)
      y_1     = xD                                       (total condenser)
* Still (Rayleigh balance): with distillate collected Dc as the independent variable,
      S = S0 - Dc,   dxS/dDc = -(xD - xS) / (S0 - Dc),   dt/dDc = (R+1) / V.

theta = (A12, A21, E) everywhere.
"""
import math

from scipy.integrate import solve_ivp
from scipy.optimize import brentq

P_KPA = 101.325
ANTOINE_A = (6.0912, 1203.4, 222.6)   # a, b, c for solvent A
ANTOINE_B = (6.1764, 1342.5, 217.8)   # a, b, c for solvent B
N_TRAYS = 8
LN10 = math.log(10.0)
ODE_RTOL = 1e-10
ODE_ATOL = 1e-13


def psat(ant, T):
    """Antoine vapour pressure in kPa at T in degC."""
    a, b, c = ant
    return 10.0 ** (a - b / (T + c))


def _pure_tb(ant):
    a, b, c = ant
    return b / (a - math.log10(P_KPA)) - c


TB_A = _pure_tb(ANTOINE_A)
TB_B = _pure_tb(ANTOINE_B)


def ln_gammas(x, a12, a21):
    """van Laar ln(gamma_A), ln(gamma_B) at liquid mole fraction x of A."""
    xa, xb = x, 1.0 - x
    if xa <= 0.0:
        return a12, 0.0
    if xb <= 0.0:
        return 0.0, a21
    d = a12 * xa + a21 * xb
    if d <= 0.0:          # only reachable with both constants zero (ideal liquid)
        return 0.0, 0.0
    return a12 * (a21 * xb / d) ** 2, a21 * (a12 * xa / d) ** 2


def bubble_point(x, a12, a21):
    """Bubble temperature (degC) and equilibrium vapour mole fraction of A at 101.325 kPa."""
    x = min(1.0, max(0.0, x))
    lga, lgb = ln_gammas(x, a12, a21)
    ka, kb = x * math.exp(lga), (1.0 - x) * math.exp(lgb)
    (aa, ba, ca), (ab, bb, cb) = ANTOINE_A, ANTOINE_B
    lnp = math.log(P_KPA)

    def parts(T):
        sa = ka * 10.0 ** (aa - ba / (T + ca))
        sb = kb * 10.0 ** (ab - bb / (T + cb))
        return sa, sb

    T = x * TB_A + (1.0 - x) * TB_B
    ok = False
    for _ in range(100):
        sa, sb = parts(T)
        s = sa + sb
        ds = sa * LN10 * ba / (T + ca) ** 2 + sb * LN10 * bb / (T + cb) ** 2
        step = (math.log(s) - lnp) * s / ds
        T -= step
        if abs(step) < 1e-11:
            ok = True
            break
    if not ok:  # safeguard; the sum is strictly increasing in T
        T = brentq(lambda t: math.log(sum(parts(t))) - lnp, -60.0, 250.0, xtol=1e-12)
    sa, sb = parts(T)
    return T, sa / (sa + sb)


def y_eq(x, a12, a21):
    return bubble_point(x, a12, a21)[1]


def _top_mismatch(xd, xs, R, a12, a21, E):
    """y_1 - xD for a trial distillate composition (bottom-up stage-to-stage)."""
    y = y_eq(xs, a12, a21)
    for _ in range(N_TRAYS):
        x = ((R + 1.0) * y - xd) / R
        x = 1.0 if x > 1.0 else (0.0 if x < 0.0 else x)
        y = y + E * (y_eq(x, a12, a21) - y)
    return y - xd


def distillate_composition(xs, R, theta):
    """Instantaneous distillate mole fraction of A for still composition xs and reflux ratio R."""
    a12, a21, E = theta
    lo = y_eq(xs, a12, a21)
    if _top_mismatch(1.0, xs, R, a12, a21, E) >= 0.0:
        return 1.0
    if _top_mismatch(lo, xs, R, a12, a21, E) <= 0.0:
        return lo
    return brentq(_top_mismatch, lo, 1.0, args=(xs, R, a12, a21, E),
                  xtol=1e-14, rtol=1e-15, maxiter=300)


def run_batch(S0, x0, V, segments, theta, d_eval=()):
    """Simulate a batch with piecewise-constant reflux.

    segments: list of (R, duration_h). d_eval: distillate amounts (kmol) at which the still
    composition is reported. Returns a dict with the final state, and a list of per-segment
    records (R, Dc_start, Dc_end, t_start, t_end, dense solution)."""
    Dc, xs, t = 0.0, float(x0), 0.0
    segs = []
    for R, dur in segments:
        dD = V * dur / (R + 1.0)
        if Dc + dD >= S0:
            raise ValueError("the still would run dry")

        def rhs(D, z, R=R):
            return [-(distillate_composition(z[0], R, theta) - z[0]) / (S0 - D)]

        sol = solve_ivp(rhs, (Dc, Dc + dD), [xs], method="DOP853", rtol=ODE_RTOL,
                        atol=ODE_ATOL, dense_output=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        segs.append((R, Dc, Dc + dD, t, t + dur, sol.sol))
        xs = float(sol.y[0, -1])
        Dc += dD
        t += dur
    S = S0 - Dc
    n_a = S0 * x0 - S * xs
    out = {"Dc": Dc, "xS": xs, "S": S, "t": t, "nA": n_a,
           "avg_xD": n_a / Dc if Dc > 0 else float("nan"),
           "recovery": n_a / (S0 * x0), "segments": segs}
    xs_at = []
    for d in d_eval:
        for R, d0, d1, t0, t1, f in segs:
            if d0 - 1e-12 <= d <= d1 + 1e-12:
                xs_at.append(float(f(min(max(d, d0), d1))[0]))
                break
        else:
            raise ValueError(f"Dc = {d} is outside the simulated batch")
    out["xS_at"] = xs_at
    return out


def constant_reflux_profile(S0, x0, V, R, theta, d_eval, d_end):
    """Constant-reflux batch up to Dc = d_end; xD and xS at the requested Dc values."""
    res = run_batch(S0, x0, V, [(R, d_end * (R + 1.0) / V)], theta, d_eval=d_eval)
    xd = [distillate_composition(xs, R, theta) for xs in res["xS_at"]]
    return res, xd


def xd_crossing(res, R, theta, level):
    """First Dc (within a constant-reflux run) at which xD falls to `level`."""
    (_, d0, d1, _, _, f), = res["segments"]
    g = lambda d: distillate_composition(float(f(d)[0]), R, theta) - level
    if g(d0) <= 0.0 or g(d1) >= 0.0:
        raise ValueError("no crossing inside the run")
    return brentq(g, d0, d1, xtol=1e-12, rtol=1e-15, maxiter=300)


# --------------------------------------------------------------------- identification convention
def residuals(theta, vle, pilot):
    """Scaled residuals of the identification convention.

    vle: dict with lists x, T, y, and sigma_T, sigma_y.
    pilot: dict with S0, x0, V, R, lists Dc, xD, and sigma_xD."""
    a12, a21, _ = theta
    r = []
    for x, T, y in zip(vle["x"], vle["T"], vle["y"]):
        Tm, ym = bubble_point(x, a12, a21)
        r.append((Tm - T) / vle["sigma_T"])
        r.append((ym - y) / vle["sigma_y"])
    _, xd = constant_reflux_profile(pilot["S0"], pilot["x0"], pilot["V"], pilot["R"], theta,
                                    pilot["Dc"], max(pilot["Dc"]))
    for m, s in zip(xd, pilot["xD"]):
        r.append((m - s) / pilot["sigma_xD"])
    return r


def objective(theta, vle, pilot):
    return sum(v * v for v in residuals(theta, vle, pilot))
