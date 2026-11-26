"""Independent correct method, written separately from solution/solve.py and tests/plant.py.

Same stated model and convention, different numerics throughout:
* bubble point by a bracketing root search (brentq) in T instead of Newton;
* column solved TOP-DOWN: for a trial distillate composition xD the tray liquids follow from the
  Murphree relation solved tray by tray from the condenser, and the still composition feeding
  that column is found by inverting the equilibrium curve. This gives xS(xD) for each reflux
  ratio; cubic splines turn it into xD(xS);
* Rayleigh balance with the still composition as the independent variable,
  ln(S0/S) = integral of dx / (xD(x) - x), by Gauss-Legendre quadrature;
* identification by Nelder-Mead on the weighted sum of squares (two starts);
* design by differential evolution over (R1, R2, R3, still compositions at the three switches),
  with R4 solved so that the cut ends exactly on the purity/recovery targets, a Nelder-Mead
  polish, and a final re-solve of R4 on exact per-R curves (no interpolation in R).

Usage: python independent_method.py <out_dir> <data_dir>
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import brentq, differential_evolution, minimize

P = 101.325
ANT = {"A": (6.0912, 1203.4, 222.6), "B": (6.1764, 1342.5, 217.8)}
NT = 8
GL_X, GL_W = np.polynomial.legendre.leggauss(48)


def vp(s, T):
    a, b, c = ANT[s]
    return 10.0 ** (a - b / (T + c))


def gam(x, a12, a21):
    if x <= 0.0:
        return math.exp(a12), 1.0
    if x >= 1.0:
        return 1.0, math.exp(a21)
    den = a12 * x + a21 * (1.0 - x)
    if den == 0.0:
        return 1.0, 1.0
    return (math.exp(a12 * (a21 * (1.0 - x) / den) ** 2),
            math.exp(a21 * (a12 * x / den) ** 2))


def bubble(x, a12, a21):
    gA, gB = gam(x, a12, a21)
    f = lambda T: x * gA * vp("A", T) + (1.0 - x) * gB * vp("B", T) - P
    T = brentq(f, 30.0, 150.0, xtol=1e-13, rtol=1e-15, maxiter=200)
    return T, x * gA * vp("A", T) / P


class Column:
    def __init__(self, th):
        self.a12, self.a21, self.E = th

    def ystar(self, x):
        return bubble(min(1.0, max(0.0, x)), self.a12, self.a21)[1]

    def xs_from_xd(self, xd, R):
        """Still composition that makes the column deliver xd at reflux R (None if no
        physical profile exists, i.e. a tray liquid would have to be negative)."""
        E, y = self.E, xd
        for _ in range(NT):
            F = lambda x: (1.0 - E) * (R * x + xd) / (R + 1.0) + E * self.ystar(x) - y
            if F(0.0) > 0.0:
                return None
            x = brentq(F, 0.0, 1.0, xtol=1e-15, rtol=1e-15, maxiter=200)
            y = (R * x + xd) / (R + 1.0)
        if y <= 0.0:
            return None
        if y >= 1.0:
            return 1.0
        return brentq(lambda x: self.ystar(x) - y, 0.0, 1.0, xtol=1e-15, rtol=1e-15)

    def curve(self, R, xs_lo=0.004, xs_hi=0.56, h_xs=0.003, h_xd=0.006):
        """Cubic spline xD(xS) at reflux R over [xs_lo, xs_hi]. Nodes are placed adaptively in
        xD (bisection) until neighbouring nodes are closer than h_xs in xS and h_xd in xD."""
        def g(xd, target):
            v = self.xs_from_xd(xd, R)
            return -1.0 if v is None else v - target
        ends = [brentq(g, self.ystar(t), 1.0 - 1e-12, args=(t,), xtol=1e-14) for t in
                (xs_lo, xs_hi)]
        pts = {ends[0]: xs_lo, ends[1]: xs_hi}
        stack = [(ends[0], ends[1])]
        while stack:
            a, b = stack.pop()
            if pts[b] - pts[a] > h_xs or b - a > h_xd:
                m = 0.5 * (a + b)
                pts[m] = self.xs_from_xd(m, R)
                stack += [(a, m), (m, b)]
        xd = np.array(sorted(pts))
        xs = np.array([pts[v] for v in xd])
        assert np.all(np.diff(xs) > 0)
        return CubicSpline(xs, xd)


def rayleigh_I(xd_fn, x_hi, x_lo):
    """integral from x_lo to x_hi of dx / (xD(x) - x)."""
    xm, xr = 0.5 * (x_hi + x_lo), 0.5 * (x_hi - x_lo)
    x = xm + xr * GL_X
    return float(xr * np.sum(GL_W / (xd_fn(x) - x)))


def xs_at_D(xd_fn, S0, x0, D):
    target = math.log(S0 / (S0 - D))
    if D == 0.0:
        return x0
    return brentq(lambda xs: rayleigh_I(xd_fn, x0, xs) - target, 0.0045, x0 - 1e-12,
                  xtol=1e-14, rtol=1e-15)


# ----------------------------------------------------------------------------- data, fit
def load(d):
    with open(os.path.join(d, "vle_txy.csv")) as fh:
        vle = [tuple(float(r[k]) for k in ("x_A", "T_degC", "y_A")) for r in csv.DictReader(fh)]
    with open(os.path.join(d, "pilot_run.csv")) as fh:
        pil = [(float(r["distillate_collected_kmol"]), float(r["xD_A"]))
               for r in csv.DictReader(fh)]
    return vle, pil


def J(th, vle, pil):
    a12, a21, E = th
    if not (0.0 <= a12 <= 3.0 and 0.0 <= a21 <= 3.0 and 0.05 <= E <= 1.0):
        return 1e12
    s = 0.0
    for x, T, y in vle:
        Tm, ym = bubble(x, a12, a21)
        s += ((Tm - T) / 0.15) ** 2 + ((ym - y) / 0.006) ** 2
    col = Column(th)
    spl = col.curve(2.0)
    for D, xd in pil:
        xs = xs_at_D(spl, 25.0, 0.40, D)
        s += ((float(spl(xs)) - xd) / 0.004) ** 2
    return s


def identify(vle, pil):
    best = None
    for st in ((0.6, 0.4, 0.8), (0.2, 1.0, 0.5)):
        r = minimize(J, st, args=(vle, pil), method="Nelder-Mead",
                     options=dict(xatol=1e-10, fatol=1e-11, maxiter=4000, maxfev=4000,
                                  initial_simplex=np.array(st) + np.r_[[[0, 0, 0]],
                                                                       0.1 * np.eye(3)]))
        print(f"  NM start {st}: {r.x.tolist()} J={r.fun:.8f} nfev={r.nfev}", flush=True)
        if best is None or r.fun < best.fun:
            best = r
    return tuple(float(v) for v in best.x)


# ----------------------------------------------------------------------------- predict
def predict(th):
    col = Column(th)
    S0, x0, V, R = 80.0, 0.35, 30.0, 3.5
    spl = col.curve(R)
    out = {"A12": th[0], "A21": th[1], "E_MV": th[2]}
    for D in (0, 6, 12, 18, 24):
        out[f"xD_at_Dc_{D}"] = float(spl(xs_at_D(spl, S0, x0, float(D))))
    xs_end = xs_at_D(spl, S0, x0, 24.0)
    S = S0 - 24.0
    out["xS_end"] = xs_end
    out["xD_average"] = (S0 * x0 - S * xs_end) / 24.0
    xs_c = col.xs_from_xd(0.90, R)            # top-down gives the crossing directly
    D_c = S0 * (1.0 - math.exp(-rayleigh_I(spl, x0, xs_c)))
    out["t_xD_090_h"] = D_c * (R + 1.0) / V
    return out


# ----------------------------------------------------------------------------- design
S0D, X0D, VD = 100.0, 0.45, 40.0
PUR, REC, MARGIN = 0.95, 0.92, 5e-6


def targets():
    nA = (REC + MARGIN) * S0D * X0D
    Dt = nA / (PUR + MARGIN)
    return Dt, (S0D * X0D - nA) / (S0D - Dt)


def evaluate(Rs, xsw, xd_of_R, Dt, xf):
    """Segment k runs at Rs[k] from still composition xsw[k] down to xsw[k+1]."""
    S, t, segs = S0D, 0.0, []
    for R, a, b in zip(Rs, xsw[:-1], xsw[1:]):
        Sn = S * math.exp(-rayleigh_I(xd_of_R(R), a, b))
        dD = S - Sn
        t += (R + 1.0) * dD / VD
        segs.append((R, dD))
        S = Sn
    return t, segs, S


def design(th):
    col = Column(th)
    Dt, xf = targets()
    lnI = math.log(S0D / (S0D - Dt))
    t0 = time.time()
    Rg = np.geomspace(1.0, 30.0, 48)
    xg = np.linspace(0.03, 0.50, 300)
    tab = np.array([col.curve(R, 0.02, 0.52)(xg) for R in Rg])
    sur = RectBivariateSpline(np.log(Rg), xg, tab, kx=3, ky=3)
    print(f"  surrogate built in {time.time() - t0:.0f} s", flush=True)
    xd_sur = lambda R: (lambda x: sur.ev(np.full_like(x, math.log(R)), x))

    def unpack(v):
        R1, R2, R3, s1, s2, s3 = v
        x1 = X0D - (X0D - xf) * s1
        x2 = x1 - (x1 - xf) * s2
        x3 = x2 - (x2 - xf) * s3
        return [R1, R2, R3], [X0D, x1, x2, x3, xf]

    def solve_R4(Rs, xsw, xd_of_R):
        used = sum(rayleigh_I(xd_of_R(R), a, b) for R, a, b in zip(Rs, xsw[:3], xsw[1:4]))
        h = lambda R4: rayleigh_I(xd_of_R(R4), xsw[3], xsw[4]) - (lnI - used)
        if h(1.0) < 0.0 or h(30.0) > 0.0:
            return None
        return brentq(h, 1.0, 30.0, xtol=1e-12)

    def cost(v):
        Rs, xsw = unpack(v)
        R4 = solve_R4(Rs, xsw, xd_sur)
        if R4 is None:
            return 50.0
        t, segs, _ = evaluate(Rs + [R4], xsw, xd_sur, Dt, xf)
        short = sum(max(0.0, 0.2501 - (R + 1.0) * dD / VD) for R, dD in segs)
        return t + 100.0 * short

    t0 = time.time()
    de = differential_evolution(cost, [(1.0, 30.0)] * 3 + [(0.02, 0.98)] * 3, seed=12345,
                                popsize=20, tol=1e-10, maxiter=400, polish=False)
    nm = minimize(cost, de.x, method="Nelder-Mead",
                  options=dict(xatol=1e-10, fatol=1e-12, maxiter=6000, maxfev=6000))
    print(f"  DE t={de.fun:.6f}  NM t={nm.fun:.6f}  ({time.time() - t0:.0f} s)", flush=True)
    Rs, xsw = unpack(nm.x)
    # exact finish: per-R curves for R1..R3 and for each R4 trial (no interpolation in R)
    cache = {}

    def xd_exact_R(R):
        if R not in cache:
            spl = col.curve(R, 0.02, 0.52)
            cache[R] = lambda x, s=spl: s(x)
        return cache[R]

    R4 = solve_R4(Rs, xsw, xd_exact_R)
    t, segs, S = evaluate(Rs + [R4], xsw, xd_exact_R, Dt, xf)
    nA = S0D * X0D - S * xf
    D = S0D - S
    print(f"  exact: t={t:.6f} h purity={nA / D:.8f} recovery={nA / (S0D * X0D):.8f}",
          flush=True)
    out, tt = [], 0.0
    for R, dD in segs:
        tt += (R + 1.0) * dD / VD
        out.append({"reflux_ratio": float(R), "end_time_h": float(tt)})
    return {"segments": out}


def main():
    out_dir, data_dir = sys.argv[1], sys.argv[2]
    t0 = time.time()
    vle, pil = load(data_dir)
    th = identify(vle, pil)
    print("constants", th, f"({time.time() - t0:.0f} s)", flush=True)
    pred = predict(th)
    print(json.dumps(pred, indent=1), flush=True)
    pol = design(th)
    print(json.dumps(pol), flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "predictions.json"), "w") as fh:
        json.dump(pred, fh, indent=2)
    with open(os.path.join(out_dir, "reflux_policy.json"), "w") as fh:
        json.dump(pol, fh, indent=2)
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
