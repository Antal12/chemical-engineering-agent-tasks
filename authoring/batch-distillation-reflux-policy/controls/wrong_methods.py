"""Wrong-method controls. Each one changes a single modelling decision of the reference solution
and writes predictions.json and reflux_policy.json, which are then scored by the real verifier.

Usage: python wrong_methods.py <method> <out_dir> <task package dir> [safety margin]
(the optional safety margin on purity and recovery replaces the reference value 2e-6)

methods
  raoult       ideal liquid (activity coefficients = 1); the tray efficiency is fitted to the
               pilot run with the stated convention (the T and y residuals are kept).
  const_alpha  constant relative volatility fitted to the y-x data (weighted by sigma_y) jointly
               with the tray efficiency (pilot xD); van Laar constants reported from a fit to
               the T-x-y data alone.
  ideal_trays  van Laar fitted to the T-x-y data alone; trays treated as ideal stages (E = 1).
  const_reflux correct model and constants; the best single constant reflux ratio that meets
               purity and recovery.

variant (not wrong; run to show that the stated tolerances admit it)
  sequential   van Laar fitted to the T-x-y data alone, then E fitted to the pilot run alone,
               instead of the joint convention; design as in the reference solution.
"""
import importlib.util
import json
import os
import sys

import numpy as np
from scipy.optimize import brentq, least_squares

METHOD, OUT, PKG = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
spec = importlib.util.spec_from_file_location("solve", os.path.join(PKG, "solution", "solve.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
if len(sys.argv) > 4:
    S.MARGIN = float(sys.argv[4])
vle, pil = S.load(os.path.join(PKG, "environment", "data"))


def vle_only_residuals(ab):
    r = []
    for x, T, y in vle:
        Tm, ym = S.bubble(x, ab[0], ab[1])
        r += [(Tm - T) / S.SIG_T, (ym - y) / S.SIG_Y]
    return np.array(r)


def fit_vle_only():
    r = least_squares(vle_only_residuals, (0.5, 0.5), bounds=([0, 0], [3, 3]), xtol=1e-14,
                      ftol=1e-14, gtol=1e-14)
    return tuple(r.x)


def pilot_resid(th):
    R = S.PILOT["R"]
    sim = S.simulate(S.PILOT["S0"], S.PILOT["x0"], S.PILOT["V"], [(R, float(pil[:, 0].max()))],
                     lambda xs, R: S.xd_exact(xs, R, th))
    (_, _, _, f), = sim["recs"]
    return [(S.xd_exact(float(f(d)[0]), R, th) - xd) / S.SIG_XD for d, xd in pil]


def run():
    if METHOD == "raoult":
        r = least_squares(lambda e: S.residuals((0.0, 0.0, e[0]), vle, pil), [0.6],
                          bounds=([0.05], [1.0]), xtol=1e-14, ftol=1e-14, gtol=1e-14)
        th = (0.0, 0.0, float(r.x[0]))
        report = th
    elif METHOD == "const_alpha":
        def y_alpha(x, th):
            a = th[0]
            return a * x / (1.0 + (a - 1.0) * x)
        S.y_eq = y_alpha

        def resid(p):
            ry = [(y_alpha(x, p) - y) / S.SIG_Y for x, _, y in vle]
            return np.r_[ry, pilot_resid((p[0], 0.0, p[1]))]
        r = least_squares(resid, (2.5, 0.6), bounds=([1.01, 0.05], [10.0, 1.0]), xtol=1e-14,
                          ftol=1e-14, gtol=1e-14)
        th = (float(r.x[0]), 0.0, float(r.x[1]))
        a12, a21 = fit_vle_only()
        report = (a12, a21, th[2])
        print("constant alpha", th[0], "E", th[2])
    elif METHOD == "ideal_trays":
        a12, a21 = fit_vle_only()
        th = (a12, a21, 1.0)
        report = th
    elif METHOD == "const_reflux":
        th = S.fit(vle, pil)
        report = th
    elif METHOD == "sequential":
        a12, a21 = fit_vle_only()
        r = least_squares(lambda e: pilot_resid((a12, a21, e[0])), [0.6], bounds=([0.05], [1.0]),
                          xtol=1e-14, ftol=1e-14, gtol=1e-14)
        th = (a12, a21, float(r.x[0]))
        report = th
    else:
        raise SystemExit(f"unknown method {METHOD}")
    print(METHOD, "model constants", th)
    pred = S.predict(th)
    pred["A12"], pred["A21"], pred["E_MV"] = report
    if METHOD == "const_reflux":
        D_tot, xs_f = S.end_targets()
        d = S.DES
        g = lambda R: S.simulate(d["S0"], d["x0"], d["V"], [(R, D_tot)],
                                 lambda xs, R: S.xd_exact(xs, R, th))["xs"] - xs_f
        R = brentq(g, 2.0, 20.0, xtol=1e-12) + 1e-9
        pol = {"segments": [{"reflux_ratio": R, "end_time_h": (R + 1.0) * D_tot / d["V"]}]}
    else:
        pol = S.design(th)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "predictions.json"), "w") as fh:
        json.dump(pred, fh, indent=2)
    with open(os.path.join(OUT, "reflux_policy.json"), "w") as fh:
        json.dump(pol, fh, indent=2)
    print(json.dumps(pred, indent=1))
    print(json.dumps(pol))


if __name__ == "__main__":
    run()
