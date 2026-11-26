"""Wrong method: correct constants and predictions, but the design ignores the oxygen-transfer
limit (DO constraint dropped; volume and residual-sugar limits kept), optimised with the
reference design method otherwise."""
import numpy as np

from _control_lib import *  # noqa: F401,F403


def main():
    th = convention_fit()
    k = plant.full_constants(th)
    val = validation(k)
    spec = load_design_spec()
    spec_free = dict(spec, DO_min_mg_per_L=-1e9)
    ev = Evaluator(k, spec_free)
    best = None
    for z0 in ([5, 5, 5, 5, 5, 5, 0, 0.01, 0.015, 0.02, 0.02, 0.02],
               [4, 4, 4, 6, 6, 6, 0, 0.02, 0.02, 0.02, 0.02, 0.02]):
        r = polish(ev, z0, maxiter=150)
        res = ev(r.x)
        if ev.feasible(r.x) and (best is None or res["PV"] > best[0]):
            best = (res["PV"], clean(ev.segments(r.x), spec["final_time_h"]))
    print("design without DO limit, P*V (own model):", best[0])
    write("no_oxygen_limit", th, val, best[1])


if __name__ == "__main__":
    main()
