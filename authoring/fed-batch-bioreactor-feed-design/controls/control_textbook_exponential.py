"""Wrong method: correct constants and predictions; textbook exponential feed at the maximum
specific growth rate, F(t) = mu_max X_b V_b / (Y_xs S_F) * exp(mu_max (t - t_b)), started when the
initial sugar is nearly used up (t_b = 5 h), applied as 5 equal piecewise-constant segments (segment
means of the exponential) and capped so that the volume reaches V_max."""
import math

import numpy as np

from _control_lib import *  # noqa: F401,F403


def main():
    th = convention_fit()
    k = plant.full_constants(th)
    val = validation(k)
    spec = load_design_spec()
    tb, tf = 5.0, spec["final_time_h"]
    r = plant.simulate_reactor(y0_of(spec), [(tb, 0.0)], spec["kLa_max_per_h"], spec["S_F_g_per_L"], k)
    mu = th["mu_max"]
    F0 = mu * r["X"] * r["V"] / (th["Y_xs"] * spec["S_F_g_per_L"])
    edges = np.linspace(tb, tf, 6)
    segs = [(tb, 0.0)]
    V = spec["V0_L"]
    for a, b in zip(edges[:-1], edges[1:]):
        Fm = F0 * (math.exp(mu * (b - tb)) - math.exp(mu * (a - tb))) / (mu * (b - a))
        Fm = min(Fm, spec["feed_max_L_per_h"], max(0.0, (spec["V_max_L"] - 1e-6 - V) / (b - a)))
        segs.append((b - a, Fm))
        V += Fm * (b - a)
    write("textbook_exponential", th, val, clean(segs, tf))


if __name__ == "__main__":
    main()
