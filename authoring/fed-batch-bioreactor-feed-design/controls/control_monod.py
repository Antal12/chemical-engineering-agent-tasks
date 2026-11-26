"""Wrong method: Monod growth (no substrate inhibition, K_i -> infinity) fitted with the stated
weighted-least-squares convention to the same data; predictions and design from that model with
the reference design method. Reported K_i is the 'no inhibition' stand-in 1e6 g/L."""
from _control_lib import *  # noqa: F401,F403

MONOD_KI = 1e9


def main():
    runs, do = load_data()
    best = None
    for x0 in ([0.4, 0.4, 0.2, 0.02], [0.55, 0.47, 0.3, 0.04], [0.25, 0.6, 0.1, 0.02]):
        r = fit(x0, runs, do, names=["mu_max", "Y_xs", "alpha", "beta"], fixed={"K_i": MONOD_KI},
                lb=[0.05, 0.05, 0.0, 0.0], ub=[3.0, 1.0, 3.0, 0.5])
        print("monod start", x0, r.x, 2 * r.cost)
        if best is None or r.cost < best.cost:
            best = r
    th = dict(zip(["mu_max", "Y_xs", "alpha", "beta"], best.x))
    th["K_i"] = MONOD_KI
    k = plant.full_constants(th)
    val = validation(k)
    spec = load_design_spec()
    PV, segs = optimise_design(k, spec)
    print("Monod-model design P*V (own model):", PV)
    th_out = dict(th, K_i=1e6)
    write("monod", th_out, val, segs)


if __name__ == "__main__":
    main()
