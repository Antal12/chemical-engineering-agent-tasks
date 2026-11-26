"""Correct method with a larger safety margin: the reference design method (DO tracking + SLSQP)
run with a 0.5 % margin on the oxygen and sugar limits (DO >= 1.407 mg/L, S_end <= 0.4975 g/L)
and a 1e-6 L guard on the volume.
Shows that a cautious correct design still clears the product requirement."""
from _control_lib import *  # noqa: F401,F403


def main():
    th = convention_fit()
    k = plant.full_constants(th)
    val = validation(k)
    PV, segs = optimise_design(k, load_design_spec(), margin=0.005)
    print("margin 0.5 % design P*V (model):", PV)
    write("margin_design", th, val, segs)


if __name__ == "__main__":
    main()
