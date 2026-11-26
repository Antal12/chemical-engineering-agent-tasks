"""Wrong method: ordinary (unweighted) least squares instead of the stated weighted convention
(residuals not divided by the stated uncertainties); predictions and design from those constants
with the reference design method."""
from _control_lib import *  # noqa: F401,F403


def main():
    runs, do = load_data()
    r = fit([0.4, 20.0, 0.4, 0.2, 0.02], runs, do, weighted=False)
    th = dict(zip(NAMES, r.x))
    print("unweighted fit", th)
    k = plant.full_constants(th)
    val = validation(k)
    PV, segs = optimise_design(k, load_design_spec())
    write("unweighted_fit", th, val, segs)


if __name__ == "__main__":
    main()
