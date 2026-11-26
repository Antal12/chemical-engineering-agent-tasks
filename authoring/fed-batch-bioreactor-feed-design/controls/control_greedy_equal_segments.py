"""Shortcut method: correct constants and predictions; design = batch for 5 h, then 5 equal
segments, each fed at the largest rate that keeps its DO minimum 0.3 % above the limit
(sequential DO tracking), with no optimisation of the switching times."""
from _control_lib import *  # noqa: F401,F403


def main():
    th = convention_fit()
    k = plant.full_constants(th)
    val = validation(k)
    spec = load_design_spec()
    ev = Evaluator(k, spec)
    z = greedy_do_tracking(ev, [5.0] + [5.0] * 5, margin=0.003, t_batch=5.0)
    print("greedy equal segments P*V:", ev(z)["PV"])
    write("greedy_equal_segments", th, val, clean(ev.segments(z), spec["final_time_h"]))


if __name__ == "__main__":
    main()
