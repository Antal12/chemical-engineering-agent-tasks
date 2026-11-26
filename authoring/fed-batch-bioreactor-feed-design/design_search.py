"""Best-known feed design at the convention constants: multi-start SLSQP on 6 segments.

Usage: python design_search.py [n_workers]   -> logs/design_search.json
Reads tests/truth/constants.json (written by make_truth.py --fit-only).
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from common import HERE, TRUTH, plant
from design_tools import Evaluator, load_design_spec, polish, report, NSEG


def starts(spec, k=None):
    """Greedy DO-tracking profiles with several segment splits, plus random profiles."""
    from heuristics import greedy_do_tracking
    tf = spec["final_time_h"]
    ev = Evaluator(k, spec)
    out = []
    for tb in (4.8, 5.0, 5.3):
        for rest in ([1, 1, 1, 1, 1], [3, 4, 5, 6, 7], [2, 3, 4, 6, 10], [1, 2, 3, 5, 9], [5, 4, 3, 2, 1]):
            durs = [tb] + list(np.array(rest, float) / sum(rest) * (tf - tb))
            out.append(greedy_do_tracking(ev, durs, t_batch=tb))
    rng = np.random.default_rng(11)
    for _ in range(4):
        d = rng.dirichlet(np.ones(NSEG)) * tf
        F = rng.uniform(0.0, 0.02, NSEG)
        out.append(list(d) + list(F))
    return out


def job(args):
    i, z0 = args
    with open(os.path.join(TRUTH, "constants.json")) as fh:
        k = plant.full_constants(json.load(fh)["identified"])
    spec = load_design_spec()
    ev = Evaluator(k, spec)
    t = time.time()
    r = polish(ev, z0, maxiter=300)
    z = r.x
    rep = report(ev, z)
    rep.update(start=i, feasible=ev.feasible(z), message=str(r.message), nit=int(r.nit),
               seconds=time.time() - t, nsim=ev.nsim, z=[float(v) for v in z])
    print(i, rep["PV_g"], rep["feasible"], rep["message"], round(rep["seconds"]), flush=True)
    return rep


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    spec = load_design_spec()
    with open(os.path.join(TRUTH, "constants.json")) as fh:
        k0 = plant.full_constants(json.load(fh)["identified"])
    S = starts(spec, k0)
    print("starts ready", len(S), flush=True)
    with Pool(nw) as p:
        res = p.map(job, list(enumerate(S)), chunksize=1)
    res.sort(key=lambda r: -r["PV_g"] if r["feasible"] else 0)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    with open(os.path.join(HERE, "logs", "design_search.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("best", res[0]["PV_g"], res[0]["segments"])
