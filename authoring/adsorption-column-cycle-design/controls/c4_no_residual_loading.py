"""Wrong method 4: correct fit and prediction, but every adsorption step is designed as if the
regenerated bed were clean (residual loading 0 instead of the stated heel). The heel both
reduces the working capacity and leaks solute from the start of the step.
Usage: python c4_no_residual_loading.py <out_dir>
"""
import sys

import ctl_lib as L_

setup, iso, runs = L_.read_data()
sol = L_.Solver(setup)
th = L_.fit_convention(setup, iso, runs, sol)
pred = L_.predict(setup, th, sol)
des = L_.design(setup, th, sol, q_res=0.0)
L_.write(sys.argv[1], th, pred, des)
