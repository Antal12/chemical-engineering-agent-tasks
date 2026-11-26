"""Wrong method 3: first-order upwind finite volumes on a coarse fixed grid (default 20 cells per
column) for the fit, the prediction and the design. Numerical dispersion (v dz / 2) smears the
front. Usage: python c3_coarse_grid_upwind.py <out_dir> [n_cells]
"""
import sys

import ctl_lib as L_

n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
setup, iso, runs = L_.read_data()
sol = L_.Solver(setup, scheme="upwind", n_cells=n)
th = L_.fit_convention(setup, iso, runs, sol)
pred = L_.predict(setup, th, sol)
des = L_.design(setup, th, sol)
L_.write(sys.argv[1], th, pred, des)
