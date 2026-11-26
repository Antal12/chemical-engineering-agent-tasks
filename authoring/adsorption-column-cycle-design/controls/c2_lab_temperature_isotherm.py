"""Wrong method 2: correct column model and convention fit, but the plant is computed with the
isotherm at the lab temperature (298.15 K), i.e. the van 't Hoff shift of the affinity to the
45 C plant is ignored. Usage: python c2_lab_temperature_isotherm.py <out_dir>
"""
import sys

import ctl_lib as L_

setup, iso, runs = L_.read_data()
sol = L_.Solver(setup)
th = L_.fit_convention(setup, iso, runs, sol)
T_lab = setup["lab_column"]["temperature_K"]
pred = L_.predict(setup, th, sol, T_iso=T_lab)
des = L_.design(setup, th, sol, T_iso=T_lab)
L_.write(sys.argv[1], th, pred, des)
