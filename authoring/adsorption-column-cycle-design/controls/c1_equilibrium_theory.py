"""Wrong method 1: local-equilibrium (shock-wave) theory, no mass-transfer resistance.

Fits the isotherm points only (q_max, K_ref, dH by the stated weights), then treats the column as
an ideal shock: breakthrough at t_s = L (rho_b q_F + eps c_F) / (u_s c_F), so t05 = t50 = t_s and
the loading front is a step (zero width). For the cycle it keeps the heel correctly (leakage at
c*(q_res) ahead of a shock from (c*, q_res) to (c_F, q_F)) and picks the shortest bed whose shock
arrives no earlier than the end of the shortest allowed step, plus a 0.5 % margin. k_ldf is
reported as 1.0 1/s (fast, equilibrium). Usage: python c1_equilibrium_theory.py <out_dir>
"""
import math
import sys

import numpy as np

import ctl_lib as L_

setup, iso, runs = L_.read_data()
p = L_.fit_isotherm(iso)
th = (p[0], math.exp(p[1]), 1e4 * p[2], 1.0)
b, pl, pc, cyc = setup["adsorbent_bed"], setup["plant"], setup["prediction_column"], setup["cycle"]
eps, rho = b["voidage"], b["bulk_density_kg_per_m3"]
T, u_s, c_F = pl["temperature_K"], pl["superficial_velocity_m_per_s"], pl["feed_concentration_mol_per_m3"]
q_F = float(L_.q_star(c_F, T, th))
t_s = pc["length_m"] * (rho * q_F + eps * c_F) / (u_s * c_F) / 3600.0
z_s = u_s * c_F * pc["profile_time_h"] * 3600.0 / (rho * q_F + eps * c_F)
pred = {"t05_h": t_s, "t50_h": t_s, "z50_m": z_s, "mtz_width_m": 0.0}
q_res = cyc["residual_loading_mol_per_kg"]
K = float(L_.K_of(T, th))
c_star = q_res / (K * (th[0] - q_res))
assert c_star / c_F < cyc["max_time_average_outlet_fraction"]
w = u_s * (c_F - c_star) / (eps * (c_F - c_star) + rho * (q_F - q_res))   # shock speed, m/s
t0, tau = cyc["regeneration_time_fixed_h"], cyc["regeneration_time_per_m_bed_h"]
L_min = t0 / (1.0 / (w * 3600.0) - tau)
L_d = 1.005 * L_min
L_.write(sys.argv[1], th, pred, {"bed_length_m": L_d, "adsorption_step_h": t0 + tau * L_d})
