#!/bin/bash
# Regenerate every control output into ../calibration/outputs and score them with the verifier
# image. Usage: run_all.sh <python with numpy 1.26.4 and scipy 1.13.0>
set -euo pipefail
PY=${1:-python3}
cd "$(dirname "$(readlink -f "$0")")"
O=../calibration/outputs; D=../../../tasks/adsorption-column-cycle-design/environment/data
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
$PY ../../../tasks/adsorption-column-cycle-design/solution/solve.py $D $O/oracle_local/predictions.json $O/oracle_local/design.json
$PY c1_equilibrium_theory.py $O/c1_equilibrium_theory
$PY c2_lab_temperature_isotherm.py $O/c2_lab_temperature_isotherm
for n in 20 50 100; do $PY c3_coarse_grid_upwind.py $O/c3_coarse_grid_upwind_n$n $n; done
$PY c4_no_residual_loading.py $O/c4_no_residual_loading
$PY independent_method.py $D $O/independent_method
mkdir -p $O/nop_empty
../score_docker.sh $O/oracle_local $O/nop_empty $O/c1_equilibrium_theory $O/c2_lab_temperature_isotherm \
    $O/c3_coarse_grid_upwind_n20 $O/c3_coarse_grid_upwind_n50 $O/c4_no_residual_loading \
    $O/independent_method $O/c3_coarse_grid_upwind_n100
