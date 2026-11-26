#!/bin/bash
# Regenerate data and truth, run the reference solution, the independent method and every
# wrong-method control, and score all of them with the real checking image.
#   PY=<python 3.11 with numpy 1.26.4, scipy 1.13.0>  ./run_calibration.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
PKG=../../tasks/fixed-bed-deactivation-campaign
DATA=$PKG/environment/data
OUT=controls/out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $OUT

$PY -B make_data.py
$PY -B make_truth.py | tee make_truth.log
$PY -B margin_cost.py | tee calibration_margin_cost.log
$PY -B $PKG/solution/solve.py $DATA $OUT/oracle_local/predictions.json $OUT/oracle_local/temperature_program.json
(cd controls && $PY -B independent_method.py ../$DATA out/independent > out/independent.log 2>&1)
(cd controls && $PY -B wrong_model_controls.py ../$DATA out uniform lumped lumped_lab fixed_gas | tee out/wrong_model.log)
(cd controls && $PY -B wrong_design_controls.py ../$DATA out/oracle_local/predictions.json out \
    tmax_hold constant_T single_ramp three_point | tee out/wrong_design.log)
(cd controls && $PY -B coarse_grid_check.py ../$DATA ../$PKG/tests/truth/expected.json | tee out/coarse_grid_check.log)
mkdir -p $OUT/no_output
find $PKG -name __pycache__ -type d -prune -exec rm -rf {} +
docker build -q -t fixed-bed-deactivation-campaign-verifier:local $PKG/tests
./score_with_verifier.sh $OUT/oracle_local $OUT/independent $OUT/no_output $OUT/uniform $OUT/lumped \
    $OUT/lumped_lab $OUT/fixed_gas $OUT/tmax_hold $OUT/constant_T $OUT/single_ramp $OUT/three_point \
    | tee calibration_scores.log
