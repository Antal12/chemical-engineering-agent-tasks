#!/bin/bash
# Local scoring with the task's own verifier code: copies tests/ to a temporary folder, points the
# results path at <results_dir>, runs pytest with the CTRF report and decide.py.
# Usage: score_local.sh <results_dir> [python]
set -euo pipefail
RES=$(readlink -f "$1"); PY=${2:-python3}
HERE=$(dirname "$(readlink -f "$0")")
TASK="$HERE/../../tasks/adsorption-column-cycle-design"
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
cp -r "$TASK/tests" "$W/tests"; rm -rf "$W/tests/__pycache__"
(cd "$W/tests" && sha256sum --check --strict --status truth/SHA256SUMS.txt) || { echo "hash mismatch"; exit 2; }
sed -i "s#^RESULTS = \"/root/results\"#RESULTS = \"$RES\"#" "$W/tests/test_outputs.py"
status=0
(cd "$W/tests" && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -B -m pytest -p no:cacheprovider \
   --rootdir="$W/tests" --ctrf "$W/ctrf.json" test_outputs.py -q -rA > "$W/log.txt" 2>&1) || status=$?
grep -E "^(PASSED|FAILED)|^E  .*(Assertion|assert|Error)" "$W/log.txt" | grep -v "^E  *$" | head -20 || true
echo "pytest exit $status; reward $($PY -I -B "$W/tests/decide.py" "$status" "$W/ctrf.json")"
