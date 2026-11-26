#!/bin/bash
# Writes the binary reward to /logs/verifier/reward.txt; nothing else writes that file.
# The file holds 0 from the first moment, and becomes 1 only if every requirement check is met
# and the run is fully accounted for. Any other situation leaves 0 and exits with status 2.
set -euo pipefail

LOG=/logs/verifier
mkdir -p "$LOG"
printf '0\n' > "$LOG/reward.txt"
rm -f "$LOG/ctrf.json"

no_decision() {
    echo "no decision: $*" >&2
    exit 2
}
trap 'no_decision "command failed at line $LINENO"' ERR

required=(test_outputs.py decide.py plant.py truth/constants.json truth/design_spec.json
          truth/expected.json truth/validation_run.json truth/SHA256SUMS.txt)
for rel in "${required[@]}"; do
    [ -f "/tests/$rel" ] || no_decision "missing /tests/$rel"
done

# The checks, the plant model and the truth must be the files the author recorded.
(cd /tests && sha256sum --check --strict --status truth/SHA256SUMS.txt) \
    || no_decision "files under /tests differ from truth/SHA256SUMS.txt"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rc=0
(cd /tests && python3 -B -m pytest -p no:cacheprovider -rA --ctrf "$LOG/ctrf.json" \
    test_outputs.py) || rc=$?
case "$rc" in
    0|1) ;;
    *) no_decision "pytest exit status $rc" ;;
esac

reward=$(python3 -I -B /tests/decide.py "$rc" "$LOG/ctrf.json") \
    || no_decision "CTRF report rejected"
if [ "$reward" = "1" ]; then
    printf '1\n' > "$LOG/reward.txt"
fi
exit 0
