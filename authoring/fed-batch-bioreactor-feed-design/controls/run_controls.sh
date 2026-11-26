#!/bin/bash
# Run every wrong-method control (outputs in controls/out/<name>/), logging to ../logs/controls.log
PY=${PY:-python3}
cd "$(dirname "$0")"
for c in control_monod control_no_oxygen_limit control_textbook_exponential control_unweighted_fit control_greedy_equal_segments; do
    echo "=== $c" 
    /usr/bin/env bash -c "time $PY -B $c.py" 2>&1 | grep -v "RuntimeWarning\|^  fx =\|^  g = \|a_eq = \|a_ieq = "
done
