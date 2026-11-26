#!/bin/bash
# Score result folders with the real verifier: the tests/ image and its unmodified test.sh, with
# the folder mounted read-only at /root/results and no network.
# Usage: score_docker.sh <results_dir> [<results_dir> ...]     (prints "<dir> reward <r> <secs>s")
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
TASK="$HERE/../../tasks/adsorption-column-cycle-design"
IMG=adsorption-column-cycle-design-verifier:calib
if ! docker image inspect "$IMG" >/dev/null 2>&1; then
    docker build -q -t "$IMG" "$TASK/tests" >/dev/null
fi
for d in "$@"; do
    RES=$(readlink -f "$d"); LOG=$(mktemp -d)
    t0=$(date +%s.%N)
    docker run --rm --network none --cpus 1 --memory 2g -v "$RES":/root/results:ro \
        -v "$LOG":/logs/verifier "$IMG" bash /tests/test.sh > "$LOG/stdout.txt" 2>&1 || true
    t1=$(date +%s.%N)
    printf '%s reward %s %.1fs\n' "$(basename "$RES")" "$(cat "$LOG/reward.txt")" "$(echo "$t1 - $t0" | bc)"
    rm -rf "$LOG"
done
