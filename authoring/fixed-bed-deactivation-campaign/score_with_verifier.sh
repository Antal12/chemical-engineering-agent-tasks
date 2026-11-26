#!/bin/bash
# Score output directories with the real checking image: tests/test.sh in a no-network container
# with 1 CPU and 1 GB, the directory mounted read-only at /root/results. Prints the reward, the
# failed checks and the wall time of each run. Build the image first:
#   docker build -t fixed-bed-deactivation-campaign-verifier:local ../../tasks/fixed-bed-deactivation-campaign/tests
set -euo pipefail
IMG=${IMG:-fixed-bed-deactivation-campaign-verifier:local}
for d in "$@"; do
    out=$(realpath "$d")
    logs=$(mktemp -d)
    t0=$(date +%s.%N)
    docker run --rm --network none --cpus 1 --memory 1g -v "$out":/root/results:ro \
        -v "$logs":/logs/verifier "$IMG" bash /tests/test.sh > "$logs/stdout.txt" 2>&1 || true
    t1=$(date +%s.%N)
    failed=$( (grep -E "^FAILED " "$logs/stdout.txt" || true) | sed -E 's/^FAILED test_outputs.py::([a-z_]+).*/\1/' | tr '\n' ' ')
    printf "%-22s reward=%s  wall=%.1fs  failed: %s\n" "$(basename "$out")" "$(cat "$logs/reward.txt")" \
        "$(echo "$t1 - $t0" | bc)" "${failed:-none}"
    cp "$logs/stdout.txt" "$out.verifier_stdout.txt"
    rm -rf "$logs"
done
