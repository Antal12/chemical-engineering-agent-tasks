#!/bin/bash
set -euo pipefail
mkdir -p /root/results
python3 /solution/solve.py /root/results/predictions.json /root/results/reflux_policy.json /root/data
