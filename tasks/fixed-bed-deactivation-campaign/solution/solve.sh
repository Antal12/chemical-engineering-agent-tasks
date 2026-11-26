#!/bin/bash
set -euo pipefail
mkdir -p /root/results
python3 /solution/solve.py /root/data /root/results/predictions.json /root/results/temperature_program.json
