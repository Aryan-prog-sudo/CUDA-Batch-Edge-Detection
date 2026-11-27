#!/usr/bin/env bash
#Builds the project and runs edge detection on every image in data/input.
set -euo pipefail

make
mkdir -p data/output

./bin/edge_detect.exe \
  --input data/input \
  --output data/output \
  --log data/output/timings.csv \
  --threshold 0 | tee data/output/run_log.txt