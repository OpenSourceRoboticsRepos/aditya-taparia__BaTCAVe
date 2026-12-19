#!/usr/bin/env bash
# Run Experiment 2 and Experiment 1 one after the other (BATCAVE_QUICK=1 for a smoke test).
set -euo pipefail
D="$(dirname "$(readlink -f "$0")")"
export BATCAVE_OUT="${BATCAVE_OUT:-$(mktemp -d)}"
bash "$D/run_exp2.sh"
bash "$D/run_exp1.sh"
echo "[demo] RESULT: PASS"
