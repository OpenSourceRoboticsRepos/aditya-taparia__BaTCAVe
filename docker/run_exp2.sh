#!/usr/bin/env bash
# Experiment 2 (Lift Cube, robomimic BC policy): train, roll out, explain.
set -euo pipefail
python "$(dirname "$(readlink -f "$0")")/exp2_lift.py"
