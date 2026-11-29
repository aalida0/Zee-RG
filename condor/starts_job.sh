#!/bin/bash
# args: SEED N     (stage 1 of the pilot: from-scratch Sobol starts polished with the production statistic; the complete LFV validator is applied later, in the gate)
set -e
Z=$HOME/zee_env; : "${RUN_ID:?RUN_ID is not set}"; R=$Z/runs/$RUN_ID
export PYTHONDONTWRITEBYTECODE=1 ZEE_INPUTS=modern2026 ZEE_LFV_FULL=0 ZEE_DATA=$Z/zee_data OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -d "$R/repo" ] || { echo "run directory $R/repo missing on $(hostname)" >&2; exit 2; }
mkdir -p "$R/starts"; cd "$R/repo"
exec $Z/venv/bin/python -I -W ignore gate2/global_search.py "$R/starts/gs_$1.json" "$2" "$1"
