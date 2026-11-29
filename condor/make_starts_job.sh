#!/bin/bash
# stage 2: complete gate on the polished points (RG-only quartics chosen, HiggsTools, vacuum search) -> $R/starts/pilot_starts.json
set -e
Z=$HOME/zee_env; : "${RUN_ID:?RUN_ID is not set}"; R=$Z/runs/$RUN_ID
export PYTHONDONTWRITEBYTECODE=1 ZEE_INPUTS=modern2026 ZEE_REQUIRE_HIGGS=1 ZEE_DATA=$Z/zee_data OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$R/repo"
exec $Z/venv/bin/python -I -W ignore gate2/make_starts_v2.py "$R/starts/pilot_starts.json" results/v2/ref_polish.json $(ls "$R"/starts/gs_*.json)
