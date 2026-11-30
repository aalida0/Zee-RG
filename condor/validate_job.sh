#!/bin/bash
# args: CANDIDATE_FILE_NAME (in $R/cand/); matched (ep, full-hpole-sym, 13 variants) + tree 13 variants at 100/decade, ~12 min on one core
set -e
Z=$HOME/zee_env; : "${RUN_ID:?}"; R=$Z/runs/$RUN_ID
export PYTHONDONTWRITEBYTECODE=1 ZEE_INPUTS=modern2026 ZEE_DATA=$Z/zee_data ZEE_CACHE=$R/cache_$1 ZEE_OUT=$R/validation OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $ZEE_CACHE $ZEE_OUT; cd "$R/repo"
exec $Z/venv/bin/python -I -W ignore gate2/validate_finalist.py "$R/cand/$1" --procs 1 --skip yukawa,vacuum --modes ep,full-hpole-sym
