#!/bin/bash
set -euo pipefail
Z=$HOME/zee_env
R=${V7_RUN:?V7_RUN missing}
case "${ORD:-NO}" in NO|IO) export ORD="${ORD:-NO}" ;; *) echo "Invalid ORD" >&2; exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1 ZEE_INPUTS=modern2026 ZEE_STAT_V2=1 ZEE_LFV_FULL=1
export ZEE_DATA="$Z/zee_data" ZEE_REQUIRE_HIGGS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CAMP_CMIN_FILE="$R/reference.json" CAMP_STARTS="$R/starts.json" ZEE_V7_PILOT=1
export CAMP_NPROP="${NPROP:-2000}" CAMP_STORE="${STORE:-60}" RUN_ID="$(basename "$R")"
cd "$R/repo"
PY="$Z/venv/bin/python"
case "$1" in
 prepare) exec "$PY" -I gate2/pilot_v7.py prepare "$R" --workers 9 ;;
 chain) mkdir -p "$R/out"; exec "$PY" -I gate2/campaign.py sample "$2" "$3" "${WALL:-7200}" "$R/out" "$4" 0 ;;
 validate) exec "$PY" -I gate2/pilot_v7.py validate "$R" "$2" ;;
 *) exit 2 ;;
esac
