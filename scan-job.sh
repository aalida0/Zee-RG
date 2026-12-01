#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
: "${V7_RUN:?Set V7_RUN to an absolute run directory}"
: "${ORD:?Set ORD to NO or IO}"
case "$ORD" in NO|IO) ;; *) exit 2 ;; esac
export ZEE_DATA="${ZEE_DATA:-$PWD/input}" ZEE_INPUTS=modern2026 ZEE_REQUIRE_HIGGS=1 ZEE_V7_PILOT=1
export CAMP_CMIN_FILE="$V7_RUN/reference.json" CAMP_STARTS="$V7_RUN/starts.json"
export CAMP_NPROP=2000 CAMP_STORE=60 RUN_ID="$(basename "$V7_RUN")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${SCAN_PYTHON:-python3}"
case "$1" in
 prepare) exec "$py" -I gate2/pilot_v7.py prepare "$V7_RUN" --workers "${WORKERS:-9}";;
 chain) exec "$py" -I gate2/campaign.py sample "$2" "$3" 7200 "$V7_RUN/out" "$4" 0;;
 validate) exec "$py" -I gate2/pilot_v7.py validate "$V7_RUN" "$2";;
 *) exit 2;;
esac
