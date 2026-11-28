#!/bin/bash
# Reference minima of the input variations (V15): for each variation, polishing restarts (gate2/refit_multistart.py P) from the pooled lowest points of the frozen batches in results/ (re-evaluated under the
# variation's inputs), two iterations, each written to its own file under $REF_OUT/<tag>/ (unique TAG, no overwriting); gate2/aggregate_reference.py then takes the lowest re-evaluated value over both
# iterations and writes $REF_OUT/refit_ref_<tag>.json (records the inputs, source hashes).  Any failing step aborts the script.  Frozen paper files: results/refit_ref_*.json (never overwritten here).
# Usage: bash gate2/refit_variations.sh [REF_OUT]   (default results/variations_fresh)
set -euo pipefail
cd "$(dirname "$0")/.."; export ZEE_CACHE=${ZEE_CACHE:-/tmp/zcache} NFEV=4000 ETA_BOX=3.0 ORD=NO; REF_OUT=${1:-results/variations_fresh}; mkdir -p "$REF_OUT"
run() {
  tag=$1; shift; d="$REF_OUT/$tag"; mkdir -p "$d"; rm -f "$d"/refit_ms_it*.json
  env -u ZEE_STU -u ZEE_Z95 -u ZEE_SUMM_LIMIT -u ZEE_NO_CONV -u ZEE_STU_LEGACY_HG "$@" TAG=it1 OUT_DIR="$d" POOL_DIR=results nice python3 -W ignore gate2/refit_multistart.py P 5 > "$d/it1.log" 2>&1
  env -u ZEE_STU -u ZEE_Z95 -u ZEE_SUMM_LIMIT -u ZEE_NO_CONV -u ZEE_STU_LEGACY_HG "$@" TAG=it2 OUT_DIR="$d" POOL_DIR="$d" nice python3 -W ignore gate2/refit_multistart.py P 5 > "$d/it2.log" 2>&1
  env -u ZEE_STU -u ZEE_Z95 -u ZEE_SUMM_LIMIT -u ZEE_NO_CONV -u ZEE_STU_LEGACY_HG "$@" python3 -W ignore gate2/aggregate_reference.py "$d" "$REF_OUT/refit_ref_$tag.json"
}
run primary ZEE_INPUTS=modern2026
run oblique2016 ZEE_INPUTS=modern2026 ZEE_STU=fit2016
run z95_1.949 ZEE_INPUTS=modern2026 ZEE_Z95=1.949
run desi2024 ZEE_INPUTS=modern2026 ZEE_SUMM_LIMIT=0.072
run nocosmo ZEE_INPUTS=modern2026 ZEE_SUMM_LIMIT=1000
run frozen ZEE_INPUTS=modern
echo "variations: done -> $REF_OUT"
