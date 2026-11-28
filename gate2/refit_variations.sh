#!/bin/bash
# Reference minima of the input variations (V14): polish restarts (gate2/refit_multistart.py P) from the pooled lowest points, in the environment of each variation.
# Output: results/refit_ref_<tag>.json (best = lowest chi2 found).  Usage: bash gate2/refit_variations.sh
cd "$(dirname "$0")/.."; export ZEE_CACHE=${ZEE_CACHE:-/tmp/zcache} NFEV=4000 ETA_BOX=3.0 ORD=NO
run() { tag=$1; shift; mkdir -p /tmp/rv; for it in 1 2; do env -u ZEE_STU -u ZEE_Z95 -u ZEE_SUMM_LIMIT "$@" nice python3 -W ignore gate2/refit_multistart.py P 5 > /tmp/rv/$tag.log 2>&1; cp results/refit_ms_P.json /tmp/rv/$tag.json; done; cp /tmp/rv/$tag.json results/refit_ref_$tag.json; echo $tag $(tail -n 1 /tmp/rv/$tag.log | cut -c1-90); }
run primary ZEE_INPUTS=modern2026
run oblique2016 ZEE_INPUTS=modern2026 ZEE_STU=fit2016
run z95_1.949 ZEE_INPUTS=modern2026 ZEE_Z95=1.949
run desi2024 ZEE_INPUTS=modern2026 ZEE_SUMM_LIMIT=0.072
run nocosmo ZEE_INPUTS=modern2026 ZEE_SUMM_LIMIT=1000
run frozen ZEE_INPUTS=modern
