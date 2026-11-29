#!/usr/bin/env bash
# Reproduction of the release results (V15 freeze).  Frozen configuration: ZEE_INPUTS=modern2026 (RPP-2026 oblique fit, z_0.975=1.95996, DESI-DR2 sum m_nu<0.0642 eV), general charged-charged T term (legacy T OFF).
# Usage:   scripts/reproduce.sh quick   tests + tables/figures from the stored records (minutes)
#          scripts/reproduce.sh full    PARTIAL RERUN FROM FROZEN INPUTS: fresh multistart reference minimum, input-variation refits, regenerated benchmark records and validations for the four FROZEN
#                                       benchmark vectors (results/corrected/inputs, benchmarks_input_final.json), interference study, conversion removal, matched two-loop for BM1 and BP3c.  It does NOT repeat the
#                                       global campaign/search that produced the benchmark vectors, and it writes to results/reproduced/ (frozen paper records are never overwritten).  Roughly 1-2 days on 2 cores.
set -euo pipefail
cd "$(dirname "$0")/.."
export ZEE_INPUTS=modern2026 ZEE_CACHE=${ZEE_CACHE:-/tmp/zcache}; unset ZEE_STU_LEGACY_HG ZEE_NO_CONV ZEE_STU ZEE_Z95 ZEE_SUMM_LIMIT
MODE=${1:-quick}
echo "== data pins"; python3 -I scripts/verify_pins.py ${ZEE_DATA:-/tmp} || echo "WARNING: dataset pin verification failed or incomplete (see above)"
echo "== configuration"; python3 -W ignore -c "import json; from zee import hgmodel as H; print(json.dumps(H.provenance(), indent=1))"
echo "== tests (release configuration)"; python3 -m pytest tests -q -p no:cacheprovider
echo "== tests (first-release archive, legacy T, separate process)"; ZEE_ARCHIVE_TESTS=1 python3 -m pytest tests/legacy_archive -q -p no:cacheprovider
if [ "$MODE" = full ]; then
  R=${RUN_DIR:-results/reproduced/run_$(date -u +%Y%m%dT%H%M%SZ)}; if [ -e "$R" ] && [ -n "$(ls -A "$R" 2>/dev/null)" ]; then echo "refusing to reuse non-empty run directory $R (old outputs could enter a fresh aggregation); set RUN_DIR to a new path" >&2; exit 2; fi; mkdir -p $R/ms $R/validation; python3 -I scripts/verify_pins.py ${ZEE_DATA:-/tmp}; python3 -I scripts/record_environment.py $R/environment.json; export ORD=NO NFEV=${NFEV:-2000}
  echo "== reference minimum: multistart batches with unique tags in $R/ms (A, B boxes/seeds, then polishing iterations P)"
  OUT_DIR=$R/ms TAG=A python3 -W ignore gate2/refit_multistart.py A 60
  for cfg in "0.05 3" "0.1 1" "0.2 2" "0.5 7" "0.5 11"; do set -- $cfg; OUT_DIR=$R/ms TAG=B_psc$1_s$2 python3 -W ignore gate2/refit_multistart.py B 63 $1 $2; done
  for box in 3.0 1.0 0.75; do ETA_BOX=$box NFEV=4000 OUT_DIR=$R/ms POOL_DIR=$R/ms TAG=P_box$box python3 -W ignore gate2/refit_multistart.py P 15; done
  for it in 1 2 3; do ETA_BOX=0.75 NFEV=4000 OUT_DIR=$R/ms POOL_DIR=$R/ms TAG=P_it$it python3 -W ignore gate2/refit_multistart.py P 15; done
  python3 -W ignore gate2/aggregate_reference.py $R/ms $R/refit_reference_fresh.json     # re-evaluated lowest value; the frozen reference is not touched, the difference is recorded
  REFCHI2=$(python3 -I -c "import json;print(json.load(open('$R/refit_reference_fresh.json'))['best']['chi2'])")
  echo "== input variations (fresh references under $R/variations; fails if a reference is missing)"; bash gate2/refit_variations.sh $R/variations
  REF_DIR=$R/variations SENS_OUT=$R/input_sensitivity.json python3 -W ignore gate2/input_sensitivity.py
  echo "== archive re-evaluation against the fresh reference"; python3 -W ignore gate2/reeval_archive.py "$REFCHI2" 2 $R/reeval_archive.json
  echo "== regenerated benchmark records (frozen vectors, fresh reference minimum)"
  BM_INPUT=results/corrected/benchmarks_input_final.json BM_CMIN_FILE=$R/refit_reference_fresh.json BM_OUTPUT=$R/benchmarks.json python3 -W ignore gate2/benchmarks.py
  echo "== validations (matched scales, complete Yukawa, vacuum, ...)"
  for n in BM1 BP1 BM2 BP3c; do ZEE_OUT=$R/validation python3 -W ignore gate2/validate_finalist.py results/corrected/inputs/$n.json --procs 2; done
  echo "== interference study, conversion removal, matched two-loop"
  DI_BENCH=$R/benchmarks.json DI_CMIN_FILE=$R/refit_reference_fresh.json python3 -W ignore gate2/dipole_interference.py > $R/di.raw && python3 -I - $R <<'P'
import json,sys; R=sys.argv[1]; L=open(R+'/di.raw').read().split('\n'); i=[n for n,l in enumerate(L) if l.startswith('{')][0]; open(R+'/dipole_interference.json','w').write(json.dumps(json.loads('\n'.join(L[i:])),indent=1))
P
  CR_BENCH=$R/benchmarks.json CR_OUT=$R/conversion_removal.json CR_WORK=$R/conversion_refits python3 -W ignore gate2/conversion_removal.py
  for n in BM1 BP3c; do python3 -W ignore validation/two_loop_matched.py $n $R/validation/validate_$n.json > $R/two_loop_matched_$n.json; done   # uses the stored PyR@TE-generated RGEs validation/pyrate_RGEs_2loop_full.py
  echo "== comparison of the fresh run with the frozen paper records (nonzero exit if eligibility or a number changes; the fresh records are NOT promoted automatically)"
  python3 -I gate2/compare_fresh_frozen.py $R || echo "WARNING: fresh and frozen records differ, see $R/comparison.json"
fi
echo "== tables and figures (from the STORED frozen records, also in full mode)"
python3 -W ignore gate2/make_table_inputs.py > /tmp/table_inputs.tex; python3 -W ignore gate2/make_table_prod1.py > /tmp/table_bm.tex
python3 -W ignore gate2/make_fig_prod1.py; python3 -W ignore gate2/make_fig_interference.py
echo "reproduce.sh ($MODE): done"
