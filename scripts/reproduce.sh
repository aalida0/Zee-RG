#!/usr/bin/env bash
# One-script reproduction of the release results (V14 freeze).  Frozen configuration: ZEE_INPUTS=modern2026 (RPP-2026 oblique fit, z_0.975=1.95996, DESI-DR2 sum m_nu<0.0642 eV),
# general charged-charged T term (legacy T OFF).  Usage:   scripts/reproduce.sh quick   (tests + tables/figures from the stored records, minutes)
#                                                          scripts/reproduce.sh full    (also regenerates reference minimum, archive re-evaluation, benchmark records, validations, interference; ~1-2 days on 2 cores)
set -euo pipefail
cd "$(dirname "$0")/.."
export ZEE_INPUTS=modern2026 ZEE_CACHE=${ZEE_CACHE:-/tmp/zcache}; unset ZEE_STU_LEGACY_HG ZEE_NO_CONV ZEE_STU ZEE_Z95 ZEE_SUMM_LIMIT
MODE=${1:-quick}
echo "== configuration"; python3 -W ignore -c "import json; from zee import hgmodel as H; print(json.dumps(H.provenance(), indent=1))"
echo "== tests (release configuration)"; python3 -m pytest tests -q -p no:cacheprovider
echo "== tests (first-release archive, legacy T, separate process)"; ZEE_ARCHIVE_TESTS=1 python3 -m pytest tests/legacy_archive -q -p no:cacheprovider
if [ "$MODE" = full ]; then
  echo "== reference minimum: independent multistart (A, B), then polishing restarts (P) over the boxes, iterated until stable (results/refit_ms_*.json)"
  export ORD=NO NFEV=${NFEV:-2000}
  python3 -W ignore gate2/refit_multistart.py A 60
  for cfg in "0.05 3" "0.1 1" "0.2 2" "0.5 7" "0.5 11"; do python3 -W ignore gate2/refit_multistart.py B 63 $cfg; done
  for box in 3.0 1.0 0.75; do ETA_BOX=$box NFEV=4000 python3 -W ignore gate2/refit_multistart.py P 15; done; for it in 1 2 3; do ETA_BOX=0.75 NFEV=4000 python3 -W ignore gate2/refit_multistart.py P 15; done
  python3 -I -c "import json,glob; R=[(json.load(open(f))['best']['chi2'],f) for f in glob.glob('results/refit_ms_*.json')]; print(min(R))"   # lowest chi2 -> results/refit_reference_corrected.json (best)
  echo "== input variations"; bash gate2/refit_variations.sh; python3 -W ignore gate2/input_sensitivity.py
  echo "== archive re-evaluation"; python3 -W ignore gate2/reeval_archive.py "$(python3 -c "import json;print(json.load(open('results/refit_reference_corrected.json'))['best']['chi2'])")" 2 results/prod1/reeval_corrected_all_v14.json
  echo "== validations (matched scales, complete Yukawa, vacuum, ...)"
  for n in BM1 BP1 BM2 BP3c; do ZEE_OUT=results/corrected/validation python3 -W ignore gate2/validate_finalist.py results/corrected/inputs/$n.json --procs 2; done
  echo "== interference study, conversion removal, matched two-loop"
  python3 -W ignore gate2/dipole_interference.py > /tmp/di.json && python3 -I - <<'P'
import json; L=open('/tmp/di.json').read().split('\n'); i=[n for n,l in enumerate(L) if l.startswith('{')][0]; open('results/corrected/dipole_interference.json','w').write(json.dumps(json.loads('\n'.join(L[i:])),indent=1))
P
  python3 -W ignore gate2/conversion_removal.py
fi
echo "== tables and figures"
python3 -W ignore gate2/make_table_inputs.py > /tmp/table_inputs.tex; python3 -W ignore gate2/make_table_prod1.py > /tmp/table_bm.tex
python3 -W ignore gate2/make_fig_prod1.py; python3 -W ignore gate2/make_fig_interference.py
echo "reproduce.sh ($MODE): done"
