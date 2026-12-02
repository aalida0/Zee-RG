"""Read-only audit of existing matching records (no new scan).
Run from repo root: python validation/audit_matching_records.py
Default-variant records are archival, not new independent calculations.
"""
import json
from pathlib import Path
import math

ROOT=Path(__file__).resolve().parents[1]
V=246.22
def rows():
    for path in sorted((ROOT/'results/matching').glob('matching_*.json')):
        j=json.loads(path.read_text())
        d=j.get('variants',{}).get('default',{})
        if not d: continue
        masses=[m for m in d.get('target_masses',[]) if m>1.]
        bsm=sorted(masses)[1:] if len(masses)>1 else []
        Q=d.get('mu0')
        c=d.get('matched_c')
        P=d.get('matched_P',{})
        logQ=d.get('log10Lambda')
        max_log=max((abs(math.log(m*m/(Q*Q))) for m in bsm),default=None) if Q else None
        loop_mu=(P['mu']**2/(16*math.pi**2*min(bsm)**2)) if bsm and 'mu' in P else None
        yield dict(file=path.name,mode=j.get('mode'),benchmark=j.get('name'),
                   default_scale=logQ,first_failure=d.get('fail'),bfb=d.get('bfb_margin'),
                   solver_resid=d.get('match_resid'),pole_offdiag_over_v2=d.get('pole_residual'),
                   lambda6=c[5] if c is not None else None,delta_lambda6=d.get('delta',[None]*11)[5],
                   hierarchy=max(bsm)/min(bsm) if bsm else None,max_abs_log=max_log,
                   mu_loop_proxy=loop_mu,below_heaviest=(10**logQ<max(bsm)) if logQ is not None and bsm else None,
                   all_variants_complete=j.get('complete'),archive_min_rematched=j.get('min_rematched'),
                   archived_n_start_fail=j.get('n_start_fail'),archived_n_match_fail=j.get('n_match_failed'))

if __name__=='__main__':
    print(json.dumps(list(rows()),indent=2,allow_nan=False))
