"""Run one adaptive Metropolis chain with fixed proposal-indexed storage after burn-in.

The baseline and the RG screening tiers use the same staged low-energy and vacuum gate.
Usage: python -I gate2/campaign.py sample LOGL SEED WALL OUTDIR START_INDEX
"""
import sys, os, json, time, hashlib, glob, subprocess
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ.setdefault(_v, '1')   # one-core jobs
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate2')]
from zee import hgmodel as H, flavour as FL, dipfull as DF, vac
import accept as AC
import cert as CE
from v7_policy import CENTRAL, NOMINAL, TRILINEAR_THRESHOLDS

import hcoll  # A chain requires the collider datasets.

LO = np.array([-AC.ZM]*11 + [np.log(0.3), 2.0, 2.0, 0.0] + [-AC.SQ4PI]*4 + [-AC.ETA_MAX]*6)
HI = np.array([AC.ZM]*11 + [np.log(H.TB_MAX), np.log10(2e4), np.log10(2e4), 0.999] + [AC.SQ4PI]*4 + [AC.ETA_MAX]*6)
SPAN = HI - LO; SPAN[:11] = 3.0
def _hash_files(files):
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(os.path.relpath(f, ROOT).encode()); h.update(open(f, 'rb').read())
    return h.hexdigest()[:16]
_CODE_FILES = [f for d in ('zee', 'gate2') for f in glob.glob(os.path.join(ROOT, d, '*.py'))]
_DATA_FILES = (glob.glob(os.path.join(ROOT, "zee", "_*.np*")) +
               glob.glob(os.path.join(ROOT, "input", "*.json")) +
               glob.glob(os.path.join(ROOT, "input", "nufit", "*.xz")))
CODE = _hash_files(_CODE_FILES); DATA = _hash_files(_DATA_FILES)      # code and input-data hashes: the collector rejects mixed values


def _has(n):
    from importlib import metadata as _md
    try: _md.version(n); return True
    except Exception: return False


def _tree_hash(path):
    """identity of a data tree: git HEAD if it is a checkout, plus a hash of all relative file names and sizes"""
    h = hashlib.sha256(); head = None
    if os.path.isdir(path):
        try: head = subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception: pass
        for r, ds, fs in sorted(os.walk(path)):
            ds[:] = sorted(d for d in ds if d != '.git')
            for f in sorted(fs): h.update(os.path.relpath(os.path.join(r, f), path).encode()); h.update(str(os.path.getsize(os.path.join(r, f))).encode())
    return dict(git=head, files=h.hexdigest()[:16], exists=os.path.isdir(path))


def manifest():
    m = dict(code=CODE, data=DATA, run_id=os.environ.get('RUN_ID', 'dev'), python=sys.version.split()[0], numpy=np.__version__)
    m['env'] = {k: os.environ.get(k) for k in ('CAMP_NPROP', 'CAMP_STORE', 'ZEE_HB_RATIO_MAX', 'CAMP_CMIN_FILE', 'CAMP_STARTS')}
    from zee import bmixing as _BM, btaunu_rule as _BR
    m['flavour_windows'] = dict(dF2_ratio=[_BM.R_MIN, _BM.R_MAX], Btaunu_ratio=[_BR.R_MIN, _BR.R_MAX], enforced=True,
                                dMs=dict(exp=_BM.DMS_EXP, sm=_BM.DMS_SM, sm_up=_BM.DMS_SM_UP, sm_dn=_BM.DMS_SM_DN, nsig=_BM.NSIG, mt=_BM.MT, mw=_BM.MW, note='leading-order boxes; SM CKM/f_Bs/bag in the quoted SM prediction'),
                                Btaunu=dict(br_exp=_BR.BR_EXP, sig_exp=_BR.SIG_EXP, nsig=_BR.NSIG, fB=_BR.FB, dfB=_BR.DFB, vub=[_BR.VUB_LO, _BR.VUB_HI], tauB_ps=1.638, note='envelope over V_ub and f_B, not a calibrated combined CL'))
    m['lfv'] = dict(validator='zee/lfv_full.py (dipole + photon/Z penguins + boxes)', omitted=list(H.OMITTED_LFV), limits={k: H.BOUNDS[k][0] for k in H.LFV_RECORD_KEYS if k in H.BOUNDS},
                    cheap_equals_final=True, omitted_amplitudes_bounded=False)
    m['chi2_window'] = dict(generation=AC.DCHI2_GEN, nested=list(AC.DCHI2_NESTED), higgssignals_margin=AC.HS_DCHI2, note='sensitivity classes, not confidence levels; CMIN is an upper bound (global multistart under the final gates: NOT_RUN)')
    m['rg'] = dict(bfb_tol=1e-6, scan_margin_policy=0.02, trilinear_thresholds=TRILINEAR_THRESHOLDS, required_labels=len(NOMINAL), central=CENTRAL)
    m['ordering'] = ORDERING
    m['reference_sha256'] = hashlib.sha256(open(CMIN_FILE, 'rb').read()).hexdigest()
    m['hw_scale'] = DF.HW_SCALE; m['higgs_init'] = True; m['higgs_error'] = None
    m['collider_data'] = {d: _tree_hash(os.path.join(os.environ.get('ZEE_DATA', ''), d)) for d in ('hbdataset', 'hsdataset')} if os.environ.get('ZEE_DATA') else {}
    try:
        from importlib import metadata as _md
        m['packages'] = {n: _md.version(n) for n in ('numpy', 'scipy', 'pandas', 'matplotlib', 'higgstools', 'HiggsTools') if _has(n)}
    except Exception: pass
    try:
        import scipy; m['scipy'] = scipy.__version__
    except Exception: pass
    try: m['commit'] = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: m['commit'] = None
    try: m['dirty'] = bool(subprocess.check_output(['git', '-C', ROOT, 'status', '--porcelain'], text=True, stderr=subprocess.DEVNULL).strip())
    except Exception: m['dirty'] = None
    m['host'] = os.uname().nodename
    return m


def clean(o):
    """strict JSON: non-finite floats become null"""
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)): return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o


KEEP = ('mu_e_g', 'tau_mu_g', 'tau_e_g', 'h_tau_mu', 'd_e', 'sum_m', 'mu_3e')
from scan_order import ordering as scan_ordering, check_order
ORDERING = scan_ordering()
CMIN_FILE = os.environ["CAMP_CMIN_FILE"]
_reference = json.load(open(CMIN_FILE))
if _reference["status"] != "FEASIBLE_REFERENCE":
    raise ValueError("A fresh feasible reference is required")
check_order(_reference, ORDERING)
CMIN = float(_reference["best"]["chi2"])


def coarse_reach(info):
    """Default tree-boundary screen; artificial stress variants never reject a state."""
    return info['Lf']


def stage_gate(x, eta, logL):
    """Fail-fast low-energy, RG boundary and vacuum checks."""
    if AC.in_domain(x, eta): return False, dict(), 'domain'
    H.LFV_FULL = False                                    # the complete LFV validator (0.1 s) runs only after the cheap tests (chi2) have passed
    try: e = H.evaluate(list(x), ORDERING, eta=eta)
    finally: H.LFV_FULL = True
    sc = e['sc']; o = e['obs']; info = dict(e=e)
    # every test is written so that NaN fails it (a comparison with NaN is False)
    if not (np.isfinite(e['chi2_acc']) and all(np.isfinite(v) for v in o.values())): return False, info, 'nonfinite'
    if not (e['chi2_acc'] <= CMIN + AC.DCHI2) or e['pen'] != 0: return False, info, 'chi2'     # V2: measured quantities only; upper limits are the hard cuts below
    HARD = H.hard_limits()
    if not all(o[k] <= lim for k, lim in HARD.items() if k not in ('mu_3e', 'Cr_Au')): return False, info, 'limit'
    H.complete_lfv(o, list(x), eta)
    if not all(o[k] <= lim for k, lim in HARD.items() if k in ('mu_3e', 'Cr_Au')): return False, info, 'limit_lfv'
    if not (H.yukawa_max(x, sc) < H.YUK_MAX): return False, info, 'yukawa'
    for name, passed in H.flavour_cuts(o).items():
        if not passed: return False, info, name
    if not (abs(FL.bsg_pull(sc)) <= FL.BSG_NSIGMA): return False, info, 'bsg'
    dyr, cbr = AC.dy_screen(x, eta)
    br = cbr['BR']
    info['dy'] = dict(status=dyr['status'], S_fb=dyr['S_fb'], m=list(cbr['m']), tb=[b['tb'] for b in br])
    if dyr['status'] not in ('PASS', 'NOT_TESTED'): return False, info, 'dy'
    if not AC.passes_hw_variants(x, eta, ORDERING, HARD): return False, info, 'hw'
    try: col, _ = hcoll.run(x, eta, ordering=ORDERING)
    except Exception as ex:
        info['hcoll_exc'] = type(ex).__name__; return False, info, 'hcoll_error:' + type(ex).__name__
    info['col'] = col
    cuts = AC.collider_cuts(col)
    if not cuts.pop('HB_headroom', True): return False, info, 'hb_headroom'
    if not all(cuts.values()): return False, info, 'higgs'
    c = AC.quartics(sc, eta)
    Lf, why, boundary_ok = AC.rg_screen(c, sc)
    info.update(Lf=Lf, Lf_status=why)
    if not boundary_ok: return False, info, 'rg_start'
    screen_reject = logL >= 0 and (why == 'integration' or not (Lf >= logL))
    info['Lmin'] = float(coarse_reach(info))
    g = vac.global_search(c, sc, nstart=80, rng=np.random.default_rng(11))       # tree-level vacuum test in the gate (pilot 1: 11 of 119 stored states had a deeper minimum, the chain had walked through them); cheap, run last
    info['vac_gate'] = g['status']
    if g['status'] != 'ok': return False, info, 'vacuum'
    if screen_reject: return False, info, 'cutoff'
    return True, info, 'ok'


def full_record(x, eta, info, seed, logL=None, cs=None, cd=None):
    """complete record of a state: separate fields for each stage; final_status is PASS only if the vacuum test passed, the collider stage ran
    and the certified scale meets the requested cutoff (None when no cutoff was requested)."""
    e = info['e']; sc = e['sc']; c = AC.quartics(sc, eta)
    g = vac.global_search(c, sc, nstart=80, rng=np.random.default_rng(seed))
    obs = {k: float(e['obs'][k]) for k in KEEP}
    rec = dict(ordering=ORDERING, x=[float(v) for v in x], eta=[float(v) for v in eta], chi2=float(e['chi2_acc']), chi2_guide=float(e['chi2']), delta_chi2=float(e['chi2_acc'] - CMIN), Lf=info['Lf'], Lf_status=info['Lf_status'], Lmin=info.get('Lmin'), obs=obs,
               masses=dict(m1=float(sc['m1']), m2=float(sc['m2']), mA=float(sc['mA']), mH=float(sc['mH']),
               tb=float(sc['tb']), cba=float(sc['cba']), phi=float(sc['phi'])), dy=info['dy'], vacuum=g['status'], vacuum_status=g['status'],
               low_energy_status='PASS', collider='run')
    rec['chi2_acc'] = float(e['chi2_acc']); rec['dchi2'] = float(e['chi2_acc'] - CMIN); rec['chi2_class'] = AC.chi2_class(float(e['chi2_acc']), CMIN)    # sensitivity class relative to the reference UPPER bound CMIN
    rec['lfv'] = H.lfv_record(e['obs'])                               # V6 P0.2: per-limit value/limit/status; the omitted amplitudes keep conversion and mu->3e at PASS_INCLUDED/UNRESOLVED
    obs['h_tau_mu_fit'] = obs['h_tau_mu']                                # approximate fit-model value, kept for reference
    rec['col'] = dict(HB=bool(info['col']['HB_allowed']), HS=float(info['col']['HS_chi2']), h_tau_mu=float(info['col']['BR_h_tau_mu']))
    obs['h_tau_mu'] = rec['col']['h_tau_mu']
    rc = CE.reach_class(cs, cd) if cs is not None else None            # the shared classifier (gate2/cert.py): a numerical stop, a borderline BFB margin or a failed matching never counts as a valid reach
    if cs is not None: rec['cert'] = dict(min=float(cs), variants=cd, reach_class=rc)
    base = 'PASS' if g['status'] == 'ok' else 'FAIL'
    rec['rg_status'], rec['baseline'], rec['meets_requested_cutoff'], rec['final_status'] = CE.status_fields(cs, rc, logL, base)
    rec['cutoff_requested'] = logL; rec['status'] = base
    if cs is not None:
        fails = {k: v['fail'] for k, v in cd.items()}
        ml = min(sc['m1'], sc['mA'], sc['mH'])
        mh = max(sc['mH'], sc['mA'], sc['m2'])
        rec['nominal'] = CE.nominal_status(fails)
        rec['n_distinct_variants'] = len(CE.unique_variants(ml, mh, fails))
    rec['stress'] = 'NOT_RUN'  # the cheap certificate does not include artificial stress variants
    rec['matching_status'] = 'NOT_RUN'
    rec['delta_mu_e'] = float(e['obs']['delta_mu_e'])
    rec['sensitivity_classes'] = [k for k in (3.84, 6., 10.) if rec['delta_chi2'] <= k]
    rec['lfv_omitted_status'] = 'UNRESOLVED'
    rec['lfv_full'] = {k_: float(e['obs'][k_]) for k_ in ('mu_3e', 'Cr_Au', 'Cr_Al', 'Cr_Ti') if k_ in e['obs']}
    return rec


def starts():
    src = json.load(open(os.environ["CAMP_STARTS"]))
    return [(np.array(v['x']), np.array(v['eta'])) for v in src]


NPROP = int(os.environ.get('CAMP_NPROP', 8000))         # proposals per chain (fixed length: the stopping rule does not depend on the state); local pilot: ~0.1 s per proposal incl. gate, so ~15 min inside the 23-min wall
STORE_PROP = int(os.environ.get('CAMP_STORE', 150))     # a store event every STORE_PROP post-burn-in PROPOSALS (accepted or not)
NMAX = 400; BURN = 0.25                                 # burn-in = first BURN*NPROP proposals


if __name__ == '__main__':
    mode, logL, seed, wall, out, *start = sys.argv[1:]
    if mode != 'sample':
        sys.exit('Only sample mode is supported')
    logL, seed, wall = float(logL), int(seed), float(wall)
    si = int(start[0]) if start else seed
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(1000 + seed)
    MAN = manifest()
    fn = os.path.join(out, 'camp_%s_sample_%g_%d.json' % (MAN['run_id'], logL, seed))
    if os.path.exists(fn):
        try:
            if json.load(open(fn)).get('complete'): sys.exit('output exists and is complete: ' + fn)
        except Exception: pass
    S = starts(); si = si % len(S); x0, e0 = S[si]; zc = np.concatenate([AC.tz(x0), e0])
    ok, info, why = stage_gate(x0, e0, -1.0)
    if not ok: sys.exit('start fails the gate: %s' % why)
    Lcur = coarse_reach(info); climb = Lcur < logL
    step = 0.01; n = acc = 0; nacc_win = nwin = 0; acc_post = n_post = 0
    Lc = None; m_n = 0; m_mu = np.zeros(25); m_M2 = np.zeros((25, 25)); rej = {}; t0 = time.time(); tlast = t0; ncert = 0; tcert = 0.0
    cur_inf = info; cur_id = 0; recs = {}; trace = []; complete = False

    def make_rec(z_, inf_, rid):
        global ncert, tcert
        x_, e_ = AC.tx(z_), z_[19:]; tt = time.time(); cs_, cd_ = CE.cert(x_, e_); tcert += time.time() - tt; ncert += 1
        return full_record(x_, e_, inf_, seed*100000 + rid, logL, cs_, cd_)

    def dump():
        pts = []
        for k_ in sorted(recs):
            r_ = dict(recs[k_]); r_['id'] = k_; r_['dwell'] = trace.count(k_); pts.append(r_)
        tmp = fn + '.tmp'
        with open(tmp, 'w') as fh:
            json.dump(clean(dict(ordering=ORDERING, mode='sample', logL=logL, seed=seed, start=si, code=CODE, manifest=MAN, cmin=CMIN, higgs=True, complete=complete,
                       n_prop=n, n_acc=acc, nprop_target=NPROP, store_every_proposals=STORE_PROP, step=step, burn=BURN, acc_post=acc_post, n_post=n_post, n_enter=n_enter, climb_at_end=bool(climb),
                       n_cert=ncert, t_cert=tcert, wall=time.time()-t0, rejects=rej, points=pts, trace=trace,
                       measure=('uniform in z on the region R_L (cheap gate + coarse cutoff); Yukawas in arcsinh(x/1e-6); stored = the current state '
                                'every %d proposals, repeated states carry dwell counts' % STORE_PROP) )),
                      fh, allow_nan=False)
        os.replace(tmp, fn)

    n_enter = None if climb else 0                       # proposal index at which the chain first stands inside the walk target (0: valid from the start, None: never)
    while n < NPROP and time.time() - t0 < wall:
        burn = climb or n < BURN*NPROP
        if Lc is None:                                   # isotropic start-up proposal until a covariance is available
            mask = rng.random(25) < 0.3
            if not mask.any(): mask[rng.integers(25)] = True
            zn = zc + rng.normal(size=25)*SPAN*step*mask
        else:                                            # adaptive-Metropolis proposal: learned covariance (frozen after burn-in), scale `step`
            zn = zc + step*(Lc @ rng.normal(size=25))
        n += 1
        if np.any(zn < LO) or np.any(zn > HI):
            rej['box'] = rej.get('box', 0) + 1; ok = False
        else:
            ok, inf, why = stage_gate(AC.tx(zn), zn[19:], -1.0 if climb else logL)
            if not ok: rej[why] = rej.get(why, 0) + 1
        take = ok
        if ok and climb: take = coarse_reach(inf) >= Lcur                          # until the cutoff is reached only the cutoff is optimised
        nwin += 1
        if take:
            zc = zn; acc += 1; nacc_win += 1; cur_id += 1; cur_inf = inf
            if climb:
                Lcur = coarse_reach(inf); climb = Lcur < logL
                if not climb and n_enter is None: n_enter = n
            if not burn: acc_post += 1
        if not burn:  # Rejected proposals repeat the current state.
            n_post += 1
            if n_post % STORE_PROP == 0 and len(trace) < NMAX:
                if cur_id not in recs: recs[cur_id] = make_rec(zc, cur_inf, cur_id)
                trace.append(cur_id)
        if burn:                                         # running mean/covariance of the chain states (burn-in only)
            m_n += 1; dz = zc - m_mu; m_mu = m_mu + dz/m_n; m_M2 += np.outer(dz, zc - m_mu)
            if m_n >= 300 and m_n % 100 == 0:
                C_ = m_M2/(m_n - 1) + 1e-10*np.diag(SPAN**2)
                try:
                    L_new = np.linalg.cholesky(C_)
                    if Lc is None: step = 2.38/np.sqrt(25)
                    Lc = L_new
                except np.linalg.LinAlgError: pass
        if burn and nwin == 50:
            r_ = nacc_win/50
            if Lc is None: step = float(np.clip(step*(1.3 if r_ > 0.3 else 0.8 if r_ < 0.1 else 1.0), 2e-4, 0.1))
            else: step = float(np.clip(step*(1.2 if r_ > 0.3 else 0.8 if r_ < 0.15 else 1.0), 1e-3, 2.4/np.sqrt(25)*2))
            nwin = nacc_win = 0
        if time.time() - tlast > 120: dump(); tlast = time.time()
    complete = n >= NPROP
    dump()
    print('done logL %g seed %d start %d: %d proposals (%s), %d accepted (post-burn %d/%d), %d store events, %d unique records, %d certs (%.0fs), rejects %s' %
          (logL, seed, si, n, 'complete' if complete else 'INCOMPLETE: wall limit', acc, acc_post, n_post, len(trace), len(recs), ncert, tcert, rej))
