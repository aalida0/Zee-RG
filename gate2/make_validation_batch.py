"""Candidate set and condor batch for the pilot's matched validation (V5: 100-200 distinct validated candidates, accepted and screen-rejected strata).
Usage: python3 -W ignore gate2/make_validation_batch.py PILOT_OUT_DIR CAND_DIR [NACC=100] [NREJ=100] [LOGL=10]
Writes CAND_DIR/cand_acc_XXX.json / cand_rej_XXX.json ({x, eta, stratum, screen, logL, src}) and condor/validate_pilot.sub (one job per candidate, ep + full-hpole-sym, 13 variants + tree; --skip yukawa,vacuum).
Rejected stratum: neighbours of accepted states that the chain gate rejects ONLY because of the coarse cutoff (coarse reach in [logL-1.5, logL))."""
import sys, os, json, glob, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
if __name__ == '__main__':
    pdir, cdir = sys.argv[1], sys.argv[2]; NA = int(sys.argv[3]) if len(sys.argv) > 3 else 100; NR = int(sys.argv[4]) if len(sys.argv) > 4 else 100; logL = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
    import campaign as C
    os.makedirs(cdir, exist_ok=True); rng = np.random.default_rng(9); acc = []; rej = []; seen = set()
    for f in sorted(glob.glob(os.path.join(pdir, 'camp_*.json'))):
        d = json.load(open(f))
        if d['mode'] != 'sample' or d['logL'] < logL: continue
        for p in d['points']:
            if p['final_status'] != 'PASS': continue
            k = tuple(np.round(p['x'], 6))
            if k in seen: continue
            seen.add(k); acc.append(dict(x=p['x'], eta=p['eta'], stratum='accepted', screen=p['cert']['min'], logL=d['logL'], src=os.path.basename(f)))
    rng.shuffle(acc); acc = acc[:NA]
    for a in acc:                                                     # neighbours rejected only by the coarse cutoff
        if len(rej) >= NR: break
        z0 = np.concatenate([C.tz(np.array(a['x'])), a['eta']]); got = 0
        for _ in range(80):
            zn = z0 + 0.05*C.SPAN*rng.normal(size=25)*(rng.random(25) < 0.3)
            if np.any(zn < C.LO) or np.any(zn > C.HI): continue
            ok, info, why = C.stage_gate(C.tx(zn), zn[19:], a['logL'], rescaled=True)
            if not ok and why == 'cutoff' and 'Lf' in info and a['logL'] - 1.5 <= C.coarse_reach(info) < a['logL']:
                rej.append(dict(x=[float(v) for v in C.tx(zn)], eta=[float(v) for v in zn[19:]], stratum='screen_rejected', screen=float(C.coarse_reach(info)), logL=a['logL'], src=a['src'])); got += 1
                if got >= 2 or len(rej) >= NR: break
    names = []
    for kind, L_ in (('acc', acc), ('rej', rej)):
        for i, c in enumerate(L_):
            n = 'cand_%s_%03d.json' % (kind, i); json.dump(c, open(os.path.join(cdir, n), 'w')); names.append(n)
    print('accepted', len(acc), 'rejected', len(rej))
    sub = ("universe = vanilla\nexecutable = validate_job.sh\narguments = $(cand)\nenvironment = \"RUN_ID=v5pilot\"\noutput = $ENV(HOME)/zee_env/logs/val.out.$(Cluster).$(Process)\nerror = $ENV(HOME)/zee_env/logs/val.err.$(Cluster).$(Process)\n"
           "log = $ENV(HOME)/zee_env/logs/val.log\nshould_transfer_files = YES\nwhen_to_transfer_output = ON_EXIT\ntransfer_input_files = validate_job.sh\n+queue = \"long\"\nrequest_cpus = 1\nrequest_memory = 3GB\nrequest_disk = 2GB\n")
    open(os.path.join(ROOT, 'condor', 'validate_pilot.sub'), 'w').write(sub + ''.join('cand = %s\nqueue\n' % n for n in names))
