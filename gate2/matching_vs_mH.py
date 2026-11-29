"""Heavy-mass behaviour of the one-loop matching (pre-scan item: kinetic mixing vs potential correction).
A benchmark point is carried to larger scalar masses by shifting log10 M_H+ and log10 M_33 together (tan(beta), the Yukawas, mu/(MHp M33) and the quartics fixed), which moves m_H over 0.5-20 TeV;
for each matching prescription (ep; full-{sym,min,max}; full-hpole-{sym,min,max}) the shift of lambda_6 and the induced shift of c_{beta-alpha} = -lambda_6 v^2/(m_H^2 - m_h^2) are recorded.
Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/matching_vs_mH.py POINT.json KEY OUT.json"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
import bench, matched_scales as MS
from zee import hgmodel as H
MODES = ['ep', 'full-sym', 'full-min', 'full-max', 'full-hpole-sym', 'full-hpole-min', 'full-hpole-max']
V = 246.21965


def run(x0, eta, shifts, dump=None, traj='both'):
    out = []
    for d in shifts:
        x = np.array(x0, float); x[12] += d; x[13] += d
        if traj == 'fixmu': x[14] = x0[14] * 10 ** (-2 * d)        # mu = sqrt2 u M_H+ M33 / v held fixed
        elif traj == 'fixmuM': x[14] = x0[14] * 10 ** (-d)         # mu / M held fixed
        sc, c = bench.coup(x, eta)
        if sc['pen'] != 0: out.append(dict(shift=d, skipped='penalty')); continue
        r = -sc['tb']; mu0 = max(172.5, min(sc['m1'], sc['mA'], sc['mH'])); g0 = bench.sm_run(mu0)
        rec = dict(shift=float(d), mH=float(sc['mH']), mA=float(sc['mA']), mHp=float(sc['m2']), cba0=float(sc['cba']), lam6=float(c[5]), u=float(x[14]), mu=float(sc['mu']), mu2_over_16pi2m2=float(sc['mu'] ** 2 / (16 * np.pi ** 2 * min(sc['m1'], sc['mA'], sc['mH']) ** 2)), modes={})
        for mode in MODES:
            m = MS.do_match(c, sc, x, eta, mu0, g0, r, mode, 1.0, {})
            why = MS.match_valid(m)
            if why: rec['modes'][mode] = dict(fail=why); continue
            l6 = float(m['c'][5]); dl6 = l6 - float(c[5]); dm = sc['mH']**2 - H.MH**2
            rec['modes'][mode] = dict(dl6=dl6, rel=dl6 / max(abs(c[5]), 1e-12), dc=-dl6 * V**2 / dm if dm > 0 else None, dl1=float(m['c'][0] - c[0]), dl4=float(m['c'][3] - c[3]), dl5=float(m['c'][4] - c[4]), resid=float(m['resid']))
        out.append(rec)
        if dump: json.dump(dict(point=list(map(float, x0)), traj=traj, rows=out), open(dump, 'w'), indent=1)
        print(rec['mH'], {k: (round(v.get('dl6', np.nan), 4) if 'fail' not in v else 'F') for k, v in rec['modes'].items()}, flush=True)
    return out


if __name__ == '__main__':
    d = json.load(open(sys.argv[1]))[sys.argv[2]]; shifts = [float(s) for s in (sys.argv[4].split(',') if len(sys.argv) > 4 else '0,0.3,0.6,0.9,1.2')]
    json.dump(dict(point=d['x'], rows=run(d['x'], d['eta'], shifts, sys.argv[3], sys.argv[5] if len(sys.argv) > 5 else 'both')), open(sys.argv[3], 'w'), indent=1)
