"""Production neutral-scalar one-loop dipole (large-mass logarithm, zee/dipfull 'n1') against the independent numerical one-loop of gate2/dipole_xcheck.neutral_loop (exact in m_k/m_phi,
m_I, m_J), for the neutral couplings of the R_screen witness with the heavy neutral masses scanned through the region where the h, H, A contributions cancel.
Absolute and relative errors of A_L, A_R (GeV^-2... in the 3x3 [J, I] convention of dipfull) and of the resulting Br(mu->e gamma), Br(tau->mu gamma), Br(tau->e gamma), evaluated at the minimum.
Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/log_vs_exact.py OUT.json"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
from zee import hgmodel as H, dipfull as DF
import dipole_xcheck as XC
M = DF.M
if __name__ == '__main__':
    W = json.load(open(os.path.join(ROOT, 'results', 'v2', 'witness_gate_record.json'))); x = np.array(W['x']); eta = np.array(W['eta'])
    e = H.evaluate(list(x), 'NO', eta=eta); sc = e['sc']; f, Y = H.unpack(x); Lam, Dd = H.lepton_couplings(Y, sc)
    Z3 = np.zeros((3, 3), complex); rows = []
    for fac in np.geomspace(0.4, 6.0, 28):
        mass = {'h': H.MH, 'H': sc['mH'] * fac, 'A': sc['mA'] * fac}
        P = DF.amplitudes(Lam, mass, Z3, Z3, sc, {'h': (0, 0), 'H': (0, 0)}, parts=True)[2]['n1']
        AL = np.zeros((3, 3), complex); AR = np.zeros((3, 3), complex); res = 0.0
        for p in Lam:
            a, b, r = XC.neutral_loop(Lam[p], mass[p], M); AL += a; AR += b; res = max(res, r)
        row = dict(fac=float(fac), mH=mass['H'], mA=mass['A'], fit_residual=float(res))
        for nm, (j, i) in {'mu_e': (0, 1), 'tau_mu': (1, 2), 'tau_e': (0, 2)}.items():
            ap, ae = np.array([P[0][j, i], P[1][j, i]]), np.array([AL[j, i], AR[j, i]])
            row[nm] = dict(abs_err=float(np.max(abs(ap - ae))), rel_err=float(np.max(abs(ap - ae)) / max(np.max(abs(ae)), 1e-300)), A_exact=float(np.sqrt(np.sum(abs(ae)**2))), A_log=float(np.sqrt(np.sum(abs(ap)**2))))
        rows.append(row)
    for nm in ('mu_e', 'tau_mu', 'tau_e'):
        k = int(np.argmin([r[nm]['A_exact'] for r in rows]))
        print(nm, 'min |A_exact| at fac=%.2f: exact %.3e  log %.3e  abs err %.2e (rel %.2e);  max rel err over the scan %.2e' % (rows[k]['fac'], rows[k][nm]['A_exact'], rows[k][nm]['A_log'], rows[k][nm]['abs_err'], rows[k][nm]['rel_err'], max(r[nm]['rel_err'] for r in rows)))
    json.dump(dict(rows=rows, note='neutral one-loop only; production = large-mass logarithm'), open(sys.argv[1], 'w'), indent=1)
