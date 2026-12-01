"""Bounded reference polish with BFB, unitarity and flavour penalties."""
import os
import numpy as np
import accept as AC
from zee import hgmodel as H, bfb2, flavour as FL, vac

from scan_order import ordering as scan_ordering
ORD = scan_ordering()   # mass ordering of the fit (NO default; IO for the ordering difference)
EB = AC.ETA_MAX
LO = np.append(H.LO, -AC.SQ4PI)[:19].copy(); HI = np.append(H.HI, AC.SQ4PI)[:19].copy(); LO[:11] = -AC.ZM; HI[:11] = AC.ZM
XS = np.maximum(HI - LO, 1e-3)*0.1; XS[:11] = 1.0

VMARGIN = 0.02; W = 30.0
ETA = lambda w: np.array([w[3], w[0], w[1], w[4], w[2], w[5]])   # free quartics (l2, l7, l8, l9, l10, lh): l2, l9, lh enter only the vacuum/RG conditions, not chi2_acc


def run(a):
    seed, z0, w0 = a
    def resid(p):
        x = AC.tx(p[:19]); eta = ETA(p[19:]); e = H.evaluate(list(x), ORD, eta=eta); c = AC.quartics(e['sc'], eta)
        v = bfb2.min_vred(c, refine=2); um = vac.unit_max(c); bp = FL.bsg_pull(e['sc'])
        extra = [W * max(0.0, VMARGIN - v), W * max(0.0, um - 7.5 * np.pi) / 8, W * max(0.0, abs(bp) - 0.95 * FL.BSG_NSIGMA)]
        return np.concatenate([e['res_acc'], extra])
    try:
        from scipy.optimize import least_squares
        r = least_squares(resid, np.concatenate([z0, w0]), bounds=(np.concatenate([LO, [-EB] * 3 + [-EB, -EB, 0.0]]), np.concatenate([HI, [EB] * 6])),
                          max_nfev=int(os.environ.get('NFEV', 250)), x_scale=np.concatenate([XS, [0.5] * 6]))
        x = AC.tx(r.x[:19]); eta = ETA(r.x[19:]); e = H.evaluate(list(x), ORD, eta=eta)
        return dict(seed=seed, chi2=float(e['chi2_acc']), x=x.tolist(), eta=eta.tolist())
    except Exception as ex:
        return dict(seed=seed, chi2=float('inf'), err=str(ex))
