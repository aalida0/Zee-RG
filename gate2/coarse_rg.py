"""Coarse scalar consistency scale used by the chain."""
import numpy as np
from zee import rgfast2, bfb2, vac
BFB_TOL = 1e-6  # A margin this close to zero is numerically unresolved.
SC = np.log(10.0**np.arange(3, 16.01, 1.0)); CM = 4*np.pi
def _bfb(c):
    """scan-level BFB margin: coarse grid, refined on the fine grid only when the coarse margin is small"""
    v = bfb2.min_vred(c, refine=0, coarse=True)
    return v if v > 0.02 else bfb2.min_vred(c, refine=2)
def lam_valid(c, t0, r, status=False):
    """Search score: log10 of the largest scale (<=1e16) up to which couplings stay < 4 pi, unitarity holds and the quartic
    form stays bounded from below, on the grid SC. Failed candidates return log10(last good scale) minus a penalty so the
    local search sees a gradient. Fails closed: an integration that stops without a perturbativity event, returns nothing
    or produces non-finite couplings scores the last good scale (never the endpoint); status=True also returns the reason.
    This is a discovery heuristic (decade-spaced BFB/unitarity samples, so a crossing between samples is seen only at the next one; the running top Yukawas y_t and rho_t = r y_t are tested by a terminal event, 'yukawa'); the fine-grid matched validation is in gate2/yukawa_run.py."""
    def ret(v, why): return (v, why) if status else v
    if not np.all(np.isfinite(c)): return ret(-99.0, 'nonfinite')
    um = vac.unit_max(c)
    if um > 8*np.pi: return ret(np.log10(np.exp(t0)) - 1.0 - (um - 8*np.pi)/8, 'unitarity@start')
    v0 = bfb2.min_vred(c, refine=2)
    if v0 < 0: return ret(np.log10(np.exp(t0)) + max(5*v0, -3.0) - 1.0, 'BFB@start')
    if abs(r)*0.88 > np.sqrt(4*np.pi): return ret(np.log10(np.exp(t0)) - 1.0, 'yukawa@start')           # rho_t = r y_t(mu_0) already non-perturbative at the boundary
    t1 = np.log(1e16); ts = SC[SC > t0]
    s = rgfast2.run(c, t0, t1=t1, cmax=CM, scales=ts if len(ts) else None, r=r)
    evs = [e_ for e_ in (s.t_events or [])]; ev = evs[0] if len(evs) > 0 else []; evy = evs[1] if len(evs) > 1 else []
    if s.status == -1: lim, why = None, 'integration'
    elif len(ev) or len(evy):
        lim, why = (ev[0], 'perturbativity') if (len(ev) and (not len(evy) or ev[0] <= evy[0])) else (evy[0], 'yukawa')
    elif s.status == 0: lim, why = t1, 'none'
    else: lim, why = None, 'integration'
    best = t0; Y = np.asarray(s.y)
    for t, zz in zip(s.t, Y.T if Y.size else []):
        if lim is not None and t > lim: break
        if not np.all(np.isfinite(zz)): return ret(np.log10(np.exp(best)) - 0.5, 'nonfinite')
        if vac.unit_max(zz[4:]) > 8*np.pi: return ret(np.log10(np.exp(best)) - 0.25, 'unitarity')
        v = _bfb(zz[4:])
        if v < 0: return ret(np.log10(np.exp(best)) + max(5*min(v, 0), -3.0) - 0.5, 'BFB')
        best = t
    if lim is None: return ret(np.log10(np.exp(best)) - 0.5, why)      # solver failure: last checked scale, penalised
    return ret(np.log10(np.exp(lim)), why)
