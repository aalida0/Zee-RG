"""Match boundary quartics and check the numerical solution before RG evolution."""
import numpy as np
from zee import matching as M, matching_full as MF

MATCH_TOL = 1e-6; _CACHE = {}


def _key(x, eta, mode, kappa, mu0, g0):
    return (np.asarray(x, float).tobytes(), np.asarray(eta, float).tobytes(), mode, float(kappa), float(np.round(mu0, 9)), tuple(np.round(np.asarray(g0, float), 12)))


def do_match(c, sc, x, eta, mu0, g0, r, mode, kappa, cache=None):
    """matching at (mu0, g0); cached under an immutable key containing the point, mode, kappa, mu0 and the SM couplings"""
    cache = _CACHE if cache is None else cache; key = _key(x, eta, mode, kappa, mu0, g0)
    if key not in cache:
        try:
            if mode == 'ep': m = M.match(c, sc, mu0, tuple(g0[:3]), float(g0[3]), r, kappa=kappa)
            else: m = MF.match_full(c, sc, mu0, tuple(g0[:3]), float(g0[3]), r, prescription=mode.split('-', 1)[1], kappa=kappa)
            m['error'] = None
        except Exception as e:                                         # includes the light-state identification check
            m = dict(c=None, P=None, delta=None, ok=False, resid=float('nan'), error=repr(e))
        cache[key] = m
    return cache[key]


def match_valid(m):
    """None if the matching is usable, else the reason"""
    if m.get('error'): return m['error']
    if not m['ok']: return 'root finder did not converge'
    if not (np.isfinite(m['resid']) and m['resid'] <= MATCH_TOL): return 'residual %.3g > %.1g' % (m['resid'], MATCH_TOL)
    if not (np.all(np.isfinite(m['c'])) and all(np.isfinite(v) for v in m['P'].values())): return 'non-finite matched parameters'
    return None
