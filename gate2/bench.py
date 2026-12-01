"""Boundary couplings and one-loop SM running for the RG checks."""
import sys, numpy as np
_R = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
sys.path.insert(0, _R)
from scipy.integrate import solve_ivp
from zee import hgmodel as H
from accept import quartics
SM_MT = (0.3583, 0.6478, 1.1666, 0.9369)   # MSbar g', g, g_s, y_t at m_t = 172.5 GeV (Buttazzo et al. 2013)
def sm_run(mu, start=None):
    """one-loop SM running of (g', g, g_s, y_t) from m_t to mu (start = alternative inputs at m_t for sensitivity checks)"""
    def f(t, z):
        g1, g2, g3, yt = z; k = 1/(16*np.pi**2)
        return [k*41/6*g1**3, -k*19/6*g2**3, -k*7*g3**3, k*yt*(4.5*yt**2 - 8*g3**2 - 2.25*g2**2 - 17/12*g1**2)]
    return solve_ivp(f, (np.log(172.5), np.log(mu)), SM_MT if start is None else start, rtol=1e-10, atol=1e-12).y[:, -1]
def coup(x, eta):
    sc = H.scalar_sector(list(x))
    return sc, quartics(sc, eta)
