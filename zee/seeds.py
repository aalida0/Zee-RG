"""Neutrino-informed seed generator for the Yukawa block.  SEEDS ONLY: the sampler (and its target) are unchanged; a seed is a starting point that must still pass the full acceptance.

The leading Zee neutrino mass matrix (HG Eqs. 2.30-2.31) is AFFINE in the doublet Yukawas Y2 at fixed f, tan(beta) and the charged-scalar sector:  M_nu(Y2) = M_0 + sum_k y_k M_k  with the nine real
parameters y of the texture (Y2^{e tau} real, four complex entries).  A target M* = U* diag(m) U^dagger is built from a PMNS matrix drawn from the oscillation data (mass-scale m_lightest and the two
Majorana phases free), and y is obtained by real linear least squares over the six independent complex entries.  The oscillation chi^2 of the resulting M_nu(y) is then evaluated exactly."""
import numpy as np
from . import neutrino as N, hgmodel as H


def pmns(s12sq, s13sq, s23sq, delta_deg, a21=0.0, a31=0.0):
    s12, c12 = np.sqrt(s12sq), np.sqrt(1 - s12sq); s13, c13 = np.sqrt(s13sq), np.sqrt(1 - s13sq); s23, c23 = np.sqrt(s23sq), np.sqrt(1 - s23sq); d = np.deg2rad(delta_deg)
    U = np.array([[c12 * c13, s12 * c13, s13 * np.exp(-1j * d)],
                  [-s12 * c23 - c12 * s23 * s13 * np.exp(1j * d), c12 * c23 - s12 * s23 * s13 * np.exp(1j * d), s23 * c13],
                  [s12 * s23 - c12 * c23 * s13 * np.exp(1j * d), -c12 * s23 - s12 * c23 * s13 * np.exp(1j * d), c23 * c13]], complex)
    return U @ np.diag([1.0, np.exp(0.5j * a21), np.exp(0.5j * a31)])


def target(rng, m_light_eV, osc):
    """target Majorana matrix [GeV] for NO with oscillation parameters drawn from the (Gaussian) data"""
    g = lambda k: osc[k][0] + osc[k][1] * rng.standard_normal()
    s12, s13, s23 = g('s12'), g('s13'), g('s23'); dm21, dm3 = g('dm21'), g('dm3'); d = rng.uniform(0, 360)
    m1 = m_light_eV; m2 = np.sqrt(m1**2 + dm21); m3 = np.sqrt(m1**2 + dm3)
    U = pmns(s12, s13, s23, d, *rng.uniform(0, 2 * np.pi, 2))
    return (U.conj() @ np.diag([m1, m2, m3]) @ U.conj().T) * 1e-9


def _y_to_Y(y):
    Y = np.zeros((3, 3), complex); Y[0, 2] = y[0]; Y[2, 2] = y[1] + 1j * y[2]; Y[2, 1] = y[3] + 1j * y[4]; Y[2, 0] = y[5] + 1j * y[6]; Y[1, 2] = y[7] + 1j * y[8]
    return Y


def design(f, sc):
    """affine map y (9 real) -> M_nu: returns (M0, [M_k])"""
    mk = lambda y: N.mnu_hg_leading(f, H.M_LEP, _y_to_Y(y), sc['tb'], sc['m1'], sc['m2'], sc['mu'])
    M0 = mk(np.zeros(9)); return M0, [mk(np.eye(9)[k]) - M0 for k in range(9)]


IU = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]


def invert(f, sc, Mstar, ybox=0.1):
    M0, Ms = design(f, sc)
    vec = lambda M: np.concatenate([[M[i, j].real for i, j in IU], [M[i, j].imag for i, j in IU]])
    A = np.stack([vec(M) for M in Ms], 1); b = vec(Mstar) - vec(M0)
    sc_ = np.maximum(np.abs(A).max(0), 1e-300); y = np.linalg.lstsq(A / sc_, b, rcond=None)[0] / sc_
    return y, bool(np.abs(y).max() <= ybox)


def osc_chi2(M, ordering='NO'):
    o = N.oscillation_observables(M, ordering); t = H.OSC[ordering]
    dd = (o['delta_deg'] - t['d'][0] + 180.) % 360. - 180.
    r = [(o['s12sq'] - t['s12'][0]) / t['s12'][1], (o['s13sq'] - t['s13'][0]) / t['s13'][1], (o['s23sq'] - t['s23'][0]) / t['s23'][1],
         (o['dm21_eV2'] - t['dm21'][0]) / t['dm21'][1], (o['dm3l_eV2'] - t['dm3'][0]) / t['dm3'][1], dd / t['d'][1]]
    return float(np.sum(np.square(r))), float(np.sum(o['masses_eV']))


def seeds(f, sc, rng, n=64, ordering='NO', ybox=0.1, mmax_eV=0.08):
    """n target draws -> inverted Yukawas; returns a list of dicts sorted by oscillation chi^2 (only points inside the Yukawa box)"""
    out = []
    for _ in range(n):
        Mst = target(rng, rng.uniform(0.0, mmax_eV / 3), H.OSC[ordering]); y, ok = invert(f, sc, Mst, ybox)
        if not ok: continue
        M = N.mnu_hg_leading(f, H.M_LEP, _y_to_Y(y), sc['tb'], sc['m1'], sc['m2'], sc['mu'])
        try: c, sm = osc_chi2(M, ordering)
        except Exception: continue
        out.append(dict(y=y.tolist(), chi_osc=c, sum_m=sm))
    return sorted(out, key=lambda r: r['chi_osc'])
