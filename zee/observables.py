"""Lepton inputs and the Higgs LFV branching ratio used in the fit."""
import numpy as np

from . import V_EW
from .neutrino import d_matrix

ALPHA = 1.0 / 137.035999
GF = 1.1663788e-5            # GeV^-2
from . import M_HIGGS as M_H
GAMMA_H_SM = 4.07e-3         # GeV
BR_TAU_LNUNU = {0: 0.1782, 1: 0.1739}  # tau -> e nu nu, mu nu nu
M_LEP = np.array([0.51099895e-3, 0.1056583755, 1.77686])


def higgs_lfv_width(i, j, D, c_ba, m_h=M_H):
    """Gamma(h -> l_i^- l_j^+) + conjugate = m_h/(8 pi) (|y_ij|^2 + |y_ji|^2)  (HG eq. 3.48),
    with y = c_{beta-alpha} D / sqrt(2) the h coupling in -L = y_ij lbar_Li l_Rj h + h.c.
    (massless final leptons). Depends only on |D_ij|^2 + |D_ji|^2, so the
    D vs D^dagger ambiguity of the paper convention drops out.
    """
    y = c_ba * np.asarray(D) / np.sqrt(2.0)
    return m_h / (8.0 * np.pi) * (abs(y[i, j]) ** 2 + abs(y[j, i]) ** 2)


def higgs_lfv_br(i, j, Y2, tan_beta, c_ba, m_lep=M_LEP, v=V_EW):
    """Br(h -> l_i l_j) over the model total width: Gamma_SM (flavour-diagonal modes at their SM values: the c_{beta-alpha} correction of the h couplings is O(c_ba tb) and
    is taken by HiggsTools in the gate) plus ALL three off-diagonal lepton channels, so that a point with several large LFV couplings does not under-count the denominator."""
    D = d_matrix(m_lep, Y2, tan_beta, v)
    g = higgs_lfv_width(i, j, D, c_ba)
    tot = sum(higgs_lfv_width(a, b, D, c_ba) for a, b in ((0, 1), (0, 2), (1, 2)))
    return g / (GAMMA_H_SM + tot)
