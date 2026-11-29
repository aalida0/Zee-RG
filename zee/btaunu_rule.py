"""Frozen acceptance rule for B+ -> tau+ nu (V5 P0.2).

Measured: B(B+ -> tau+ nu) = (1.09 +- 0.24) x 10^-4 (PDG 2024 / HFLAV average, scale factor 1.2 already in the error).
SM: B = G_F^2 m_B m_tau^2/(8 pi) (1 - m_tau^2/m_B^2)^2 f_B^2 |V_ub|^2 tau_B,  f_B = 190.0 +- 1.3 MeV (FLAG, N_f = 2+1+1; also the value used by Belle II),
tau_B = 1.638 ps, |V_ub| in the envelope [3.42, 4.06] x 10^-3 spanned by the exclusive and the inclusive determinations (the tension is not resolved,
so neither is preferred and the SM prediction is a band, not a point).  B->tau nu itself is not used to fix V_ub.
A point is compatible if there is a |V_ub| in the envelope (and f_B within 1 sigma) such that R B_SM lies within 2 sigma of the measurement, with
R = Br/Br_SM from zee.hgmodel.btaunu_ratio.  This gives a window R in [R_MIN, R_MAX], computed below from these inputs."""
import numpy as np

GF, MB, MTAU = 1.1663788e-5, 5.27934, 1.77686
TAU_B = 1.638e-12 / 6.582119569e-25     # GeV^-1
BR_EXP, SIG_EXP, NSIG = 1.09e-4, 0.24e-4, 2.0
FB, DFB = 0.1900, 0.0013
VUB_LO, VUB_HI = 3.42e-3, 4.06e-3


def br_sm(vub, fb=FB):
    return GF**2 * MB * MTAU**2 / (8 * np.pi) * (1 - MTAU**2 / MB**2) ** 2 * fb**2 * vub**2 * TAU_B


R_MIN = (BR_EXP - NSIG * SIG_EXP) / br_sm(VUB_HI, FB + DFB)
R_MAX = (BR_EXP + NSIG * SIG_EXP) / br_sm(VUB_LO, FB - DFB)


def btaunu_ok(r):
    return bool(R_MIN <= r <= R_MAX)
