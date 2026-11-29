"""General Zee model: tree-level scalar sector and one-loop neutrino masses.

Conventions follow Herrero-Garcia, Ohlsson, Riad, Wiren (HG), JHEP 04 (2017) 130,
arXiv:1701.05345: -L = Lbar (Y1^dag Phi1 + Y2^dag Phi2) e_R + (Ltilde-bar f L) h^+ + h.c.,
f antisymmetric. Equation numbers in docstrings refer to that paper.
"""
V_EW = 246.21965  # GeV, same value as used in the Zee-Pheno repository
import os as _os
# Higgs-boson mass: single source for the whole code.  ZEE_INPUTS=modern2026 uses the PDG 2026 average 125.13 +- 0.11 GeV (S = 1.5,
# Takahashi et al., Int. J. Mod. Phys. A 41, 2630011 (2026)); the legacy sets keep 125.5 (HG reproduction, archived campaign).  ZEE_MH overrides.
M_HIGGS = float(_os.environ.get("ZEE_MH", 125.13 if _os.environ.get("ZEE_INPUTS", "hg") == "modern2026" else 125.5))
