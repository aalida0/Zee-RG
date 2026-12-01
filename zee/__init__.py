"""General Zee model: tree-level scalar sector and one-loop neutrino masses.

Conventions follow Herrero-Garcia, Ohlsson, Riad, Wiren (HG), JHEP 04 (2017) 130,
arXiv:1701.05345: -L = Lbar (Y1^dag Phi1 + Y2^dag Phi2) e_R + (Ltilde-bar f L) h^+ + h.c.,
f antisymmetric. Equation numbers in docstrings refer to that paper.
"""
V_EW = 246.21965  # GeV, same value as used in the Zee-Pheno repository
from pathlib import Path
import json

INPUT = Path(__file__).resolve().parents[1] / "input"
EXPERIMENT = json.loads((INPUT / "experimental.json").read_text())
M_HIGGS = 125.13  # GeV, modern2026
