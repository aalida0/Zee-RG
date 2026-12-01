"""Signed Yukawa coordinates and parameter bounds for the reference search."""
import numpy as np
from zee import hgmodel as H
import accept as AC
from scan_order import ordering as scan_ordering
ORD = scan_ordering()   # mass ordering of the fit (NO default; IO for the ordering difference)
S0 = 1e-6; ZM = np.arcsinh(AC.FMAX/S0); SQ = np.sqrt(4*np.pi); EB = AC.ETA_MAX
LO = np.append(H.LO, -SQ)[:19].copy(); HI = np.append(H.HI, SQ)[:19].copy(); LO[:11] = -ZM; HI[:11] = ZM
tx = lambda z: np.concatenate([S0*np.sinh(z[:11]), z[11:19]])
tz = lambda x: np.concatenate([np.arcsinh(np.clip(np.asarray(x[:11], float), -AC.FMAX, AC.FMAX)/S0), np.asarray(x[11:19], float)])
XS = np.maximum(HI - LO, 1e-3)*0.1; XS[:11] = 1.0
