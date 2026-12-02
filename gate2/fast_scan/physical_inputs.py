"""Physical-coordinate chart for the scalar block of the 19-x representation (x[11..18]).
Physical inputs: m1, m2 (charged eigenmasses, m1<=m2), mH, dHA=(mH^2-mA^2)/v^2, tanb, c=cos(beta-alpha), phi, lam3.
Canonical block: x[11]=ln tb, x[12]=log10 M_H+, x[13]=log10 M33, x[14]=u, x[15]=lam3, x[16]=lam5, x[17]=lam6, x[18]=lam4.
Conventions are those of zee.hgmodel.scalar_sector (h1+ = cos(phi) H+ + sin(phi) h+, s=sqrt(1-c^2)>0 branch).
Domain violations return None with a reason; nothing is clipped."""
import numpy as np
from zee import hgmodel as H

V, MH = H.V, H.MH


def to_canonical(m1, m2, mH, dHA, tb, c, phi, lam3):
    """Return (x_scalar[8], None) or (None, reason)."""
    if not (m1 > 0 and m2 >= m1): return None, "mass_order"
    if not mH > MH: return None, "mH<=mh"
    if abs(c) >= 1: return None, "c"
    mA2 = mH**2 - dHA * V**2
    if not mA2 > 0: return None, "mA2<=0"
    s = np.sqrt(1 - c * c)
    MHp2 = m1**2 * np.cos(phi)**2 + m2**2 * np.sin(phi)**2
    M332 = m1**2 * np.sin(phi)**2 + m2**2 * np.cos(phi)**2
    mu = (m2**2 - m1**2) * np.sin(2 * phi) / (np.sqrt(2) * V)
    u = mu * V / (np.sqrt(2) * np.sqrt(MHp2 * M332))
    lam5 = (mH**2 - mA2 - c * c * (mH**2 - MH**2)) / V**2
    lam6 = -(mH**2 - MH**2) * s * c / V**2
    lam4 = lam5 + 2 * (mA2 - MHp2) / V**2
    return np.array([np.log(tb), 0.5 * np.log10(MHp2), 0.5 * np.log10(M332), u, lam3, lam5, lam6, lam4]), None


def from_canonical(x):
    """Physical coordinates (m1, m2, mH, dHA, tb, c, phi, lam3) of a canonical x via the repository scalar_sector."""
    sc = H.scalar_sector(x)
    return dict(m1=sc["m1"], m2=sc["m2"], mH=sc["mH"], dHA=(sc["mH"]**2 - sc["mA"]**2) / V**2, tb=sc["tb"], c=sc["cba"], phi=sc["phi"], lam3=sc["lam3"]), sc
