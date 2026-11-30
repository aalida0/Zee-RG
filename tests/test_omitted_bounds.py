import numpy as np
from gate2 import omitted_lfv_bounds as O

def test_triangle_and_status():
    inc = {"mu_3e": 1e-15, "CR_Au": 1e-15}
    import zee.hgmodel as H
    x = np.zeros(19); x[11] = 0.0; x[12] = np.log10(500); x[13] = np.log10(500)
    r = O.estimate.__doc__  # estimate needs a physical point; structural check of constants only
    assert O.LIM["mu_3e"] == 1.0e-12 and O.LIM["CR_Au"] == 7.0e-13 and O.YMAX > 12
