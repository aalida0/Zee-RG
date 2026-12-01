import numpy as np
from gate2.inverse_starts import DM21, DM31_NO, DM32_IO, masses


def test_inversion_uses_the_ordering_specific_atmospheric_splitting():
    for order in ("NO", "IO"):
        m1, m2, m3 = masses(order, 0.015)
        assert np.isclose(m2**2 - m1**2, DM21, rtol=1e-12, atol=0)
        dm_atm = m3**2 - (m1**2 if order == "NO" else m2**2)
        assert np.isclose(dm_atm, DM31_NO if order == "NO" else -DM32_IO)
