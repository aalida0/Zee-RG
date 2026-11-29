"""zee/cubic.py: cubic couplings and two-body scalar widths from the full ten-field potential (no coupling is assumed)."""
import os, sys, numpy as np, pytest
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R); os.environ.setdefault('ZEE_INPUTS', 'modern2026')
from zee import cubic as CU, hgmodel as H, widths as W, dipfull as DF, M_HIGGS

ETA = np.array([3.0, 0.3, 0.4, -0.2, 0.5, 1.0])      # l2, l7, l8, l9, l10, lh


def pt(tb=1.5, MHp=900., M33=1500., u=0.5, l3=0.7, l5=0.5, l6=-0.02, l4=-0.3):
    x = np.zeros(19); x[11] = np.log(tb); x[12] = np.log10(MHp); x[13] = np.log10(M33); x[14] = u; x[15:19] = (l3, l5, l6, l4)
    return H.scalar_sector(x)


def test_higgs_mass_is_pdg2026_in_modern2026():
    if os.environ.get('ZEE_INPUTS') == 'modern2026' and 'ZEE_MH' not in os.environ: assert M_HIGGS == 125.13


def test_spectrum_reproduced_from_the_potential():
    sc = pt(); st, _ = CU.states(CU.quartics(sc, ETA), sc)
    for k, ref in (('h', M_HIGGS), ('H', sc['mH']), ('A', sc['mA']), ('h1', sc['m1']), ('h2', sc['m2'])):
        assert st[k]['m'] == pytest.approx(ref, abs=1e-6)
    assert st['G0']['m'] < 1e-3 and st['Gp']['m'] < 1e-3          # Goldstones (tadpole conditions)


def test_agrees_with_analytic_couplings():
    sc = pt(); c = CU.quartics(sc, ETA); w, st, T = CU.scalar_widths(c, sc)
    raw = DF.charged_trilinears(sc, ETA[1], ETA[2], ETA[4])['raw_h']
    assert w['h2_h1h'] == pytest.approx(W.gamma_h2_h1_h(sc, raw), rel=1e-9)
    assert w['H_hh'] == pytest.approx(W.gamma_Hhh(sc, sc['mH'], M_HIGGS, ETA[1]), rel=1e-9)
    ct = DF.charged_trilinears(sc, ETA[1], ETA[2], ETA[4])
    for S in ('h', 'H'):
        for k, key in enumerate(('h1', 'h2')):
            assert np.sqrt(CU.g2_charged(st, T, S, key, key)) == pytest.approx(abs(ct[S][k])*H.V, rel=1e-9)


def test_cp_forbidden_couplings_vanish():
    rng = np.random.default_rng(3)
    n = 0
    while n < 25:
        sc = pt(tb=np.exp(rng.uniform(-1, 1)), MHp=10**rng.uniform(2, 3), M33=10**rng.uniform(2, 3), u=rng.uniform(0, .99), l3=rng.uniform(-3, 3),
                l5=rng.uniform(-3, 3), l6=rng.uniform(-.1, .1), l4=rng.uniform(-3, 3))
        if sc['pen'] > 0: continue
        n += 1
        e = rng.uniform(-3, 3, 6); e[5] = abs(e[5]) + .1; st, T = CU.states(CU.quartics(sc, e), sc)
        scale = abs(T).max()
        assert abs(CU.g_neutral(st, T, 'A', 'h', 'H')) < 1e-9*scale                   # A h H
        for i, j in (('h1', 'h1'), ('h1', 'h2'), ('h2', 'h2')): assert CU.g2_charged(st, T, 'A', i, j) < (1e-9*scale)**2   # A h_i+ h_j-: A couples to G+ and h-, not H+
        assert CU.g2_charged(st, T, 'A', 'h1', 'h1') < (1e-9*scale)**2                # A h_i+ h_i-
        assert abs(CU.g_neutral(st, T, 'H', 'h', 'A')) < 1e-9*scale


def test_open_channels_follow_kinematics():
    sc = pt(MHp=900., M33=1500.); w, _, _ = CU.scalar_widths(CU.quartics(sc, ETA), sc)
    assert w['H_AA'] == 0.0 and w['H_h1h1'] == 0.0 and 'h2_h1A' not in w     # closed / absent
    assert w['h2_h1h'] > 0
    rng = np.random.default_rng(11)
    for _ in range(4000):                        # a physical point with H -> h1+ h1- open
        sc2 = pt(tb=1.5, MHp=rng.uniform(120, 300), M33=rng.uniform(150, 500), u=rng.uniform(.5, .95), l3=rng.uniform(-1, 1), l5=rng.uniform(0, 3.5), l6=-0.02, l4=rng.uniform(-1, 3.5))
        if sc2['pen'] == 0 and sc2['m1'] < sc2['mH']/2.2: break
    w2, _, _ = CU.scalar_widths(CU.quartics(sc2, ETA), sc2)
    assert sc2['pen'] == 0 and w2['H_h1h1'] > 0 and w2['H_hh'] > 0


def test_h2_to_h1_Z_width_from_the_gauge_coupling():
    """h2+ -> h1+ Z: the Z h1+ h2- vertex is (g/2c_W) s c (the photon-like parts cancel because both states have Q = 1; H+ has T3 = 1/2, the singlet 0):
    (g/c_W)[-sc(1/2 - s_W^2) - sc s_W^2] = -(g/2c_W) sin(phi) cos(phi).  The code's width must follow, vanish below threshold and be part of the total."""
    from zee import chargedbr as CB, V_EW
    MW, MZ = 80.379, 91.1876; G2 = 2*MW/V_EW; gZ = G2/(2*MW/MZ)
    sc = pt(MHp=400., M33=900., u=0.6)
    m1, m2, ph = sc['m1'], sc['m2'], sc['phi']
    ref = (gZ*np.sin(ph)*np.cos(ph))**2*CU.lam_k(m2**2, m1**2, MZ**2)**1.5/(16*np.pi*m2**3*MZ**2)
    assert m2 > m1 + MZ and ref > 0
    assert CB._svw(m2, m1, MZ, gZ*np.sin(ph)*np.cos(ph)) == pytest.approx(ref, rel=1e-12)
    assert CB._svw(m1 + 0.5*MZ, m1, MZ, gZ*np.sin(ph)*np.cos(ph)) == 0.0
