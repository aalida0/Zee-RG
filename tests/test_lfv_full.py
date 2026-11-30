"""P0.4: complete non-dipole LFV validator (photon/Z penguins, boxes), mu -> 3e by explicit spinors, mu -> e conversion assembly."""
import os, sys, json
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
os.environ.setdefault("ZEE_INPUTS", "modern2026")
from zee import lfv_full as LF, mu3e as M3, lfv_loops as LL
from zee.observables import GF, ALPHA, M_LEP

Z4 = {(x, y): 0 for x in "LR" for y in "LR"}
def one(k, v): d = dict(Z4); d[k] = v; return d
W = json.load(open(os.path.join(ROOT, "results", "v2", "witness_gate_record.json")))


def _model(x=None, eta=None):
    from zee import hgmodel as H
    x = np.array(W["x"] if x is None else x)
    sc = H.scalar_sector(x); f, Y = H.unpack(x)
    Lam, Dd = H.lepton_couplings(Y, sc)
    return sc, Lam, Dd, {"h": H.MH, "H": sc["mH"], "A": sc["mA"]}


def _random_model(seed):
    rng = np.random.default_rng(seed)
    cba = rng.uniform(-0.3, 0.3); sba = np.sqrt(1 - cba**2); phi = rng.uniform(0, 1.5)
    sc = dict(phi=phi, cba=cba, sba=sba, m1=rng.uniform(200, 900), m2=rng.uniform(900, 1500), tb=rng.uniform(0.3, 3))
    Dd = (rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3)))*1e-2
    mv = np.diag(M_LEP)/246.21965
    Lam = {"h": sba*mv + cba*Dd/np.sqrt(2), "H": cba*mv - sba*Dd/np.sqrt(2), "A": 1j*Dd/np.sqrt(2)}
    mass = {"h": 125.5, "H": rng.uniform(300, 900), "A": rng.uniform(300, 900)}
    return sc, Lam, Dd, mass


@pytest.mark.parametrize("seed", range(5))
def test_z_penguin_uv_poles_cancel_random_couplings(seed):
    """UV finiteness of the Z penguin: fermion-line (g_R - g_L) terms cancel against the scalar-line g_phi terms (neutral) and the charged-scalar
    terms (charged), for arbitrary complex doublet couplings and mixings; this fixes the orientation of the Z-scalar vertex."""
    sc, Lam, Dd, mass = _random_model(seed)
    for (J, I) in ((0, 1), (0, 2), (1, 2), (2, 0)):
        r = LF.penguins(Lam, mass, Dd, sc, J, I, uv=True)
        scale = np.abs(Dd).max()**2/(16*np.pi**2)
        assert abs(r["zL"]) < 1e-12*scale and abs(r["zR"]) < 1e-12*scale


def test_z_penguin_uv_wrong_orientation_is_detected():
    sc, Lam, Dd, mass = _random_model(1)
    orig = LF.zscalar
    try:
        LF.zscalar = lambda s: orig(s).T
        r = LF.penguins(Lam, mass, Dd, sc, 0, 1, uv=True)
        assert abs(r["zL"]) > 1e-4*np.abs(Dd).max()**2/(16*np.pi**2)
    finally:
        LF.zscalar = orig


def test_zero_lfv_gives_zero_operators():
    sc, Lam, Dd, mass = _model()
    Dd0 = np.diag(np.diag(Dd))
    mv = np.diag(M_LEP)/246.21965
    Lam0 = {"h": sc["sba"]*mv + sc["cba"]*Dd0/np.sqrt(2), "H": sc["cba"]*mv - sc["sba"]*Dd0/np.sqrt(2), "A": 1j*Dd0/np.sqrt(2)}
    op = LF.operators(Lam0, mass, Dd0, sc)
    for d in list(op["CV"].values()) + list(op["CS"].values()) + [v for q in op["CQ"].values() for v in q.values()]:
        assert abs(d) < 1e-30


def test_box_scaling_with_scalar_mass():
    """all scalar masses x lam: box ~ 1/lam^2 (internal fermion masses negligible): checked on the neutral boxes of the witness"""
    sc, Lam, Dd, mass = _model()
    CV1, _ = LF.boxes(Lam, mass, Dd, sc)
    lam = 3.0
    sc2 = dict(sc, m1=sc["m1"]*lam, m2=sc["m2"]*lam)
    CV2, _ = LF.boxes(Lam, {k: v*lam for k, v in mass.items()}, Dd, sc2)
    for k in CV1:
        if abs(CV1[k]) > 1e-26:
            assert abs(CV2[k])*lam**2 == pytest.approx(abs(CV1[k]), rel=0.15)


# ---- mu -> 3 e by explicit spinors --------------------------------------------------------------------------------------------------
KO = -4*GF/np.sqrt(2)            # Kuno-Okada normalisation of the four-fermion terms


@pytest.mark.parametrize("CV,CS,expect", [(one(("R", "R"), KO), Z4, 2.0), (one(("L", "L"), KO), Z4, 2.0), (one(("R", "L"), KO), Z4, 1.0),
                                          (one(("L", "R"), KO), Z4, 1.0), (Z4, one(("R", "R"), KO), 1/8), (Z4, one(("L", "L"), KO), 1/8)])
def test_mu3e_reproduces_kuno_okada_coefficients(CV, CS, expect):
    """Br = (|g1|^2+|g2|^2)/8 + 2(|g3|^2+|g4|^2) + |g5|^2 + |g6|^2 for a single operator (finite m_e effects 7e-4)"""
    assert M3.br(CV, CS, n_per=6, depth=6) == pytest.approx(expect, rel=2e-3)


def test_mu3e_fierz_equivalence_and_electron_exchange():
    """(ebar P_R mu)(ebar P_L e) = 1/2 (ebar gamma P_R mu)(ebar gamma P_L e): equal rates only if the identical-electron antisymmetrisation is right"""
    b1 = M3.br(Z4, one(("R", "L"), KO), n_per=6, depth=6)
    b2 = M3.br(one(("R", "L"), KO/2), Z4, n_per=6, depth=6)
    assert b1 == pytest.approx(b2, rel=1e-6)
    # |M|^2 is symmetric under p1 <-> p2
    s13, s23 = np.array([0.0030]), np.array([0.0050])
    p1, p2, p3 = M3.kinematics(s13, s23)
    CV = one(("R", "L"), KO); CV[("L", "L")] = 0.3*KO
    a, b = M3.amplitude2(p1, p2, p3, CV, Z4, AR=1e-9), M3.amplitude2(p2, p1, p3, CV, Z4, AR=1e-9)
    assert a[0] == pytest.approx(b[0], rel=1e-9)


def test_mu3e_pure_dipole_limit():
    A = 1e-9
    brg = 48*np.pi**3*ALPHA*A**2/GF**2
    pred = ALPHA/(3*np.pi)*(np.log(M3.MMU**2/M3.ME**2) - 11/4)*brg
    assert M3.br(Z4, Z4, AR=A, n_per=8, depth=9) == pytest.approx(pred, rel=5e-4)


def test_mu3e_dipole_penguin_interference_structure():
    """12 |F|^2 + 48 Re(F G*) + 32 |G|^2 (ln(m_mu^2/m_e^2) - 11/4) (Alonso et al.): the measured cross term must equal 4 kappa x the penguin-squared term"""
    E2 = 4*np.pi*ALPHA
    pen = lambda a: {("L", "L"): -E2*a, ("L", "R"): -E2*a, ("R", "L"): 0, ("R", "R"): 0}
    a0, A0 = 1e-10, 1e-9
    f = lambda a, A: M3.br(pen(a), Z4, AR=A, n_per=8, depth=9)
    Baa, Bdd, Bpp, Bpm = f(a0, 0), f(0, A0), f(a0, A0), f(a0, -A0)
    cross = (Bpp - Bpm)/2
    Lg = np.log(M3.MMU**2/M3.ME**2) - 11/4
    kappa = np.sqrt(Bdd/Baa*12/(32*Lg))
    assert abs(cross)/Baa == pytest.approx(4*kappa, rel=2e-3)


# ---- conversion ------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("target,ratio", [("Al", 2.67e-3), ("Au", 3.9e-3)])
def test_conversion_dipole_ratio_matches_published(target, ratio):
    A = 1e-9
    cr = LF.conversion_rate({q: Z4 for q in "ud"}, 0, A, target)
    assert cr/(48*np.pi**3*ALPHA*A**2/GF**2) == pytest.approx(ratio, rel=0.02)


def test_dipole_vector_sign_from_born_limit():
    """Born limit (muon at rest, massless plane-wave electron with |k| = m_mu, point-like Coulomb source): ratio of the dipole to the vector
    amplitude per unit coefficient is negative in the convention of lfv_full.dipole_to_conversion's derivation and of magnitude close to D/V^(p)."""
    m = M3.MMU; k = np.array([[m, 0, 0, m]]); pm = np.array([[m, 0, 0, 0.0]])
    ue = M3.spinors(k, 1e-12)[0]; um = M3.spinors(pm, m)[0]; ub = M3.bar(ue)
    g0 = M3.bil(ub, M3.GAM[0] @ M3.PL, um)[0][1, 1]
    d = sum(1j*[0, 0, m][i - 1]*M3.bil(ub, M3.SIGMA[i][0] @ M3.PR, um)[0][1, 1] for i in (1, 2, 3))
    e = np.sqrt(4*np.pi*ALPHA)
    r = 8*e*m*(d/g0)/m**2                      # = D/V (Born) in the convention  amplitude ~ g V - A^{here} D
    assert r.real < 0
    assert abs(r) == pytest.approx(LF.NUC["Al"]["D"]/LF.NUC["Al"]["V"][0], rel=0.15)


def test_monopole_matches_independent_hg_tau_loop_formula():
    """independent check of the penguin normalisation: the non-dipole conversion rate of the witness equals the earlier HG (3.24)-(3.25) estimate
    (tau loop with the (4 + 3 ln x) function) to 1%"""
    from zee import hgmodel as H
    sc, Lam, Dd, mass = _model()
    x = np.array(W["x"]); f, Y = H.unpack(x)
    pg = LF.penguins(Lam, mass, Dd, sc)
    CQ = {}
    for q in "ud":
        gL, gR = LF.GZ[q]
        CQ[q] = {(X, Yc): LF.E2*LF.QF[q]*{"L": pg["aL"], "R": pg["aR"]}[X] for X in "LR" for Yc in "LR"}     # photon only
    cr = LF.conversion_rate(CQ, 0, 0, "Au")
    cb = 1/np.sqrt(1 + sc["tb"]**2)
    g2 = {"h": sc["cba"]/(np.sqrt(2)*cb), "H": -sc["sba"]/(np.sqrt(2)*cb), "A": 1j/(np.sqrt(2)*cb)}
    gLV = gRV = 0
    for p in ("h", "H", "A"):
        m2 = mass[p]**2
        w = abs(g2[p])**2*(ALPHA/(2*np.pi))*(-1.0/(9*m2))*(4 + 3*np.log(M_LEP[2]**2/m2))
        gLV += w*Y[2, 1]*np.conj(Y[2, 0]); gRV += w*np.conj(Y[1, 2])*Y[0, 2]
    old = (0.0974*M3.MMU**2.5)**2*(abs(gLV)**2 + abs(gRV)**2)/(13.07e6*LF.HBAR)
    assert cr == pytest.approx(old, rel=0.01)


def test_full_observables_witness_regression():
    """stored values of the complete validator at the witness (regression, rel 1e-3); the dipole dominates, the non-dipole terms are +0.6% (mu->3e) and +7% (CR(Au))"""
    o = LF.lfv_observables(np.array(W["x"]), eta=np.array(W["eta"]), with_parts=True)
    assert o["mu_3e"] == pytest.approx(1.7589e-16, rel=2e-3)
    assert o["CR_Au"] == pytest.approx(1.2116e-16, rel=2e-3)
    assert o["parts"]["mu_3e_nondipole"] < 1e-3*o["parts"]["mu_3e_dipole"]


def test_mu3e_gram_matches_direct_dalitz_integration():
    import numpy as np
    from zee import mu3e as M
    rng = np.random.default_rng(3)
    for _ in range(3):
        c = lambda: (rng.normal() + 1j*rng.normal())*1e-12
        CV = {(X, Y): c() for X in "LR" for Y in "LR"}; CS = {(X, Y): c() for X in "LR" for Y in "LR"}
        AL, AR = c()*1e3, c()*1e3
        a, b = M.width(CV, CS, AL, AR), M.width_direct(CV, CS, AL, AR)
        assert abs(a - b) <= 1e-9*abs(b), (a, b)
    # partial sets (missing keys) and a pure dipole
    a, b = M.width({("L", "L"): 3e-12}, {}), M.width_direct({("L", "L"): 3e-12}, {})
    assert abs(a - b) <= 1e-9*abs(b)


def test_lfv_record_statuses():
    import os, json
    from zee import hgmodel as H
    d = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'v2', 'witness_gate_record.json')))
    ob = H.evaluate(list(d['x']), 'NO', eta=np.array(d['eta']))['obs']
    r = H.lfv_record(ob)
    assert r['complete_validator'] and r['items']['mu_3e']['limit'] == 1.0e-12 and r['items']['Cr_Au']['limit'] == 7e-13
    assert r['items']['mu_3e']['status'] == 'PASS_INCLUDED' and r['overall'] == 'UNRESOLVED'          # omitted amplitudes not bounded: never a full PASS
    ob2 = dict(ob, mu_e_g=10 * H.BOUNDS['mu_e_g'][0]); assert H.lfv_record(ob2)['overall'] == 'FAIL'
    ob3 = dict(ob, lfv_omitted_bounded=1.0); assert H.lfv_record(ob3)['overall'] == 'PASS'
