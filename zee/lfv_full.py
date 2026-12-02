"""Included non-dipole LFV amplitudes for Zee-model mu -> e transitions.

Effective Lagrangian at the matching scale (lepton flavour indices J = e (0) outgoing, I = mu (1) incoming):
   L_eff = sum_{X,Y} CV[X,Y] (ebar gamma^a P_X mu)(ebar gamma_a P_Y e) + sum_{X,Y} CS[X,Y] (ebar P_X mu)(ebar P_Y e)
         + sum_{q,X,Y} CQ[q][X,Y] (ebar gamma^a P_X mu)(qbar gamma_a P_Y q) ,
with contributions
   photon penguin   dL = e^2 Q_f a_X (ebar gamma P_X mu)(fbar gamma f),
   Z penguin        dL = -(g^2/c_W^2) (g_f^Y z_X / M_Z^2) (ebar gamma P_X mu)(fbar gamma P_Y f),
   neutral boxes    two internal charged leptons, two neutral scalars (parallel and crossed topologies),
   charged boxes    two neutrino lines, two charged scalars (crossed, RR).
Conventions and derivations: zee/lfv_loops.py docstring. Not yet calculated or rigorously bounded: Goldstone / gauge-boson
loops (suppressed by m_l/v), the f-channel (|f| ~ 1e-6), Higgs penguins (loop-induced scalar mu-e-S coupling times m_e or m_q).
All sums use the model couplings Lam[S] (-L = lbar_a Lam_ab P_R l_b S + h.c.), Dd (doublet charged coupling) and the charged mixing.
"""
import numpy as np
from . import V_EW as V
from .observables import M_LEP, ALPHA, GF
from . import lfv_loops as L

MZ, MW, SW2 = 91.1876, 80.379, 0.231
GL, GR = -0.5 + SW2, SW2                      # charged-lepton Z couplings T3 - s^2 Q (Q = -1)
GPHI = -0.5                                   # Z coupling of the neutral doublet component
E2 = 4*np.pi*ALPHA
NEUT = ("h", "H", "A")
QF = {"e": -1.0, "u": 2/3, "d": -1/3}
GZ = {"e": (GL, GR), "u": (0.5 - 2/3*SW2, -2/3*SW2), "d": (-0.5 + SW2/3, SW2/3)}      # (g_L, g_R)
M = np.asarray(M_LEP, float)


def zscalar(sc):
    """Z coupling matrix g^S[k][l] of the neutral scalars (mass basis h, H, A); k attaches to the outgoing lepton vertex, l to the incoming one.
    The only non-zero entries are A - H2 (H2 = cba h - sba H, the neutral component of the second Higgs-basis doublet)."""
    cba, sba = sc["cba"], sc["sba"]
    g = np.zeros((3, 3), complex)
    g[2, 0], g[2, 1] = -1j*GPHI*cba, +1j*GPHI*sba          # k = A, l = h, H
    g[0, 2], g[1, 2] = +1j*GPHI*cba, -1j*GPHI*sba          # k = h, H, l = A
    return g


def _loopfuncs(m2, a, uv):
    """(F_k, F_m, F) at equal scalar masses; uv=True replaces them by the coefficient of the UV pole (F_k -> 1, F_m -> 0)."""
    if uv: return 1.0, 0.0, 1.0
    F = L.F_zero(m2, a)
    Fm = L.F_m(m2, a)
    return F - Fm, Fm, F


def penguins(Lam, mass, Dd, sc, J=0, I=1, uv=False):
    """Photon and Z penguin coefficients for l_I -> l_J: dict aL, aR, zL, zR (with uv=True the z's are the coefficients of the UV pole)."""
    names = list(NEUT)
    gS = zscalar(sc)
    c, s = np.cos(sc["phi"]), np.sin(sc["phi"])
    U = np.array([c, -s]); mk2 = np.array([sc["m1"], sc["m2"]])**2
    aL = aR = zL = zR = 0j
    inv = 1/(16*np.pi**2)
    for n in range(3):
        m2 = M[n]**2
        for k, nk in enumerate(names):
            Mk2 = mass[nk]**2
            PL = Lam[nk][J, n]*np.conj(Lam[nk][I, n])             # Lam^k_{Jn} Lam^{k*}_{In}
            PR = np.conj(Lam[nk][n, J])*Lam[nk][n, I]
            if PL == 0 and PR == 0: continue
            if not uv:
                sg = L.sigma_a(m2, Mk2)
                aL += inv*PL*sg; aR += inv*PR*sg
            Fk, Fm, F = _loopfuncs(m2, Mk2, uv)
            zL += -inv*PL*(GR - GL)*Fk                              # vertex g_R F_k + g_L F_m minus leg g_L (F_k + F_m)
            zR += -inv*PR*(GL - GR)*Fk
        for k, nk in enumerate(names):
            for l, nl in enumerate(names):
                if gS[k, l] == 0: continue
                Fb = 1.0 if uv else L.F_zero(m2, mass[nk]**2, mass[nl]**2)
                zL += -inv*(Lam[nk][J, n]*np.conj(Lam[nl][I, n]))*gS[k, l]*Fb
                zR += -inv*(np.conj(Lam[nk][n, J])*Lam[nl][n, I])*gS[k, l]*Fb
    DD = Dd.conj().T @ Dd                                          # (D^dag D)_{JI}
    for k in range(2):
        for l in range(2):
            if (k != l) and False: pass
            P = U[k]*U[l]*DD[J, I]
            gSc = -0.5*U[k]*U[l] + (SW2 if k == l else 0.0)
            if k == l:
                if not uv:
                    aR += inv*P*L.sigma_b(0.0, mk2[k])
                zR += -inv*P*(0.5 - SW2)*(1.0 if uv else L.F_zero(0.0, mk2[k]))
            zR += -inv*P*gSc*(1.0 if uv else L.F_zero(0.0, mk2[k], mk2[l]))
    return dict(aL=aL, aR=aR, zL=zL, zR=zR)


def boxes(Lam, mass, Dd, sc, J=0, I=1):
    """Box contributions to CV[X,Y] (vector) and CS[X,Y] (scalar), for the operators (ebar Gamma_1 l_I)(ebar Gamma_2 e).
    Neutral: ordered scalar pair (k, l) on line 1 (S_k at the incoming vertex), line 2 either S_k first (parallel, +) or S_l first (crossed, -);
    vector coefficient s_T I_v/(64 pi^2), scalar coefficient m_n1 m_n2 I_s/(16 pi^2) (M = C x bilinears, L_eff = C x bilinears).
    Charged: crossed, RR, coefficient -I_v(0;M_a^2,M_b^2)/(64 pi^2) (D^dag D)_{JI}(D^dag D)_{JJ} Sum_ab U_a^2 U_b^2 (product of mixing weights)."""
    CV = {(x, y): 0j for x in "LR" for y in "LR"}
    CS = {(x, y): 0j for x in "LR" for y in "LR"}
    e = J                                                                  # the second line is a J-flavour (electron) line
    for n1 in range(3):
        for n2 in range(3):
            m1, m2 = M[n1]**2, M[n2]**2
            for nk in NEUT:
                for nl in NEUT:
                    Lk, Ll = Lam[nk], Lam[nl]; Mk2, Ml2 = mass[nk]**2, mass[nl]**2
                    Iv = L.I4(2, m1, m2, Mk2, Ml2); Is = L.I4(1, m1, m2, Mk2, Ml2) if (m1 > 0 and m2 > 0) else 0.0
                    a1 = {"L": Ll[J, n1]*np.conj(Lk[I, n1]), "R": np.conj(Ll[n1, J])*Lk[n1, I]}
                    s1 = {"R": Ll[J, n1]*Lk[n1, I], "L": np.conj(Ll[n1, J])*np.conj(Lk[I, n1])}
                    for top, (A, B) in (("T1", (Lk, Ll)), ("T2", (Ll, Lk))):    # (first-vertex scalar, second-vertex scalar) on line 2
                        b2 = {"L": B[e, n2]*np.conj(A[e, n2]), "R": np.conj(B[n2, e])*A[n2, e]}
                        t2 = {"R": B[e, n2]*A[n2, e], "L": np.conj(B[n2, e])*np.conj(A[e, n2])}
                        sT = 1.0 if top == "T1" else -1.0
                        for X in "LR":
                            for Y in "LR":
                                CV[(X, Y)] += sT*Iv/(64*np.pi**2)*a1[X]*b2[Y]
                                CS[(X, Y)] += np.sqrt(m1*m2)*Is/(16*np.pi**2)*s1[X]*t2[Y]
    c, s = np.cos(sc["phi"]), np.sin(sc["phi"])
    U = np.array([c, -s]); mk2 = np.array([sc["m1"], sc["m2"]])**2
    DD = Dd.conj().T @ Dd
    for a in range(2):
        for b in range(2):
            Iv = L.I_v(0.0, mk2[a], mk2[b])
            CV[("R", "R")] += -Iv/(64*np.pi**2)*(U[a]*U[b])**2*DD[J, I]*DD[e, e]
    return CV, CS


def operators(Lam, mass, Dd, sc, J=0, I=1):
    """All non-dipole coefficients (GeV^-2): CV, CS (e-line) and CQ[q] for q = u, d (vector, with the quark chirality Y)."""
    pg = penguins(Lam, mass, Dd, sc, J, I)
    CVb, CS = boxes(Lam, mass, Dd, sc, J, I)
    CV = dict(CVb); CQ = {}
    a = {"L": pg["aL"], "R": pg["aR"]}; z = {"L": pg["zL"], "R": pg["zR"]}
    kz = 4*np.sqrt(2)*GF                                                    # g^2/(c_W^2 M_Z^2)
    for f in ("e", "u", "d"):
        gL, gR = GZ[f]; gf = {"L": gL, "R": gR}
        tgt = {}
        for X in "LR":
            for Y in "LR":
                tgt[(X, Y)] = E2*QF[f]*a[X] - kz*gf[Y]*z[X]
        if f == "e":
            for key, v in tgt.items(): CV[key] += v
        else:
            CQ[f] = tgt
    return dict(CV=CV, CS=CS, CQ=CQ, penguin=pg, box_V=CVb)


# --- mu -> e conversion (Kitano-Koike-Okada, hep-ph/0203110, "Method I" overlap integrals) ---------------------------------------------
HBAR = 6.582119569e-25                                  # GeV s
NUC = {"Al": dict(V=(0.0161, 0.0173), S=(0.0155, 0.0167), D=0.0362, cap=0.7054e6*HBAR),
       "Ti": dict(V=(0.0396, 0.0468), S=(0.0368, 0.0435), D=0.0864, cap=2.59e6*HBAR),
       "Au": dict(V=(0.0974, 0.146), S=(0.0614, 0.0918), D=0.189, cap=13.07e6*HBAR)}
FV = {"p": {"u": 2, "d": 1}, "n": {"u": 1, "d": 2}}      # vector charges of the proton and the neutron


def dipole_to_conversion(A):
    """effective dipole coefficient entering  A_eff D + g~ V  (sign fixed by a Born-limit spinor calculation, see tests):
    A_eff = + e A^d / (4 sqrt2 G_F), A^d the dipfull amplitude of the same chirality (ebar_X sigma mu_Y pairing)."""
    return np.sqrt(E2)*A/(4*np.sqrt(2)*GF)


def nucleon_scalar_coefficients(CSq, mq, fT, mN):
    """LO QCD matching for L_eff = CSq[X][q] (ebar P_X mu)(qbar q).

    All six quark coefficients and masses (in a consistent scheme) and the
    light scalar fractions fT[N][q] are required explicitly. Heavy c,b,t
    matching uses <N|m_Q Qbar Q|N> = (2/27) m_N f_TG at LO.
    This matches supplied coefficients; it does not calculate Higgs penguins.
    """
    if any(not np.isfinite(mq[q]) or mq[q] <= 0 for q in ('u', 'd', 's', 'c', 'b', 't')):
        raise ValueError('positive finite quark masses required')
    out = {X: {} for X in 'LR'}
    for N in 'pn':
        ftg = 1 - sum(fT[N][q] for q in 'uds')
        for X in 'LR':
            out[X][N] = mN[N]*(sum(CSq[X][q]*fT[N][q]/mq[q] for q in 'uds')
                               + 2/27*ftg*sum(CSq[X][q]/mq[q] for q in ('c', 'b', 't')))
    return out


def conversion_amplitudes(CQ, AL, AR, target="Al", CSN=None):
    """KKO Eq. (14) amplitudes, keeping scalar/vector/dipole interference.

    CSN[X][N] multiplies (ebar P_X mu)(Nbar N), in GeV^-2.
    Scalar P_R interferes with vector P_L (and conversely), KKO Eq. (1).
    None reproduces the included-only prediction; it is NOT a bound on scalars.
    """
    nu = NUC[target]; out = {}
    for X, A, XS in (("L", AR, "R"), ("R", AL, "L")):
        g = {N: -(np.sqrt(2)/GF)*sum(FV[N][q]*(CQ[q][(X, "L")] + CQ[q][(X, "R")])/2 for q in "ud") for N in "pn"}
        scalar = 0j if CSN is None else -(np.sqrt(2)/GF)*sum(CSN[XS][N]*nu['S'][i] for i, N in enumerate('pn'))
        out[X] = dict(dipole=dipole_to_conversion(A)*nu['D'], vector=g['p']*nu['V'][0] + g['n']*nu['V'][1], scalar=scalar)
    return out


def conversion_rate(CQ, AL, AR, target="Al", mmu=float(M[1]), CSN=None):
    """CR(mu N -> e N) normalised to the capture rate.  CQ[q][(X,Y)] are L_eff coefficients of (ebar gamma P_X mu)(qbar gamma P_Y q);
    g~_{XV}^{(N)} = -(sqrt2/G_F) Sum_q f_V^{qN} (CQ[q][(X,L)] + CQ[q][(X,R)])/2  (the vector current is the average of the two chiral currents);  rate = 2 G_F^2 m^5/Gamma_capt (|A_eff_R D + g~_LV . V|^2 + (L<->R)).
    CSN optionally supplies scalar nucleon coefficients. With None the scalar
    penguins remain omitted and unresolved."""
    parts = conversion_amplitudes(CQ, AL, AR, target, CSN)
    tot = sum(abs(sum(a.values()))**2 for a in parts.values())
    return 2*GF**2*mmu**5/NUC[target]["cap"]*tot


def lfv_observables(x, eta=None, with_parts=False):
    """Included Br(mu->3e) and CR(mu N -> e N), not a complete one-loop validator.
    Tree-level scalar exchange vanishes on the HG texture (Y2^{e mu} = Y2^{mu e} = 0); it is not included here."""
    from . import hgmodel as H, dipfull as DF, mu3e as M3
    sc = H.scalar_sector(x); f, Y = H.unpack(x)
    Lam, Dd = H.lepton_couplings(Y, sc)
    mass = {"h": H.MH, "H": sc["mH"], "A": sc["mA"]}
    l7, l8, l10 = (0.0, 0.0, 0.0) if eta is None else (eta[1], eta[2], eta[4])
    AL, AR = DF.amplitudes(Lam, mass, f, Dd, sc, DF.charged_trilinears(sc, l7, l8, l10))
    AL, AR = AL[0, 1], AR[0, 1]
    op = operators(Lam, mass, Dd, sc)
    out = dict(mu_e_g=48*np.pi**3*ALPHA/GF**2*(abs(AL)**2 + abs(AR)**2))
    out["mu_3e"] = M3.br(op["CV"], op["CS"], AL=AL, AR=AR)
    for t in NUC: out["CR_" + t] = conversion_rate(op["CQ"], AL, AR, t)
    if with_parts:
        Z = {k: 0 for k in op["CV"]}
        out["parts"] = dict(
            mu_3e_dipole=M3.br(Z, Z, AL=AL, AR=AR), mu_3e_nondipole=M3.br(op["CV"], op["CS"]),
            CR_Au_dipole=conversion_rate({q: Z for q in "ud"}, AL, AR, "Au"), CR_Au_nondipole=conversion_rate(op["CQ"], 0, 0, "Au"),
            AL=AL, AR=AR, **{k: op["penguin"][k] for k in op["penguin"]})
    return out


def fixed_order_observables(x, eta, sm, n=6):
    """Explicit, restricted-texture benchmark evaluator (not an acceptance gate).

    sm must provide the documented quark and nucleon inputs. No archive fit or
    default scan settings are modified. Return full subset status and
    interference records, rather than silently setting lfv_omitted_bounded.
    Final Higgs branching ratios are not recalculated here.
    """
    from . import hgmodel as H
    from gate2.lfv_fixed_order import model_point, load_evaluator
    sc=H.scalar_sector(x)
    if sc is None:
        raise ValueError("unphysical scalar sector")
    f,Y=H.unpack(x)
    _,Dd=H.lepton_couplings(Y,sc)
    b=model_point(sc,f,Dd,eta,H.MH)
    return load_evaluator().evaluate(b,V,M,sm,n=n)
