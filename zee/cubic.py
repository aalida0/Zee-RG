"""Cubic scalar couplings and two-body scalar decay widths from the full ten-field potential of zee/vac.py.

The couplings are third derivatives of the tree-level potential at the electroweak vacuum, extracted exactly by polarisation (the
potential is a polynomial of degree 4), so that no coupling is assumed non-zero or zero a priori: selection rules (CP, charge) follow from the
potential.  Fields are the canonical real fields p of zee/vac.py (H1 = (p0 + i p1, p2 + i p3)/sqrt2, H2 = (p4 + i p5, p6 + i p7)/sqrt2,
h+ = (p8 + i p9)/sqrt2), the vacuum is p = (v, 0, ..., 0).  Mass eigenstates: CP-even (p0, p4) -> h, H; CP-odd (p1, p5) -> G0, A;
charged (p2, p6, p8) and (p3, p7, p9) -> G+, h1+, h2+ with a = Re, b = Im.  A complex charged state h_k+ = (a_k + i b_k)/sqrt2.

Widths (all masses in GeV).  With -L (or V) containing
   neutral:  (g/2) S a a            ->  Gamma = g^2 beta/(32 pi m)                   (identical a)
             g S a b                ->  Gamma = g^2 lambda^(1/2)/(16 pi m^3)         (a != b)
   charged:  S (g h_i+ h_j- + g* h_j+ h_i-) ->  Gamma = |g|^2 lambda^(1/2)/(16 pi m^3), times 2 for i != j (both charge orderings),
             |g|^2 = T(S, a_i, a_j)^2 + T(S, a_i, b_j)^2,  T the third-derivative tensor;
             h_j+ -> h_i+ S:  Gamma = |g|^2 lambda^(1/2)(m_j^2, m_i^2, m_S^2)/(16 pi m_j^3).
Goldstone final states are the longitudinal W, Z channels and are not counted here (HiggsTools effective couplings / the gauge channels).
Only two-body, on-shell decays are included."""
import itertools
import numpy as np
from . import V_EW as V
from . import vac

_IDX3 = list(itertools.combinations_with_replacement(range(10), 3))


def quartics(sc, eta):
    """c = (l1..l10, lh) from the scalar-sector dictionary and the free quartics eta = (l2, l7, l8, l9, l10, lh)."""
    eta = np.asarray(eta, float); c = np.zeros(11)
    c[0], c[2], c[3], c[4], c[5] = sc['lam1'], sc['lam3'], sc['lam4'], sc['lam5'], sc['lam6']; c[1] = eta[0]; c[6:] = eta[1:]
    return c


def _args(c, sc):
    l1, l3, l6, l8 = c[0], c[2], c[5], c[7]
    return (c, -l1/2, (sc['MHp']**2 - 0.5*V**2*l3)/V**2, l6/2, (sc['M33']**2 - 0.5*V**2*l8)/V**2, sc['mu']/V)


def tensors(c, sc):
    """(K, T): K[i, j] = d2V/dp_i dp_j (GeV^2) and T[i, j, k] = d3V/dp_i dp_j dp_k (GeV) at the electroweak vacuum."""
    a = _args(c, sc); p0 = np.zeros(10); p0[0] = 1.0; E = np.eye(10)
    f = lambda p: vac.vfull(p, *a)
    K = _hessian(f, p0)
    T = np.zeros((10, 10, 10))
    for (i, j, k) in _IDX3:
        s = 0.0
        for a1 in (1, -1):
            for a2 in (1, -1):
                for a3 in (1, -1):
                    s += a1*a2*a3*f(p0 + a1*E[i] + a2*E[j] + a3*E[k])
        # the signed 8-point sum isolates the part of f odd in each of the three displacements: cubic polarisation (4th order terms cancel)
        t = s/8
        for q in set(itertools.permutations((i, j, k))): T[q] = t
    return V**2*K, V*T


def _hessian(f, p0, h=0.5):
    """Exact Hessian of a polynomial of degree 4 by Richardson-extrapolated central differences in the field units."""
    E = np.eye(10)
    def sec(i, j, step):
        if i == j: return (f(p0 + step*E[i]) + f(p0 - step*E[i]) - 2*f(p0))/step**2
        return (f(p0 + step*(E[i] + E[j])) - f(p0 + step*(E[i] - E[j])) - f(p0 + step*(-E[i] + E[j])) + f(p0 - step*(E[i] + E[j])))/(4*step**2)
    K = np.zeros((10, 10))
    for i in range(10):
        for j in range(i, 10):
            a, b = sec(i, j, h), sec(i, j, h/2)
            K[i, j] = K[j, i] = (4*b - a)/3          # removes the h^2 (4th-derivative) error exactly for a quartic
    return K


def states(c, sc):
    """Mass eigenstates: dict with masses (GeV), the real-field vectors u (length 10) and the tensor T.  Ordering: h < H, h1+ < h2+."""
    K, T = tensors(c, sc)
    out = {}
    w, U = np.linalg.eigh(K[np.ix_([0, 4], [0, 4])]); out['h'] = dict(m=np.sqrt(w[0]), u=_embed(U[:, 0], [0, 4])); out['H'] = dict(m=np.sqrt(w[1]), u=_embed(U[:, 1], [0, 4]))
    w, U = np.linalg.eigh(K[np.ix_([1, 5], [1, 5])]); k = int(np.argmax(w)); g = 1 - k
    out['A'] = dict(m=np.sqrt(max(w[k], 0.0)), u=_embed(U[:, k], [1, 5])); out['G0'] = dict(m=np.sqrt(abs(w[g])), u=_embed(U[:, g], [1, 5]))
    wr, Ur = np.linalg.eigh(K[np.ix_([2, 6, 8], [2, 6, 8])]); wi, Ui = np.linalg.eigh(K[np.ix_([3, 7, 9], [3, 7, 9])])
    assert np.allclose(wr, wi, rtol=1e-6, atol=1e-6), (wr, wi)
    order = np.argsort(wr)                           # Goldstone (0), h1+, h2+
    for name, n in (('Gp', order[0]), ('h1', order[1]), ('h2', order[2])):
        ur = Ur[:, n]; ui = Ui[:, n]          # identical blocks: ui = +-ur (signs do not matter: only |g|^2 is used)
        out[name] = dict(m=np.sqrt(max(wr[n], 0.0)), a=_embed(ur, [2, 6, 8]), b=_embed(ui, [3, 7, 9]))
    return out, T


def _embed(v3, idx):
    u = np.zeros(10); u[list(idx)] = v3; return u


def _T(T, u, v, w): return float(np.einsum('ijk,i,j,k->', T, u, v, w))


def g_neutral(st, T, S, a, b):
    return _T(T, st[S]['u'], st[a]['u'], st[b]['u'])


def g2_charged(st, T, S, i, j):
    """|g|^2 for S h_i+ h_j- (S neutral state name, i, j in {'h1','h2'})."""
    A, Bj = st[i], st[j]; u = st[S]['u']
    return _T(T, u, A['a'], Bj['a'])**2 + _T(T, u, A['a'], Bj['b'])**2


def lam_k(a, b, c):
    return max(a*a + b*b + c*c - 2*a*b - 2*a*c - 2*b*c, 0.0)


def _w_neutral(g, m, ma, mb, identical):
    if m <= ma + mb: return 0.0
    if identical: return g*g/(32*np.pi*m)*np.sqrt(max(1 - 4*ma**2/m**2, 0.0))
    return g*g*np.sqrt(lam_k(m*m, ma*ma, mb*mb))/(16*np.pi*m**3)


def scalar_widths(c, sc):
    """All two-body decays of the neutral and charged scalars into two scalars (no Goldstones).  -> dict name -> width (GeV), plus the states.
    Names: h_AA; H_hh, H_AA, H_h1h1, H_h1h2, H_h2h2; h_h_ij (closed for m_h); h2_h1h, h2_h1H.
    The A channels are absent on purpose: the mu term contracts H1 with H2, so A appears only with the charged Goldstone and the singlet
    (A G+ h-), never with H+; A h_i+ h_j- and A h H vanish at tree level (tests/test_cubic.py checks this to 1e-9 of the largest coupling),
    hence A -> h_i+ h_j- and h2+ -> h1+ A do not exist."""
    st, T = states(c, sc); m = {k: v['m'] for k, v in st.items()}; w = {}
    w['h_AA'] = _w_neutral(g_neutral(st, T, 'h', 'A', 'A'), m['h'], m['A'], m['A'], True)
    w['H_hh'] = _w_neutral(g_neutral(st, T, 'H', 'h', 'h'), m['H'], m['h'], m['h'], True)
    w['H_AA'] = _w_neutral(g_neutral(st, T, 'H', 'A', 'A'), m['H'], m['A'], m['A'], True)
    for S in ('h', 'H'):
        for i, j in (('h1', 'h1'), ('h1', 'h2'), ('h2', 'h2')):
            ms, mi, mj = m[S], m[i], m[j]
            if ms <= mi + mj: w[f'{S}_{i}{j}'] = 0.0; continue
            fac = 1.0 if i == j else 2.0
            w[f'{S}_{i}{j}'] = fac*g2_charged(st, T, S, i, j)*np.sqrt(lam_k(ms*ms, mi*mi, mj*mj))/(16*np.pi*ms**3)
    for S in ('h', 'H'):
        mj, mi, ms = m['h2'], m['h1'], m[S]
        w[f'h2_h1{S}'] = (g2_charged(st, T, S, 'h1', 'h2')*np.sqrt(lam_k(mj*mj, mi*mi, ms*ms))/(16*np.pi*mj**3)) if mj > mi + ms else 0.0
    return w, st, T
