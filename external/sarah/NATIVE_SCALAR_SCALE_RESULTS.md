# Executed fixed-input scale diagnostic and reduced Yukawa-log sign audit

2026-12-02, user archive zeerg-scale-validation.tar.gz. Six successful
runs, BP2 and BP5 at Q = MZ/2, MZ, 2 MZ. Q0 = 91.1887 GeV. Actual
logged internal masses/vertices and cards identical across scales.
1170 complex coefficients per benchmark/scale. No IR or C0check warnings.
Tree, box, dipole and photon monopole slopes exactly zero; vector
penguin slopes at rounding scale. Scalar penguin max slopes 4.83160e-14
and 3.76223e-14, Higgs vertex max slopes 2.87445e-5 and 2.73957e-5.
The max coefficients across different operator classes have different
dimensions. The native mu LFV rates are invariant to SLHA precision;
tau->3mu varies by about +/-0.64% (BP2) and +/-0.43% (BP5), and
h->mu tau by about +/-0.39% (fallback total width). This is an explicit
loop-log test, not a physical matching-scale uncertainty.

## Reduced beta-function sign test: blocker

An executed standalone Python calculation reconstructs the lepton
Weyl-tensor fermionic anomalous-dimension and Yukawa vertex terms of
zee/rge.py beta_Y (no gauge or scalar anomalous-dimension terms),
including Fzee=2f, and diagonalizes the evolving charged-lepton mass
matrix infinitesimally. The assumption is the co-moving VEV basis in
which the scalar anomalous-dimension term of the mass-direction Yukawa
cancels against VEV running. Gauge terms are flavour diagonal in this
texture-zero test. This assumption must be checked against the exact
native RGEs and the chosen renormalisation scheme. Both benchmarks
have real F. This is a reduced one-loop diagnostic, not full Zee RG
running. Actual logged Ye2W is converted to the LR matrix D=Ye2W^dagger.

For beta=d/dlnQ, B1,B2 the reduced Yukawa beta matrices, y_i the positive
diagonal entries of Y1:
L_ij=(B1_ij*y_j+y_i*conj(B1_ji))/(y_j^2-y_i^2)
R_ij=(y_i*B1_ij+y_j*conj(B1_ji))/(y_j^2-y_i^2).
Then beta_D=B2-L D+D R. For texture-zero entries the direct variation
of the scalar rotation multiplies zero. From CouplingcFeFehhT the
right-chiral tree coupling is -(ZH_a1*Y1+ZH_a2*D)/sqrt(2).
H2l's normalized tree term is minus this coupling. Hence its tree
running slope per lnQ^2 is +ZH_a2*beta_D/(2 sqrt(2)).
TreeS2L2d/u instead uses products of the two native couplings over
mass squared, with the corresponding CP-odd vertices.

For BP2 beta_D_e_mu = -1.08215805e-13 + 2.40969799e-12 i;
BP5 = -1.00825740e-13 + 2.32106745e-12 i.
The measured explicit loop-log slopes agree with the tree running
slopes with the SAME sign for both CP-even states, both mu-e entries,
and all 24 semileptonic scalar chiral coefficients (six quarks).
28 comparisons per benchmark. Max normalized same-sign residual
1.86061e-11 / 1.50429e-10; min normalized cancellation residual
1.9999999999814 / 1.9999999998496, instead of zero.
Thus the reduced test does not demonstrate RG cancellation. Magnitudes
and phases are reproduced but a relative sign or scheme issue remains.
Do not globally flip generated scalar-penguin amplitudes or subtract
arbitrary logarithms; check full native Yukawa/VEV beta conventions,
field rotations and tree/loop relative sign including counterterms.

## Six-flavour scalar-only diagnostic

Projection used by native conversion: C_Xq=(PSO_SXL+PSO_SXR)/2.
For right chirality, |C_Xq/m_q| at nominal scale is nearly flavour
universal: 4.869--4.885e-18 GeV^-3 (BP2), 5.669--5.680e-18 (BP5).
The large raw top Wilson coefficient should not be interpreted without
quark-mass normalization. Heavy-quark matching is potentially relevant
relative to light scalar densities, not relative to the dipole rate.

Conditional bound on logged scalar penguins only, assuming their
normalization is that of the KKO L_eff scalar coefficient and using
native masses without threshold running: for nonnegative light fT
with sum <=1, LO six-flavour matching yields
|C_XN| <= m_N max_q |C_Xq/m_q|. Use m_N<=0.940 GeV and repo KKO overlaps.
Across all three scales the resulting scalar-only CR ceilings are
Al 2.481e-24 / 3.357e-24 and Au 3.031e-24 / 4.101e-24.
This is a mathematical bound conditional on those logged coefficients
and LO matching assumptions. It is NOT a bound on unknown renormalised
counterterms or omitted diagrams. No claim of full matching or physics
acceptance, no mixed interference computed here. Preserve original
KKO six-flavour implementation. No benchmark refit, no new scan.

The executed standalone diagnostic and full JSON are supplied as
conversation artifacts zeerg_scalar_log_check.py/.json; this report
records the numerical evidence and assumptions, not a production patch.
Next: obtain RGEs_ZeeRG.f90 (plus RunSM and Boundaries if needed),
check native beta/VEV convention and resolve the relative sign with
a finite counterterm calculation. Gauge independence and two-loop
Barr-Zee validation remain open. No benchmark promotion.
