# Physical-scalar Z penguin and static-target interference audit

2026-12-02. Restricted mu-e texture, zero external momentum, massless
internal neutrinos, CP-conserving tree scalar basis. No production import.
The reference recomputes the loop kernels in the existing Zee-RG gauge
vertex convention; it is not an independent arbitrary-momentum EW
renormalisation calculation.

## Matching convention and kernels

For an LFV Z vertex -i gZ z_X gamma^mu P_X and diagonal target vertex
-i gZ g_Y gamma_mu P_Y, multiplication by the Z propagator
-i g_munu/(q^2-mZ^2) gives C_XY^Z = -gZ^2 z_X g_Y/mZ^2 in L_eff at
zero momentum. A real scalar with two stripped vertices i*c gives
C_XY^S = c_X c_Y/M^2. These are physical propagator signs; no arbitrary
global sign flip of generated routines.

For squared masses m2,a,b evaluate directly
F(m2;a,b;Q)=int_0^1 dw w int_0^1 dt log(((1-w)*m2+w*((1-t)*a+t*b))/Q^2).
For the chirality-preserving gauge fermion insertion use F-Fm, with
Fm=-m2 int_0^1 dz z/[z*m2+(1-z)*a]. Includes dimensional angular-average
finite constants (the equal-mass scalar-current result agrees with
the sum of fermion-current numerator terms); leg contribution subtracts
the external gauge charge times F. The neutral-current result is
-K sum P*(g_opposite-g_external)*(F-Fm) - K sum P_kl*gS_kl*F_kl,
K=1/(16pi^2), P_kl product of the scalar Yukawa vertices.
For charged scalars replace by charged Yukawa product, internal
(neutrino or antineutrino) charge, and gC=sW^2 I - U U^T/2.
Use both mass eigenstates, full scalar current matrices and both
chiralities, including F=2f. No neutral/charged Goldstones in the
physical-scalar reference; their omission is restricted to this
texture and leading approximation.

## Executed numerical checks

At the exact logged native BP2/BP5 inputs, independently integrated
scalar-mediated Z contribution matches minus the FULL logged native
PVO4l, PVOlluu and PVOlldd vector coefficients (four complex chiral
entries per target). Family Euclidean relative residual normalized to
max norms:

| target | BP2 | BP5 |
|---|---:|---:|
| e |7.8180824453e-12|6.3850871698e-11|
| u |6.4819112755e-11|1.1032491027e-10|
| d |2.4277028167e-11|1.4582327640e-10|

Same-sign residual approximately 2 throughout. Full native agreement
supports but does not prove general-gauge cancellation of additional
diagrams. Tensor/scalar/pseudoscalar longitudinal matching not tested.
Compare dimensionless z and GeV^-2 C separately. Pole weights computed
by replacing F by 1 (not an actual unit UV pole normalization);
sum of neutral and charged weight norms below 3.33e-25. Explicit
fixed-input scale variation Q/2,2Q max relative total-z residual
2.83505e-12 at native inputs, 6.95669e-13 at archived inputs.
QED Ward kernel test compares fermion-current integral
int dz z*[ln(D/Q^2)+1-m2/D] against equal-scalar-mass F for eight
mass ratios (0 to 1e4) and three scales; max absolute residual
1.7763568394e-15. This checks the finite rational term and leg
subtraction identity, not a full off-shell Ward or ST identity.

Static target: m_mu=1, p_mu=(1,0,0,0), p_e=(1,0,0,1), m_e=0,
q=p_e-p_mu. Explicit spinors satisfy
ubar gamma^0 P_X u = ubar P_opp u;
for e^2 Q_target=1 the photon dipole exchange amplitude
-ubar i sigma^{0nu} q_nu P_opp u/q^2 is minus this vector
bilinear. Both chiralities have exact zero numerical residual.
This supports the relative scalar/vector/dipole signs in existing
KKO conversion assembly, not independent nuclear wavefunctions,
arbitrary target kinematics or full interference integration.

## Archived tree input diagnostic

Using the exact reference subset (tree masses, diagonal lepton masses,
v, D, F, rotations; sW^2=0.231 as in production), at Q0=min(mH,mA,mh1):
| BP | abs zL total | abs zR total | abs charged singlet zL |
| BP1 |1.53808e-13|1.93038e-12|4.53538e-17|
| BP2 |3.97295e-13|1.35561e-12|4.95424e-17|
| BP5 |7.85756e-13|1.26855e-12|5.29591e-17|

The new singlet term is small; the doublet and neutral contributions
are already present in zee/lfv_full.py and must not be added twice.
Native matching comparison is only BP2/BP5, not BP1; archived values
are independent reference evaluations, not native runs. No new
physical branching ratio or benchmark acceptance inferred.

## Reproduction
    python3 -W error external/sarah/zeerg_z_penguin_audit.py --scale /path/scale --reference external/sarah/benchmark_tree_reference.json --output /tmp/z-penguin.json

Needs NumPy, SciPy, the earlier scale-validation archive and the
two diagnostic scripts already on this branch. Executed locally
with the previously extracted archive and the reference subset.
Initial adaptive Fm quadrature produced roundoff warnings; replaced
with analytically integrated expression and near-degenerate expansion.
Final run with warnings-as-errors passed. Raw output supplied as
conversation artifact. Scope limited to physical scalar leading
non-dipole vector coefficients and static interference. Scalar finite
scheme/longitudinal Z and full gauge identities still open. Next
prioritize tau LFV and independent Barr-Zee validation; no scan.
