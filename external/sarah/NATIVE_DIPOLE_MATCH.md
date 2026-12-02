# Executed matched-input one-loop dipole comparison

2026-12-02, user-uploaded zeerg-dipoletrace.tar.gz, BP2 and BP5.

## Box trace closure

The supplied box-cancellation.json gives maximum relative closure
5.788008450933171e-17, normalized to the sum of absolute summands,
and identical math.fsum results across the two bases in all six traced
VLL box comparisons. This demonstrates accumulation-level rounding
for the traced coefficients only; no general basis or gauge certificate.

## Dipoles

Parsed actual Fortran arguments and summands from run.log, reshaping
arrays in Fortran column-major order. Neutral left/right vertices obey
Hermitian conjugacy. Physical scalar vertex matrices taken from minus
the logged right-chiral couplings. Charged vertices from the logged
FvFecHm couplings. An independently executed explicit Dirac-numerator
Feynman-parameter quadrature, following gate2/dipole_xcheck.py with
16-point geometric panels, retained the native internal masses.
No benchmark refit. Both charged and neutral Goldstones included as
logged. Native K2 normalization -OA2/(2 e(MZ) m_parent) verified from
LowEnergy and exact logged charges and masses. The consistent
complex convention relation across all channels/topologies is
K2_FK = -conj(A_independent), same L/R labels. Document this convention
before combining with any two-loop amplitudes; no phase fit.

| BP | Channel | On-shell relative residual | Zero-external-momentum denominators |
|---|---|---:|---:|
| BP2 | mu e gamma | 2.8330148205e-8 | 5.1966839176e-10 |
| BP2 | tau e gamma | 8.2533879022e-5 | 2.8225528758e-7 |
| BP2 | tau mu gamma | 8.1250799349e-5 | 3.3370590249e-10 |
| BP5 | mu e gamma | 8.0066577564e-8 | 6.0799920893e-10 |
| BP5 | tau e gamma | 7.7703961324e-5 | 2.7532732944e-7 |
| BP5 | tau mu gamma | 7.7025640007e-5 | 3.3984637760e-10 |

Residual is Euclidean norm of complex chiral amplitude difference,
normalized to native norm. On-shell topology maximum <2e-4; charged
zero-momentum topology residuals <1.5e-15. Trace total closure and K2
normalization residual <6e-15. Mixed W-Hm, Hm-W, pure W and Z dipole
sums exactly zero in logged identity-basis massless neutrino runs.
Messages.out contains only two RGE iteration lines in each case.
Numerical matched-input one-loop scalar dipole gate PASS on these two
benchmarks; this is not full LFV or two-loop certification. The
executed standalone quadrature and raw comparison JSON are supplied
separately as conversation artifacts. The standalone quadrature
reimplements the existing independent projection method, not a direct
import of the repository module.

## Next gate: scalar penguin UV/scheme audit

Actual generated CalculatePengS2L2d/u and CalculatePengS4L have scalar
wave and vertex diagrams with B0, B1 and C functions. CalculateH2l
also contains a tree term and wave/vertex diagrams. Their presence
and small coefficients are not sufficient to establish finite
renormalised flavour-changing Yukawa vertices. Local Finite=1 is
used for finite rational terms and cannot simply be treated as a UV
pole switch. Need the actual linked common SPheno loop library,
settings/control and model loop couplings to establish the UV
subtraction and scale convention and a meaningful fixed-input
UV-pole diagnostic. Assess counterterms, scalar matching, then
gauge independence and Barr-Zee completeness. No further scan,
no benchmark promotion. Common-library array-bound warnings remain
open. No generated physics source changed in this step.
