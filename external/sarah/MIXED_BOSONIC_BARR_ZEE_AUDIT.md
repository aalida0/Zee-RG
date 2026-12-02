# Unequal-mass transverse charged-scalar Zgamma and HW6 kernel audit

Diagnostic only. CP-even neutral scalar, real charged-state mixing, soft
external photon, leading external lepton mass approximation, fixed archived
tree inputs. Not a complete electroweak matching calculation.

References: arXiv:2106.08332, EPJC81 (2021)1148, Eq D.20,
DOI 10.1140/epjc/s10052-021-09956-2; arXiv:2410.17313v4 (f10);
Ilisie arXiv:1502.04199.

For squared mass ratios a,b=m_i,j^2/m_phi^2, y=m_Z^2/m_phi^2,
w=x(1-x), the two photon placements in the scalar triangle sum the
numerator weights x(1-x)^2 and x^2(1-x), leaving w. Integrate the
soft transverse coefficient over the outer Euclidean momentum:
F_Z(a,b;y)=-int_0^1 dx int_0^infty dt w*t /
[(t+1)(t+y)((1-x)*a+x*b+w*t)].
It is symmetric under a,b exchange and reduces to f10 of v4 for a=b.
The outer radial integral is evaluated using partial fractions with
the y=1 limit implemented; checked against independent nested quadrature.
Sum ordered charged indices with trilinear lambda_phi,ij*gZ_ji, where
gZ=UU^T/2-sW^2 I and all couplings retain the prior diagonal convention.
No ad hoc averaging of diagonal loop functions.

Inner triangle check: analytically continue D.20 to sZ=-t,
s_phi=-t+delta, take delta->0. With masses squared A,B and
D=(1-x)A+xB+t*w, its bracket divided by delta tends to
-int dx w/D /2. Independently evaluate B0 finite difference and both
C0 orientations with 55-digit arithmetic for delta=1e-5,1e-8
in scaled mass units. Six tests per benchmark, t=0 and m_H^2.
Max relative residual at smaller delta BP1 2.47033e-9,
BP2 2.30381e-9, BP5 1.66755e-9. Tests validate the transverse
scalar form factor, not all off-shell electroweak amplitudes.
Equal-mass f10, mixed-mass symmetry and nested integration test
max relative 8.30270e-15. Reconstructed diagonal amplitude agrees
with previously stored independent diagonal charged-Z contribution
for both tau transitions (gate 1e-8).

HW6: alternative radial representation of the existing finite
difference of G functions. For outer charged mass k, inner mass l,
z=(l^2*x+m_phi^2*(1-x))/(k^2*w), y=m_W^2/k^2,
the integral multiplying the prior HW6 trilinear factor is
int dx x*R(z,y)/k^2, R=int dt t/[(t+1)(t+y)(t+z)].
Avoids the explicit k^2-m_W^2 difference quotient. This proves
numerical equivalence of the old integral, not independent
diagram-level completeness for unequal masses.
State relabeling, sign rephasings, and arbitrary real orthogonal
rotation of artificially degenerate charged masses all pass.

| BP | diagonal Z | offdiag Z | HW6 full | HW6 relative residual |
|---|---:|---:|---:|---:|
| BP1 |1.31099052e-12|1.49530433e-13|5.88438618e-11|7.16039e-14|
| BP2 |-6.62317437e-12|-1.41001036e-12|1.24699517e-10|7.58694e-14|
| BP5 |-3.30907411e-13|-9.30855815e-12|7.18472040e-11|1.05956e-13|

Kernels in GeV^-1 multiply D[J,I]/m_I (and conjugate D[I,J]/m_I).
Maximum basis test relative residual across all tests 5.53086e-16.
Offdiag HW6 already included in prior rates; do not add twice.
Conditional change to selected Step22 tau_mu BR from transverse
offdiag Z only: +0.000444%, -0.003969%, -0.031736%, respectively.
Conditional Step23 kinetic projection plus new transverse Z:
1.74281934e-8,1.79413174e-8,1.09628284e-8. These are sensitivity
diagnostics, not newly accepted physics rates.

Reproduction:
    python3 -W error external/sarah/zeerg_mixed_bosonic_audit.py --reference external/sarah/benchmark_tree_reference.json --prior /tmp/barr-zee.json --bosonic /tmp/bosonic-bz.json --output /tmp/mixed-bosonic.json

Inputs are previous two audit JSONs and benchmark_tree_reference.json.
Executed with the exact archived reference subset and provided prior
JSONs. NumPy, SciPy, mpmath. All assertions passed with -W error.
No production change or new scan.

Remaining limitations: the soft transverse Z form factor is a
calculated subset; no proof of full R_xi/Goldstone cancellation of
the Zee-specific bosonic set, or of the U^2 kinetic projection.
The full mixed HW6 diagram derivation is not independently checked.
Potential CP-odd/mixed, longitudinal, and other gauge-sector terms
must be classified before declaring completeness. Higher-order
corrections to the cancellation-sensitive mu-e one-loop structure
are not controlled by these direct-D Barr-Zee checks. No benchmark
promotion. Next focus on the electroweak Ward identities and
a defensible uncertainty prescription for mu-e rather than
repeating numerically tiny subset checks.
