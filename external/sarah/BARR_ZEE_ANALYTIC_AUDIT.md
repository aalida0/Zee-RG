# Selected Barr–Zee amplitude audit (2026-12-02)

References: Altmannshofer et al., JHEP06(2025)156, arXiv:2410.17313v4
(https://arxiv.org/html/2410.17313v4), erratum JHEP07(2026)184
(DOI 10.1007/JHEP07(2026)184); Ilisie, JHEP04(2015)077,
arXiv:1502.04199. The 2026 erratum corrects the neutral fermionic
LFV expressions, so use v4 Eqs 54,55. This is a transcribed analytic
comparison, NOT execution of the authors' public GitLab code.
GitLab clone failed because the execution environment cannot resolve
gitlab.com. No independent full bosonic matching performed.

Conventions: from Eq11 rho_l^dagger=D/sqrt2, rho_u=-tb*m/v,
rho_d^dagger=-tb*m/v. q1=(sba,cba,0), q2=(cba,-sba,i).
Eq48 in the existing amplitude convention maps c_X=-8*pi^2*v^2*A_X.
The charged-doublet one-loop limit (Eq52) fixes this sign relative
to the existing negative charged dipole; daughter-mass-suppressed
terms in the paper are dropped. Neutral Yukawas retain the complete
complex diagonal tau entry. Algebraically reduce corrected Eqs54/55
to S,P; compare independent dilogarithm expressions for f1,f2,f9
with direct quadrature of the old FH,FA,F2, including Z divided
differences. Eight kernel points 1e-6 through 100 incl .25 threshold
pass normalized residual 1e-9. Old fermion and charged-scalar photon
families agree for both complex chiralities and both tau channels.

Use Eqs56,28-31 for the dominant charged-current tb contribution.
At fixed m_b=0 the full integral in dipfull.bz_HW set4 and published
analytic expression coincide. Apply U_a^2 projection to each
charged eigenstate, valid for these diagram families with the two
doublet vertices and massless external neutrino. Physical mb
comparison retains the bottom mass term in the analytic expression
but drops its propagator-mass dependence; small discrepancy expected.
No gauge-complete validation of arbitrary singlet mixing implied.
Exact kernel residuals at BP1/BP2/BP5 (tau_mu):
fermions 8.6153e-15,1.6820e-15,1.2335e-14;
charged photon 3.1134e-16,5.0065e-16,2.8297e-15;
HW4 physical mb 1.8783e-4,1.9287e-4,1.5258e-4;
HW4 zero mb 8.1183e-14,4.7910e-14,6.7398e-13.
No fitted phases or signs.

Candidate omitted terms: neutral charm, charged-current charm and
tau (Eqs57,58, use leading light-mass approximations), diagonal
charged-scalar Z (Eq63/64 with diagonal projected Z charge
U_a^2/2-sW^2). Off-diagonal Z interactions NOT included; diagonal
term alone is not certified as the full gauge-invariant Zee class.
Use diagnostic m_c=1.27 GeV (not weak-scale running mass); retain
existing m_t=172.5, m_b=4.18, alpha(0), SW2=.231, EW masses, v and
archived Yukawas; CKM identity as in corresponding paper
approximation. These choices do not establish the final SM/QCD
matching scheme.

Reconstruct the original one-loop expansion and W, HW5, HW6
kernels by direct quadrature of the existing expressions (not an
independent validation of them), avoiding the interpolation table.
Coherently combine amplitudes. Reproduction of the archived tau_mu
rates at BP1/BP2/BP5 relative differences ~8.1e-6,1.27e-5,1.66e-5.
| BP | old exact kernels | candidate selected | relative change |
|---|---:|---:|---:|
| BP1 |1.7765938895e-8|1.7792802321e-8|+0.1512%|
| BP2 |1.8613570729e-8|1.8634824337e-8|+0.1142%|
| BP5 |1.1529743713e-8|1.1540492011e-8|+0.0932%|
Candidate replaces HW4 with analytic small-mb approximation and
adds the four calculated terms; W and HW5/6 unchanged. These are
NOT new production rates or theory uncertainty estimates. The
calculated changes are small, but the omitted bosonic kinetic
terms and complete mixed charged-scalar potential contributions
are not bounded. Eq53 and Sec6 explain why a subset of the bosonic
diagrams may be gauge dependent. Two-loop structures proportional
to the vanishing direct D_e_mu/D_mu_e do not solve the BP1
cancellation-sensitive mu-e higher-order problem. The paper
explicitly omits radiative corrections to existing one-loop
coupling structures; such terms can matter at BP1. No claim
of complete two-loop Zee dipoles or certified EDMs.

Reproduction:
    python3 -W error external/sarah/zeerg_barr_zee_audit.py --reference external/sarah/benchmark_tree_reference.json --output /tmp/barr-zee.json

Requires NumPy, SciPy, mpmath. Executed locally on exact relevant
reference fields, with numerical warnings treated as errors.
Degenerate divided-difference limits not implemented in this
diagnostic; tested benchmarks are nondegenerate. Do not use -O.
Raw JSON supplied as conversation artifact. No source changes
to production dipfull or solver, no scan or refit. Next use
gauge-complete general-2HDM bosonic calculation as independent
doublet-limit reference and derive the Zee-specific mixed charged
scalar extension. Assess cancellation-sensitive mu-e two-loop
terms separately.
