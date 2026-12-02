# Bosonic Barr–Zee: pure-doublet check and kinetic projection sensitivity

References: arXiv:2410.17313v4 Eqs.35,37–41,47,59–60,65–66;
arXiv:2512.17695v1 Eq.123 for the two-variable vacuum integral convention;
Ilisie arXiv:1502.04199. No execution of authors' GitLab software.
Independent analytic f11 against old HW6 integral in unmixed doublet
limit. f7 and f8a-e transcribed literally including electric charge e in
Eqs59/60, with c -> A matching from prior audit. Orthogonality of neutral
rotation permits the subtracted h1 expressions to be written as weighted
sum over h,H (A has q1=0). Doublet limit tests are algebraic evaluations,
not refitted physical 2HDM benchmarks.

Six tests: each archived charged mass separately assigned to a single
doublet, spectator weight zero, lambda_phiHH=a lambda3+b lambda7.
Maximum relative HW6 residual BP1 zero, BP2 1.94309e-16,
BP5 7.16874e-15. Reconstructed Phi(x,x) also tested against independently
implemented equal-mass dilogarithm kernel at eight ratios incl .25.
55 vs 80 decimal digit evaluation gives identical rounded float values
for all tested kernels. Final script executed with -W error.

The kinetic projection sum_a U_a^2 K_2HDM(m_a) is ONLY a candidate
sensitivity diagnostic. A general Zee gauge-complete extension has not
been derived; do not treat this as new physical rates or replace the
production W/HW5 subset with it. Terms 8d/8e cancel strongly (individual
values around e-6 vs total e-9 GeV^-1). A full diagram and Ward identity
audit is required to justify the charged-mass projection. Comparing the
projected sum to legacy W+HW5:
BP1 2.716754e-9 vs 3.410592e-9; BP2 5.244122e-9 vs 6.577445e-9;
BP5 5.605653e-9 vs 7.083249e-9 (GeV^-1).
The corresponding conditional tau_mu rates, coherently replacing only
W+HW5 in the previous selected diagnostic, are 1.7428115e-8,
1.7942043e-8,1.0966399e-8; changes -2.0496%, -3.7177%, -4.9746%.
Prior selected amplitude norm reconstructed from saved JSON and checked
against its recorded rate to 1e-10. No phase fit or uncertainty bound.

Mixed-mass HW6 is still the old integral, not independently validated.
Its off-diagonal trilinear part (difference of full and diagonal-only
legacy HW6 kernel) is -3.54186e-12, +8.53503e-12, +9.57707e-11 GeV^-1,
respectively. This is a diagnostic of the existing implementation.
The mass-basis Z charge matrix is U U^T/2 - sW^2 I. Nonzero
off-diagonal trilinear-times-Z weights are recorded; no missing
unequal-mass Z loop function inferred from the diagonal expression.
The pure-doublet check is not a validation of these mixed terms.
General threshold/degenerate limiting formulas for f7/f8/f11 not yet
implemented; tested inputs avoid singular denominators. No full Zee
gauge-independence or higher-order mu-e cancellation certificate.

Reproduce from repository root (new paths):
    python3 -W error external/sarah/zeerg_barr_zee_audit.py --reference external/sarah/benchmark_tree_reference.json --output /tmp/barr-zee.json
    python3 -W error external/sarah/zeerg_bosonic_bz_audit.py --reference external/sarah/benchmark_tree_reference.json --prior /tmp/barr-zee.json --output /tmp/bosonic-bz.json

Requires NumPy, SciPy, mpmath. Executed locally on the saved exact
reference subset and prior JSON. No production change, refit or scan.
Next derive Zee-specific mixed charged-scalar bosonic amplitudes;
keep BP1 higher-order corrections and complete tau LFV unresolved.
