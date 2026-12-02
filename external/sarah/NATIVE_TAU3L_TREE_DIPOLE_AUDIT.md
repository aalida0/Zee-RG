# Tau three-lepton tree and dipole subset audit

## Scope
No production changes. All six charged-lepton channels with a negative tau,
two negative final leptons and one positive final lepton. Scalar tree exchange
and matched-input one-loop physical-scalar dipole terms only. Constant dipole
form factor approximation for the virtual photon. No vector penguins, boxes,
loop scalar vertices or full two-loop matching in these rates. No tau
semileptonic calculation yet. In particular the restricted mu-e gauge and
texture-zero scalar-vertex arguments must NOT be reused for tau transitions.

Tree coefficient C_XY = sum_a Lambda_X(j,I)*Lambda_Y(k,l)/m_a^2 with
Lambda_R=Lambda, Lambda_L=Lambda^dagger. Evaluate direct and exchanged
external contractions with a relative minus sign; include 1/2! only if
the two negative leptons are identical. The exchanged scalar amplitude
is automatically zero for mixed final flavours on this texture because
D_e_mu=D_mu_e=0. Dipole allowed only for a flavour-diagonal oppositely
charged pair. Thus tau->mu- mu- e+ and tau->e- e- mu+ have identically
zero tree and photon-dipole contributions here, NOT zero total rates.

Use explicit massive Dirac spinors, the previous sign-audit gamma matrices,
the dimensionless Dalitz domain and a composite Gauss-Legendre integration.
Keep coherent tree-dipole interference as a complex Gram matrix. Use
alpha(0) and Gamma_tau=hbar/(290.3 fs). Native diagnostic uses native
running lepton masses also for phase space (not physical prediction);
archive calculation uses physical charged-lepton masses and the same
fixed lifetime. Native and archived inputs must not be mixed.

## Numerical tests
BP2/BP5 exact scalar tree Wilson coefficients match raw native TSO4lS*
(or TSO4lS*cross for distinct negative leptons) at all six channels
with zero printed residual. Tree coefficients have the SAME sign,
unlike the raw loop coefficients previously audited. Verify exact
logged internal masses and charged/neutral lepton vertices against
both native dipole transition traces before combining. Independent
dipole JSON from previous native_dipole_comparison.py zero momentum
run; input hash binding of JSON itself to trace is not enforced by
this script; use only the corresponding supplied result. Integration
n=8 versus n=10 max relative discrepancy of nonzero tree, dipole
and subset rates 2.331e-5. Final matched-input run with -W error passed.
Massless scalar test at all final m/M=.001 reproduces the published
leading expression (Porod, Staub, Vicente, EPJC74 (2014) 2992,
arXiv:1405.1434), same-charge and distinct-flavour final states,
LL and LR single coefficients, maximum relative error 2.800e-5.

| mode | BP2 tree+1L dipole | BP5 tree+1L dipole |
|---|---:|---:|
| eee |3.93303e-18|3.94611e-18|
| mumumu |1.32012e-14|3.78262e-15|
| emumu |5.46540e-18|2.91390e-18|
| muee |1.59853e-14|1.38328e-14|
| mm_eplus |0|0|
| ee_muplus |0|0|

## Production normalization finding
zee/hgmodel.py generic l3 uses an extra KAPPA3=0.25 factor.
For identical final negative leptons, Gamma = M^5/(512 pi^3)
times [(|CLL|^2+|CRR|^2)/24+(|CLR|^2+|CRL|^2)/12].
Relative to massless leptonic weak width this is
[(|CLL|^2+|CRR|^2)/2+|CLR|^2+|CRL|^2]/(32 GF^2).
Thus the extra KAPPA3 is unsupported by the actual Lambda convention.
Archive lfv_benchmarks.json Lambda and masses, with its exact
BR_tau->mu nu nu=.1739, reproduce the saved tree-only tau_3mu with
KAPPA3=0.25 at BP1/BP2/BP5 exactly (relative <1e-10).
The massive phase-space result raises the tree-only branching ratio
by 3.7513, 3.8123, 3.8221, respectively. Finite lepton masses and
fixed lifetime explain why ratios are not exactly 4. No blind edit:
review the historical texture calibration test before replacing
production l3 and re-evaluate existing points, not a new scan.

| BP | archived tree | massive physical tree |
|---|---:|---:|
| BP1 |5.42915e-15|2.03665e-14|
| BP2 |4.20748e-15|1.60402e-14|
| BP5 |1.26350e-15|4.82924e-15|

## Archived dipole transfer diagnostic
The previous archive contains tau radiative BRs (one-loop plus selected
two-loop terms), not all complex dipoles in that JSON. Compute the
2x2 Hermitian quadratic form for dipole-only tau 3l rates with finite
physical masses using four amplitude probes (L,R,L+R,L+iR), and
take its eigenvalues divided by the archive production normalization
BR_tau_l_nunu * 48 pi^3 alpha/GF^2. This brackets the possible
dipole-only three-body contribution for fixed archived dipole norm
within the constant form-factor approximation, without choosing
unknown relative phases. Not an uncertainty band for the full rate,
not a bound on omitted higher-order terms. No incoherent addition
of partial rates. The dominant archived tau_mu_g is still subject
to the independent Barr-Zee validation.

| BP | conditional dipole-only tau->3mu | conditional dipole-only tau->mu ee |
|---|---:|---:|
| BP1 |[3.886,4.329]e-11|[1.845,1.869]e-10|
| BP2 |[4.071,4.536]e-11|[1.933,1.959]e-10|
| BP5 |[2.522,2.810]e-11|[1.198,1.213]e-10|

Archive local execution used exact copied relevant Lambda entries
and archived BRs from results/validation_higgs_lfv/lfv_benchmarks.json,
ref 6bde97c, with unused tau-tau entries omitted (zero placeholder).
No refit. Repo runner reads the actual full file. Numerical outputs
retained as conversation artifacts. No claim of complete tau gate.

## Reproduction
    python3 -W error external/sarah/zeerg_tau3l_tree_audit.py --scale /path/scale --dipoles /path/native_dipole_zero_momentum.json --dipole-logs /path/lfv-dipoletrace --output /tmp/tau-matched.json
    python3 external/sarah/zeerg_tau_archive_audit.py --archive results/validation_higgs_lfv/lfv_benchmarks.json --output /tmp/tau-archive.json

Next: complete tau non-dipole Wilson coefficients including crossed
boxes, nonzero-tree scalar counterterms and general gauge terms;
tau semileptonic channels and independent two-loop Barr-Zee dipoles.
No benchmark promotion or new scan.
