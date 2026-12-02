# Restricted interference check and extra connected mixed Weyl box

Executed 2026-12-02. This report supersedes the completeness implication
of the previous singlet/mixed reference. No production modification.

## External literature limit
Toma and Vicente, JHEP 01 (2014) 160, arXiv:1312.2840,
Eqs. 13, 16, 20--22 and Appendix A. In the massless internal neutral
fermion limit F2(0)=1/6, G2(0)=1/3, D1(0,0)=-1.
For the purely L chiral stripped Yukawa F, the existing Zee-RG
A_R=-A_D(TV), a_L=-A_ND(TV) and direct C_LL=e^2 B(TV)/2.
The factor 1/2 is required because Eq20 uses one same-chirality
spinor contraction whereas Zee-RG antisymmetrizes the two electrons;
commuting-spinor LL Fierz gives the negative exchanged contraction.
The usual direct connected box sign also follows from four i
vertices, four i propagators, no closed fermion loop, and the
Wick-rotated numerator k^2 -> -k_E^2, giving -I_v/(64 pi^2).
Independent explicit spinors and finite-electron-mass Dalitz integral
normalized to Eq22 prefactor 3 e^4/(8 GF^2) give Gram entries
(AND,AD,B): at m_e/m_mu=.00483633, diagonal .9995323104,
21.1042060027,.1665731484, offdiagonal -1.9988778361,
+.3331774370,-.6662926142. Compared with leading small mass formula,
max relative difference 5.6110936e-4; at .001, 2.3999273e-5.
No imaginary Gram entries. LL and LR commuting-spinor matrix
Fierz identities exact. This checks only this chiral limit,
not a new independent full Z/scalar/semileptonic sign certificate.

## Mixed Weyl contractions
Take external order A=in L, B=out L, C=out R, D=in R. The Weyl n
fields are at A,C, conjugates at B,D. Write the four vertices
with n (or its conjugate) first. Normal Wick pairing AB/CD has
positive permutation sign and momenta k,-k. The extra AD/BC
pairing has positive permutation sign, minus from reversed BC
fermion contraction, momenta k,k. Connected scalar pairing
for the normal contraction is AC/DB; for the extra it is AB/DC.
Both have the same scalar loop integral for given masses; explicit
2x2 sigma-matrix tensor checks give opposite relative sign for
the two numerator contractions exactly. Crucially the normal
scalar weights are (U*S)_a (U*S)_b, but the additional contraction
weights are U_a^2 S_b^2. The latter survives the unmixed limit.
The initial guess of mixing-suppressed extra contribution was
incorrect, and was rejected by the isolated Fortran check.
With X=F^T D and B_ab=int_0^1 dt/[(1-t)m_a^2+t*m_b^2],
candidate extra C_RL= X_e_mu conj(X_ee) U^2 B S^2/(64pi^2),
extra C_LR= X_mu_e conj(X_ee) U^2 B S^2/(64pi^2).
The normal coefficients are as in the previous reference.
The extra contraction is not the identical-electron exchange
of the normal graph. Use only one topology representation;
do not add the complete crossed native routine or duplicate
Fierz-equivalent external permutations. Independent specialist
review of full mixed amplitudes, including other gauge diagrams,
remains necessary.

Exact source SHA256 02210346cd157352302ce74c9059280f1ea1794a9c495206330e6c49c5c3dc12.
Box4L contains only charged-scalar FSSF order2, but Box4Lcross
has Hm,Fv,conj[Hm],Fv SFFS order1, with incoming-incoming
contraction on the i4 neutrino line, and order3 external permutation.
LowEnergy_ZeeRG calls Box4Lcross only for four tau index choices,
not 2111. Locally compiled ONLY order1 physical charged scalar
block plus original declarations/initializations and normalization,
against original common loop library. Goldstone vertices zeroed to
select exactly the two physical scalars; no physical model change.
Compare raw isolated VRL,VLR with minus the candidate L_eff.
Normalized complex vector residual BP2 4.8608181e-16, BP5
1.7111629e-16. With artificial complex antisymmetric stripped vertex
probes including nonzero F_e_mu, residual 1.6406299e-16 and
1.6412646e-17. This tests complex vertex algebra, NOT full native
complex-F SLHA mapping. No assumption of cancellation of additional
gauge contributions away from the restricted benchmark texture.
Archive tests: unitary n-basis covariance, charged state relabeling,
unmixed normal zero and unmixed extra nonzero. All passed.

## Numerical archive estimates
| BP | normal abs RL | extra abs RL | coherent abs RL |
|---|---:|---:|---:|
| BP1 |1.1987677e-29|6.9654723e-28|6.8455956e-28|
| BP2 |1.0172490e-29|5.5366245e-28|5.4348996e-28|
| BP5 |9.7847350e-30|5.2431417e-28|5.1452944e-28|
Coherent LR magnitudes 3.2954118e-31,1.7559366e-31,1.5521284e-31.
All GeV^-2. Previous reference underestimated mixed coefficients.
These values alone do not bound omitted amplitudes or certify rates.

## Reproduction
    python3 external/sarah/zeerg_operator_sign_audit.py --reference external/sarah/benchmark_tree_reference.json --source /path/native/Observables/FlavorKit_LFV_ZeeRG.f90 --output /tmp/operator-sign.json
    python3 external/sarah/zeerg_weyl_crosscheck.py --native /path/native --common /path/common --scale /path/scale --output /tmp/weyl-cross.json

Both executed on exact uploaded sources and archive reference, with
NumPy, SciPy and gfortran. Source paths follow prior singlet audit.
Do not use python -O (assertions are diagnostic gates). Raw outputs
provided as conversation artifacts. The earlier reference remains
available as a normal-contraction-only diagnostic, not a full mixed
box evaluator. Next verify remaining Z/scalar/semileptonic conventions,
general-gauge and tau amplitudes, and Barr-Zee completeness before
production integration. No refit or new scan.
