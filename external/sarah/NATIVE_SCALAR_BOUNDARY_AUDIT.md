# Scalar-only boundary and Goldstone diagnostic at archived inputs

Executed 2026-12-02 with exact fields copied from benchmark_tree_reference.json
at 08183424908b02db16f5e4391569f66b7c1c4802 (BP1 cand801, BP2 cand1146,
BP5 cand784). Standalone calculation and full numerical JSON provided as
conversation artifacts. Repo script uses the same algorithms and original
reference JSON. No native build or parameter refit. No production import.

## Tree vertices and restricted gauge algebra
Reconstruct -d^3V from neutral Higgs-basis fields. Even cubic tensor entries
111=3lambda1, 112=3lambda6, 122=lambda3+lambda4+lambda5, 222=3lambda7,
times -v with rotations. Odd-odd-even tensors for even fields 1,2 are
[[lambda1,lambda6],[lambda6,lambda3+lambda4-lambda5]] and
[[lambda6,lambda5],[lambda5,lambda7]], times -v with rotations.
Also reconstruct neutral lepton and charged neutrino vertices from
Y1, D, F=2f, ZH/ZA/ZP. With real F and identity UV, charged c_L=-ZP_3 F,
c_R=-(ZP_1 Y1+ZP_2 D). All reconstructed vertices match actual native
BP2/BP5 traces (largest absolute differences 8.53e-14,1.42e-13, in cubic
GeV quantities). No use of native mismatched quark Yukawas for archive.

For massless neutrinos in identity basis, W and charged-Goldstone
flavour vertices are diagonal, Z/photon/neutral-Goldstone vertices diagonal.
All relevant offdiagonal entries checked zero at native BP2/BP5. With
D_em=D_me=F_em=0, a vector or Goldstone insertion on the internal
fermion/scalar line either enforces the missing direct flavour transition
or leaves only a flavour-diagonal self-energy. The pure W diagrams
vanish by unitarity; mixed W-H, Z-scalar triangles have no direct mu-e
Yukawa. This argument concerns the leading physical neutral-scalar
vertex with massless neutrinos, not the complete vector/box amplitude.
Numerical variation of only the internal G0/G+ squared masses
(0.1,0.2),(0.5,2),(2,0.5),(10,5),(100,100) leaves all computed vertex
entries unchanged exactly at native and all three archive inputs.
This is not a full R_xi gauge run.

External G0 need not be dropped merely because its tree coupling is
diagonal. In the zero-momentum reference, native norm 1.87045e-12 and
1.35504e-12 drops to 4.43e-25 and 3.27e-25 after substituting only
tree-consistent neutral masses from actual local v, quartics and
unchanged m22; ZH diagonalizes these matrices to rounding. Archive
norms <=1.43e-25. This isolates an artefact from mixing pole masses
with tree vertices at the tested approximation; not a full
Slavnov-Taylor identity at general momentum. G0 quark diagonal
scalar projection exactly zero (L+R); coherent scalar density
does not receive G0 or A exchange for real aligned diagonal quark
couplings. Longitudinal Z and pseudoscalar matching for full 3e
remain to be established. Do not remove Goldstones globally.

## Proposed boundary convention and leading log
Draft-11 section 4.5 specifies MS quartics at Q0=min(m_H,m_A,m_h1+);
it does not give a complete finite LFV Yukawa scheme. Proposal:
interpret D_em=D_me=0 as renormalised MSbar Higgs-basis Yukawa
entries at the same Q0, with positive diagonal renormalised tree
charged-lepton masses and co-moving VEV basis, finite external-leg
mixing retained. Use tree-consistent input in the leading one-loop
amplitude. Changing diagonal masses/couplings by a one-loop amount
changes that loop at higher order, but an offdiagonal finite
Yukawa redefinition shifts a tree vertex at the same order as
the loop. In another scheme D' = D + deltaD, deltaGamma_loop'
= deltaGamma_loop - deltaGamma_tree(deltaD); imposing zero
again without translating the finite term changes the physical
model. No arbitrary finite counterterm introduced. The proposed
boundary is not automatically equivalent to the previous archive's
implicit scheme or to the full one-loop matched variants.

Test: compute at Q0/2,Q0,2Q0 with same inputs and add induced
tree vertex from reduced mass-basis beta_D * ln(Q/Q0). Max
absolute residuals across all vertex entries at archive inputs:
2.20e-25 (BP1),2.34e-25 (BP2),1.18e-25 (BP5); native
5.34e-25 and 7.21e-25. This explicitly verifies the reduced leading
log cancellation, not full RG/scheme independence. Scalar
anomalous-dimension and VEV-basis consistency of the full
renormalisation still needs proof; finite Yukawa condition requires
explicit adoption, review and consistent matching in manuscript.

## Archived tree-boundary scalar-only estimates
Use v=246.21965, mh=125.13, exact benchmark Yukawas and masses,
aligned quark c_q/m_q=-(ZH_a1-tb ZH_a2)/v. The six-flavour
C_Xq/m_q is identical by tree alignment. Independent scalar
coefficients (L,R) from physical neutral exchange. Conservative
LO KKO ceiling for scalar-only rate assumes nonnegative light
fT summing <=1 and m_N<=0.94 GeV; no threshold running or unknown
matching terms. Direct physical scalar-only mu3e rate uses draft
Eq14, omits longitudinal-Z/G0 matching and all interference.
Results:
| BP | Q0 GeV | abs(C_Rq/mq) GeV^-3 | Al ceiling | Au ceiling | direct scalar-only mu3e |
|---|---:|---:|---:|---:|---:|
| BP1 |488.1882384|8.1645e-18|6.92790e-24|8.46384e-24|1.51324e-33|
| BP2 |471.4382498|5.4313e-18|3.06581e-24|3.74552e-24|6.20130e-34|
| BP5 |560.8096564|6.3138e-18|4.14314e-24|5.06169e-24|8.64249e-34|
These are conditional estimates for calculated terms, not bounds on
missing LFV or proof of acceptance. Never add rates incoherently.
Zero external momentum approximation, real F, CP-conserving tree
scalar boundary, texture zeros. No finite-scheme certificate,
no production integration, no scan.

Numerical refinement: exact f2=0 two-point finite moments
1-ln(s2/Q2), 1/4-1/2 ln(s2/Q2); use 32-node Gauss-Legendre on
geometric panels for positive masses. This avoids endpoint
adaptive-quadrature warnings seen in the initial archive run.
Final standalone run with Python warnings-as-errors completed.
Earlier calculation's results stable. Repository version has
same algorithm, not directly executed in this session; test it
with supplied archive before production integration.

Next prioritize singlet photon/Z monopole and mixed boxes, with
finite Yukawa scheme decision and full gauge matching kept open.
Native RGEs and QFV not part of this LFV follow-up.
