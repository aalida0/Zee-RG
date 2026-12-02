# Prompt 4 — scalar matching audit (2026-12-02)

**Recommendation: retain full-hpole-sym only as a fixed-gauge diagnostic; modify/validate before headline release.** Baseline 2fd4d25f0035826461133f99c5d68c57e841ed52; draft 11 §4.5/Fig. 1/§4.6. No production scan or eligibility changes.

## Actual implementation
matching.py and matching_full.py solve for five real dimensionful parameters (m11²,m22²,m12²,mh²,mu) and four real quartics (l1,l4,l5,l6); seven spectator quartics treated as inputs. Fixed v=246.22 GeV at loop effective potential minimum, two real neutral tadpole conditions and seven real Hessian entries. Landau gauge MS-bar loop functions, scalar/vector/top; widths, light fermions, full Yukawa-sector scalar mixing and gauge-independent VEV conversion not implemented. Photon IR contribution treatment needs precise wording: code has massless-vector branches in B_SV and Lx; inspect charged pole treatment rather than claiming either full QED or no photon. Tadpole derivative uses regulated effective potential at iterated matched parameters; momentum-dependent self energy frozen at input tree card. Their difference is formally higher order only in a controlled expansion. This is not a full OS–MSbar conversion with external-leg conditions.

## Independent propagator derivation
Use the repository sign convention Gamma(s)=s I-Mtree²-Pi(s), including the loop factor in Pi. In input mass basis D=diag(mi²), matching at pair-specific s0 imposes Mtree²_ij + Pi_ij(s0)=D_ij (for nondegenerate states). Residual R_ij(s)=Pi_ij(s)-Pi_ij(s0), hence Gamma_ij(s)=-R_ij(s). In perturbation theory, the diagonal masses satisfy the pole condition through one loop if diagonal terms are matched and splitting is not tiny; offdiagonal shifts affect nondegenerate eigenvalues at second order but eigenvectors at first order, with admixture ~R/(mi²-mj²). Near degeneracy requires separate treatment.

At order one loop, field redefinition adds 1/2 deltaZ^T(sI-D)+1/2(sI-D)deltaZ. At the j pole, deltaZ_ij=2 R_ij(mj²)/(mj²-mi²) cancels the residual; at i, deltaZ_ji=2 R_ij(mi²)/(mi²-mj²). For Pi_ij=A+B s, hpole yields (2B,0), symmetric yields (B,B), max yields (0,2B). Thus mass-growing shifts can indeed arise from the slope B times mass gap, but the code has not completed wave-function renormalization, tadpole scheme conversion or observable-based mixing renormalization. Cannot call the complete shift a spurious artefact. The exact two-state toy test is supplied as validation/test_matching_kinetic_diagnostic.py, not a full Zee matching test.

## Archived comparison (not newly calculated)
Read results/matching/matching_BM{1,2}_*.json at baseline. These are historical BM1/BM2, not BP1–BP5. All values below are default variants. Last column is archive min over defined rematched variants only, meaningful as a complete minimum only if coverage is complete.
| Card | Prescription | matched l6 | BFB margin | log10 Lambda default | archive rematched min | complete |
|---|---|---:|---:|---:|---:|---|
| BM1 | full-hpole-sym | .015998 | .031565 | 12.530 | 12.316 | yes |
| BM1 | full-hpole-min | .016008 | .021316 | 12.776 | 12.555 | yes |
| BM1 | full-hpole-max | .016002 | .027655 | 12.625 | 12.426 | yes |
| BM1 | full-sym | -.050283 | .032825 | 13.378 | 12.928 | yes |
| BM1 | full-min | .016008 | .021316 | 12.776 | 12.555 | yes |
| BM1 | full-max | -.087151 | .028651 | 12.803 | 11.766 | yes |
| BM1 | ep k=1 | .021487 | .018977 | 12.663 | 12.481 | yes |
| BM2 | full-hpole-sym | -.240943 | .023983 | 13.208 | 13.022 | yes |
| BM2 | full-hpole-min | -.240945 | .024482 | 13.160 | 12.947 | yes |
| BM2 | full-hpole-max | -.240964 | .028742 | 12.734 | 12.525 | yes |
| BM2 | full-sym | -.333789 | -.026061 | boundary BFB fail | incomplete | no |
| BM2 | full-min | -.240945 | .024482 | 13.160 | 12.947 | yes |
| BM2 | full-max | -.363416 | -.036517 | boundary BFB fail | incomplete | no |
| BM2 | ep k=1 | -.233898 | .021882 | 13.458 | 13.256 | yes |

Central-vs-EP complete archived minima differ by 0.165 and 0.235 decades. BM1 full-max minimum 11.766 crosses the 1e12 tier. BM2 full-sym/max fail BFB at boundary although solver residuals are about 5e-14 and 9e-14. Central offdiagonal pole residual/v² is .1043 and .1230, while central selected-equation residual is ~1e-13. These are different diagnostics. Kappa=0.25/4 archival default log scales are 12.659/12.680 for BM1 and 13.449/13.496 for BM2. Historic records must not substitute for new BP tests.

## Threshold validity
Compute per point R=max(BSM mass)/min(BSM mass), max_i |ln(mi²/Q0²)|, mu²/(16 pi² m_min²), matched quartic shifts and minimum RG margin. Require consistency verified above the heaviest active state for claims about all states. A common-scale mass-independent full theory is a convention, not a sequential decoupling EFT; logs must be shown controlled. Restrict to moderate hierarchy if necessary; no universal cut derived here. Do not interpret finite solver failures or discarded variants as physical scales. The archived default BSM mass ratios are ~1.42 (BM1) and ~1.56 (BM2) yet prescription effects are already visible.

## Literature provenance and applicability
Denner, Dittmaier, Lang, arXiv:1808.03466v3, JHEP 11 (2018) 104, §2.1 Eqs. (2.1)–(2.6), especially Eq. (2.5) on offdiagonal OS field renormalization and Eq. (2.6) including tadpoles; sign differs by selfenergy convention. §3 treats mixing-angle schemes; fixed momentum is not by itself a physical S-matrix condition. Braathen et al., PRD 97 (2018) 015011, DOI 10.1103/PhysRevD.97.015011: low-scale matching can strongly affect UV scales; supports checking thresholds, not a particular Zee scheme. Schmidt & Vandeleur, arXiv:2512.17235v2, JHEP 06 (2026) 006, §2.2, §3.1 and App. A: sequential EFT matching under hierarchies, primarily neutrino operators, not a drop-in scalar pole matching. Martin, hep-ph/0312092, PRD 70 (2004) 016005, Eqs. 3.1–3.8, source of existing selfenergy engine (full independent diagram audit remains pending).

## Recommendation and manuscript
Retain fixed-gauge hpole as a clearly labelled sensitivity estimate, not a gauge-independent physical matching; remove categorical "kinetic-mixing artefact" language. For headline claims, use a theoretically specified mixing condition with field renormalization and tadpoles (or a consistently defined MS input plus explicitly approximate mass conversion); check pole residuals/eigenvector mixing with both charged and neutral physical poles. Need full CP consistency or bound omitted lepton CP-odd mixing at the matching boundary. If the physical input VEV is inferred from GF, its conversion is a separate missing contribution. Compare all existing variants, record mass and mixing residuals separately and include envelope of legitimate same-input schemes; don't automatically mix schemes without translating renormalized parameters. Define a moderate-hierarchy/perturbative domain from verified benchmarks. If no such validated prescription can be established, narrow claims to conditional one-loop fixed-gauge sensitivity; do not use full physical UV certification.

Next: validate BP1–BP5 and stratified fixed-spectrum cards, check masses/tadpoles/mixing residuals, numerical precision, hierarchy/logs and trilinear expansion, then recompute entire matched RG record and tier labels for any boundary-changing revision (all required nominal variants plus diagnostics). Tree-only quantities unaffected only if tree inputs/definitions unchanged. Update Fig. 1 and Secs. 4.5/4.6 and fixed-spectrum conclusions accordingly.

Blocker: actual checkout failed DNS; no new full model numerical runs. Archived table and analytical derivation inspected; diagnostic scripts staged, no production changes. No new scan or benchmark promotion.
