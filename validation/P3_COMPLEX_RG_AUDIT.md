# Prompt 3 — complex-quartic RG audit (2026-12-02)

**PARTIALLY_VALIDATED; production scan blocked.** Baseline: 2fd4d25f0035826461133f99c5d68c57e841ed52 (v6v7-merge). Draft 11 §4.1, §6, Appendix A. No archived eligibility changed.

## Findings and scope
- Non-GUT g' convention: adding an SU(2) doublet of Y=1/2 and complex singlet Y=1 adds (1/6+1/3,1/6,0), giving b=(22/3,-3,-7). Analytical check.
- The scalar tensor uses canonical real fields H=(phi_R+i phi_I)/sqrt(2) and V4=T phi^4/24. Eleven quartic names correspond to fifteen real components; Im(l5,l6,l7,l10) allowed. Gauge and scalar closure plus Yukawa antisymmetry require explicit full-tensor reconstruction.
- rgfull.py explicitly extracts Re(beta_yt, beta_rho_t, beta_yb, beta_rho_b) and neglects first/second-generation quarks and CKM. Thus "full Yukawa" is not literally complete. For Y1_tau=.02, Y2_tau=.5i, yt=.8, rho_t=yb=rho_b=f=0, scalar anomalous-dimension mixing alone gives beta_rho_t=-i*0.8*0.02*0.5/(16 pi^2) = -5.0660591821e-5 i. The other Yukawa structures cannot generate a quark H2 coupling on this boundary; gauge term also zero. Numerically evaluated with independently constructed six-Weyl toy tensors. Legacy RHS projects it away. Not a claim that the five actual witnesses shift significantly.
- Existing PyR@TE export validation/pyrate_RGEs_2loop_full.py independently contains all 11 complex quartic expressions but only yt,rho_t Yukawas. It cannot certify bottom/lepton/f contributions. Draft §4.1 comparison and Appendix A refer to the real top-only subspace.
- The lepton texture is not imposed at every scale by rgfull, but Y1 need not stay diagonal. Do not silently reinterpret running basis as a running charged-lepton mass basis; quark alignment is boundary only unless symmetry proves closure.
- rgcomplex_audit.py is an opt-in prototype with 80 real ODE variables (legacy 76 + 4 imaginary quark components); it retains the complex quark RHS and provides full Yukawa and quartic reconstruction residuals. Same tensor engine, not independent. No production integration changed.

## Independent scalar checks
For lh>0, completing the square in s gives s*=max(0,-B/(2 lh)); reduced V=V2-min(0,B)^2/(4 lh). Normalize x+y=1; pure singlet checked separately. For lh=0 the exact condition is B>=0 AND V2>=0 on the compact domain; any negative B gives an unbounded direction. Existing vred tolerance B<-1e-12 can miss an arbitrarily small negative B, but production rejects lh<=0 so no demonstrated false acceptance. Strict positive BFB margin and exact flat directions must be distinguished. BFB is quartic-only; flat directions can require lower-order analysis for the full potential.

Standalone complex_scalar_reference.py constructs quartic coefficients with symbolic polynomials, multiplies by factorials, and compares direct 10-field constrained minimization with reduced coordinates. Fix x+y=1 for both; do not compare this margin to V/|phi|^4. Five random complex cases and three near-flat portal cases (epsilon = -1e-5,0,+1e-5) executed locally in NumPy/SciPy/SymPy. Max reduced vs direct difference 1.62e-13; rephased scattering spectrum max difference 4.0e-15. Pure doublet max eigenvalue 3*l1 and complex singlet 4*lh passed. These checks are finite numerical evidence, not certified global minimization. Direct comparison with actual repository vac/rgeq/bfb2 is staged (--repo), not executed locally due network checkout blocker.

## Evidence ledger
| Gate | State | Basis |
|---|---|---|
| Gauge coefficients | PASS | representation counting |
| Complex top/scalar PyR@TE crosscheck | UNKNOWN | executable test staged, repo checkout not executed |
| Complex quark projection | FAIL legacy | explicit nonzero beta above |
| Complex-quark prototype closure | UNKNOWN | implementation staged; no integration/independent beta verification |
| Scalar reduction and scattering normalization | PASS scoped | eight independent numerical cases and limiting eigenvalues |
| Production complex BFB/uni crosscheck | UNKNOWN | --repo comparison staged |
| Full flavour beta verification | UNKNOWN | independent general model export still needed |
| BP1–BP5 and fixed-spectrum A/B/C/D trajectories | UNKNOWN | runner staged; no new run |
| Production release | STOP | not all mandatory gates closed |

## Next decisive checks
Run python -m pytest -q validation/test_complex_rg_audit.py and PYTHONPATH=. python validation/complex_scalar_reference.py --repo on actual clone. Generate independent PyR@TE 3 or RGBeta model including both doublets, charged singlet, general lepton matrices and antisymmetric f; match f factor-of-two, conjugation, and field basis explicitly. Validate beta functions pointwise with independent expressions, including complex top and bottom; use random complex cases, gauge-only f, CP/rephasing and limits. Compare A/B/C/D on BP1–5 using validation/compare_complex_benchmarks.py, default same central boundary, repeat rtol and grid; then all required variants and stratified fixed-spectrum records. This runner does not promote points or launch a parameter scan. Verify input conventions for Y2 and archive provenance. Recompute tier eligibility before replacing any existing scale.

## Proposed draft changes
Section 4.1: distinguish real top-only screen, full lepton/third-generation real-projected flow, complex-quartic flow with projected real quarks, and the proposed complex-quark evolution. State neglected light-quark Yukawas and CKM. Explain texture is a boundary assumption; report any discarded tensor components and benchmark impact, not just quartic residual. Appendix A explicitly labels real top-only formulae and cites independent complex-top expressions; provide complete full-flavour beta derivation/export before claiming full validation. Do not claim full complex one-loop RG validation on evidence restricted to top-only.

## Literature
- PyR@TE 3, arXiv:2007.12700.
- Thomsen, RGBeta, arXiv:2101.08265, EPJC 81 (2021), DOI 10.1140/epjc/s10052-021-09142-4. Independent implementation route, not executed.
- Oredsson, 2HDME, CPC 244 (2019) 409–426. Independent complex 2HDM limit only; no charged singlet.
- Herren et al., gauge and Yukawa coupling beta functions of 2HDMs, PRD 97 015016 (2018), DOI 10.1103/PhysRevD.97.015016.
- Schmidt & Vandeleur, arXiv:2512.17235v2, JHEP 06 (2026) 006, §2 Eq. 2.3 and §3/App. B. Their EFT running is not a full-theory scalar beta reference.

Runtime limitation: GitHub connector read/write available; sandbox git checkout failed DNS; no Mathematica executable. No fresh full-framework generation or benchmark trajectories, no plots of uncomputed quantities, no production scan.
