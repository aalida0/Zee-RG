# Zee-RG SARAH model — step 1 (not yet native validated)

Source of physics: draft-11 sections 2.1–2.4 and Zee-RG commit 3c8f88545c03072bc81d51c7e48db10c8a4448e2.
No model or parameter file from Zee-Pheno has been imported. The three
SARAH input files are a new candidate for structural testing, not a
validated FlavorKit implementation. Do not use for a scan yet.

## Boundary and conventions
- Gauge group SM; two scalar doublets (1,2,+1/2) and charged singlet
  (1,1,+1). No extra fermions or Z2. Scalar potential includes all eleven
  quartics, with factors 1/2 on lambda1,2,5 and no factor on lambda_h.
- m11, m22, m12, ms2 are dimension-two parameters, MuZ dimension one.
  V contains -m12 H1†H2 + h.c. and +MuZ H1^T epsilon H2 S* + h.c.
  Check the native SU(2) contraction against the required charged off-diagonal
  -MuZ v/sqrt(2), not merely against eigenvalues.
- v1=v, v2=0 at the numerical boundary. Keep v2 symbolic when deriving
  tadpoles. The repository tb is **not v2/v1** in this basis. Independently
  defined quark matrices must satisfy Yu2=-tb Yu, Yd2=-tb Yd at the
  boundary. Use matched SM quark inputs with CKM; these are not supplied
  in the step-1 reference JSON.
- In the physical charged-lepton basis the four-component coupling is
  D=Y2_HG^dagger/cos(beta)-sqrt(2) tb m_E/v. The candidate two-component
  e^c l coefficient is Ye2W=D^dagger; confirm index order/conjugation
  explicitly in generated complex vertices (not just widths). The
  singlet term is Fzee/2 l.l.Splus with Fzee=2f in HG normalization.
  Verify relative signs with charged mixing and neutrino matrix.
- The scalar potential is real at the benchmark boundary, as in the draft.
  This first model separates CP-even and CP-odd blocks. It must not be used
  as a proof of renormalization closure with complex Yukawas; the complex
  quartic/counterterm extension may be needed in the subsequent step.
- Massless neutrinos at tree level are intentional. The arbitrary unitary
  rotation in the zero-mass subspace must not be mistaken for PMNS; compare
  the one-loop neutrino mass matrix later.
- The candidate reference JSON contains unrounded BP1, BP2, BP5 vectors
  with independently translated tree quantities. It is not an SLHA card
  or a new numerical LFV result. Complex entries are [real,imag]. The
  translation was evaluated using draft equations, with both charged
  eigenmasses checked against the archive (max absolute residual <1e-8 GeV).
  The neutral masses and mixing agree with the rounded draft Table 4.

## First native check (run locally from repository root)
```bash
SARAH_M="$(find "$HOME" -name SARAH.m -type f -print -quit)"
test -f "$SARAH_M" || { echo "Set SARAH_M explicitly"; exit 1; }
wolframscript -file external/sarah/check_model.wls "$SARAH_M" 2>&1 | tee /tmp/zeerg_sarah_step1.log
```
If multiple SARAH installations exist, explicitly choose the intended
4.15.x release. Record its version. Review every warning, check both
tadpole conditions, the three Goldstone directions, signed scalar
rotations, complex neutral vertices, the charged 2f vertex, and the
charged-scalar trilinears before accepting the model. The printed
matrices/vertices can contain conventions or unreduced expressions that
require inspection. No SPheno.m is intentionally provided at this step:
SPheno generation, SLHA mapping, CKM/SM input choices, one-loop neutrino
and LFV validation follow only after the native structural gate.

Status: **MODEL_CANDIDATE / NATIVE_CHECK_PENDING / LFV_UNRESOLVED**.
No RG runs, physics gates or production code changed. Mathematica/SARAH
was not available in the execution environment.
