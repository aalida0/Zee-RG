# WP2/WP3 — restricted EPJC scope (2026-12-02)

**Implementation changed; standalone cross-checks passed; exact checkout validation pending. No production scan, LFV changes or benchmark promotion.**

## WP2
- Retain all 15 real quartic components and all four complex third-generation quark Yukawa couplings in the final 80-component RG state.
- Convert four-component charged-lepton D into its conjugate Weyl coefficient at the boundary. The PyR@TE top reference likewise requires complex conjugation of the up-type Yukawas on entry and their beta functions on return.
- Standalone reconstruction of the repository MV tensor algorithm with an independently differentiated scalar potential: 24 random complex top-only PyR@TE comparisons, maximum absolute beta residual 5.56e-17; eight complex f=0 comparisons with Ferreira, Lavoura and Silva (arXiv:1001.2561), 1.06e-17; full tensor closure 1.12e-16; 40 field-space quartic RG-identity comparisons, 3.13e-17.
- These tests are not a fully independent general Zee beta-function derivation. No new two-loop implementation.
- Independent BFB reduction (eliminate singlet norm and overlap magnitude) versus ten-field minimization: 13 cases, maximum difference 2.50e-10. This is numerical validation, not a proof of global minimization.

## WP3
Proposed restricted policy: tree-level mass inversion at Q0=max(BSM masses, mt) as the central LO definition, EP and existing hpole-sym as approximate sensitivity comparisons, Q0 and 2Q0 plus separate +/-2% yt and +/-3% gs variants. Mass hierarchy <=3 is a proposed domain restriction, not a physical bound. Retain the existing trilinear controls. No precision pole matching claim. The lightest-mass common threshold is no longer the proposed default.

Standalone checks of the exact archived BP inputs, using reconstructed tensor and EP routines:

| BP | tree Q0 | tree 2Q0 | EP Q0 | EP 2Q0 |
|---|---:|---:|---:|---:|
| 1 | 13.6073 | 13.8796 | 13.5356 | 13.7165 |
| 2 | >=16 | >=16 | >=16 | >=16 |
| 3 | >=16 | >=16 | >=16 | >=16 |
| 4 | 12.2618 | 12.4494 | 13.1316 | 13.4787 |
| 5 | 12.8191 | 12.8524 | 13.9042 | 14.1971 |

Values are log10(Lambda/GeV), right-censored at 16. All EP roots converged (maximum scaled residual <5e-10); maximum quartic shift <0.077. All five satisfy the proposed hierarchy and existing trilinear controls. Tightening rtol from 1e-7 to 1e-9 and grid from 30 to 100 per decade changes BP1/4/5 tree cutoff by <1e-6 decades. At these specific boundaries quark-phase projection makes a negligible numerical difference, but is no longer needed.

## Release gate
The standalone checks do not constitute execution of the exact checkout. No GitHub Actions run was observed. Run:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ZEE_INPUTS=modern2026
python -m pytest -q validation/test_complex_rg_audit.py validation/test_wp2_yukawa_reference.py validation/test_wp2_quartic_reference.py
PYTHONPATH=. python validation/complex_scalar_reference.py --repo
python gate2/wp3_boundary.py --bench all --output wp3_boundary_validation.json
```
The last command checks all 18 scheme/variant combinations per BP. Missing or unresolved variants cannot count as a robust pass. Revalidate the fixed-spectrum witnesses with the chosen policy before replacing manuscript results. The old 439-point archive remains exploratory. Section 4.1 and Appendix A must describe the actual complex one-loop flow, Section 4.5 must describe a controlled LO boundary plus sensitivity checks rather than precision matching, and Section 6 must only use new validation records. LFV remains a separate release requirement.
