# V5 implementation: checklist, changelog, GO/NO-GO

Status words: PASS = computed and tested; FAIL; UNRESOLVED = computed or analysed but a stated gap remains; NOT_RUN = written/planned, no computation done. Full suite: 301 passed, 1 skipped.

## Checklist
| Item | Status | Note |
|---|---|---|
| P0.1 b->s gamma stable loop functions, linear-regime class | PASS | commit c673532 |
| P0.2 Delta m_Bs two-charged-state boxes, 2-sigma window R in [0.897,1.110]; B->tau nu rule | PASS | commit 80d4126 |
| P0.3 Universality complete rate (Michel interference, LNV channel, spinor-trace check) | PASS | commit c673532 |
| P0.4 Non-dipole LFV: photon+Z penguins (UV finite, Ward identity), boxes, mu->3e (spinors, antisymmetrised), conversion (KKO) | PASS for included amplitudes | commits fd5220f, 91c4677; 22 tests |
| P0.4 Higgs penguins, S^(N) overlaps, Goldstone/gauge loops, f-channel | UNRESOLVED | Higgs penguin estimated 1e-5..1e-6 of vector amplitude at one witness only; not a general bound |
| P0.4 Relative dipole-vector sign | UNRESOLVED (supported) | rests on dipfull a_mu anchor, Ward identity, Born check; no fully independent check |
| P0.5 Nominal/stress status layer, duplicate-boundary provenance, strict lambda_h and numerical BFB band | PASS | commit 77d4af1; 7 tests |
| P0.5 Two-loop sensitivity on representative points | UNRESOLVED | only existing results/corrected/two_loop_matched_* records |
| P0.5 Goldstone IR documentation | NOT_RUN | |
| P0.5 Trilinear thresholds | NOT_RUN | need pilot; indicator is recorded, not a cut |
| P0.6 Vacuum search: mass-scaled starts, residuals, distinct minima, deep-minimum regressions | PASS | claim limited to "no deeper tree-level minimum found" |
| Reference chi2 (global multistart under final gates) | NOT_RUN | re-polish from stored best gives 5.61782 (upper bound on the minimum) |
| Pilot (20-40 starts, 100-200 validated candidates, screen error rates) | NOT_RUN | |
| Freeze of thresholds, seeds, hashes, schema, NuFIT interpolation, m_bb input | NOT_RUN | depends on pilot |
| P1 text: flip bracket, C_HA scope, mu->3e/conversion text, phase convention, trilinear diagnostic, fraction language, abstract | PASS | draft commit 3b7db9e |
| P1 text: Fig. 1 typography, bibliography audit, m_H^-4 claim, BZ zero-check wording, DY wording | NOT_RUN | not touched in this pass |
| Results and Conclusion sections | NOT_RUN | intentionally empty until the scan |

## Changelog
- Code repo (local, unpushed): c673532, 80d4126, fd5220f, 91c4677, 77d4af1 (P0.1-P0.6) plus this report.
- Draft repo (local, unpushed): 879d2bd, cd13f2a, 3b7db9e. 3b7db9e: flip bracket g(mH)-g(mA)+cba^2[g(mh)-g(mH)], C_HA excludes the light-Higgs term; full mu->3e/conversion description (dipole dominates at the witness; non-dipole +0.6% in Br(mu->3e), +7% in CR(Au)); conversion_robust class and CR_lo/CR_hi envelope removed; phase convention; trilinear diagnostic |mu|^2/(16 pi^2 m_h1+^2) with pilot-frozen threshold; fractions no longer reported as results; abstract qualified; appendix paragraph for the non-dipole validation. PDF 23 pages, no undefined references.

## GO / NO-GO
- **GO** for the bounded pilot: the P0 code items are implemented and tested, and the pilot is what produces the remaining freezes.
- **NO-GO** for the production scan until: (1) the pilot is run and the screen error rates, trilinear threshold, seeds, hashes and schema are frozen; (2) the global-multistart reference is run; (3) the UNRESOLVED/bounded items are either computed or carried explicitly as caveats in the Results (conversion and mu->3e are rates of the included amplitudes only).
- No production results have been produced or invented, and the model was not changed after viewing results.
