# Fixed-spectrum Higgs-width validation

**Verdict: RESOLVED for the reported Set A discrepancy.**

The 1.1% is an evaluator mismatch, not a spectator-quartic dependence. All 600
uploaded Set A records have exactly constant HiggsTools widths and branching
ratios within each benchmark. The fit approximation is also exactly constant,
but its denominator differs from the HiggsTools denominator.

## Inputs and provenance

- Development baseline: `v6v7-merge`, commit
  `2fd4d25f0035826461133f99c5d68c57e841ed52`.
- Manuscript: uploaded `Zee_RG_draft-11(1).pdf`, Sections 2.1, 3.2, 3.5, 6.4.
- Raw archive: `v7fix_NO_19_results.tar.gz`, SHA256
  `80be64f7b75990f6ae8b6632008eefb66e001b39b00ad9ce63b81d6b2e1b7267`.
- Raw validation commit:
  `7e2abd24be8e01a697478968e9e668eb8f94a089`.
- BP2 = parent candidate 1146; BP5 = parent candidate 784, from
  `results/benchmarks_v7batch4_NO.json`.
- Six small, provenance-stamped record extracts are retained in
  `tests/fixtures/fixed_spectrum/records.json`. They cover three actual Set A
  variations per benchmark, including large and negative spectator quartics.
- No scan, matching campaign, or RG trajectory was run.

Machine-readable evidence: `results/validation_higgs_lfv/higgs_width.json`.

## Calculation and storage trace

1. `hgmodel.scalar_sector(x)` fixes the tree spectrum and mixing from `x`.
   `unpack(x)` fixes `f,Y2`; `lepton_couplings` constructs `D,Lambda`.
2. `observables.higgs_lfv_width` calculates
   `Gamma_ij = mh (|Lambda_ij|^2+|Lambda_ji|^2)/(8 pi)`.
3. `observables.higgs_lfv_br`, used in `hgmodel.evaluate`, divides by
   `4.07e-3 GeV + sum(all three LFV widths)`. This is a fit approximation.
4. `hcoll` passes model effective couplings to HiggsTools with reference
   `SMHiggsEW`, sets the LFV partial widths, and adds open scalar channels.
   Its branching ratios use the HiggsTools model total width.
5. Before this change, `campaign.full_record` replaced `obs.h_tau_mu` with
   the collider result. `accept` retained the fit approximation in
   `baseline.obs.h_tau_mu` and stored the collider result separately.
6. `fixed_spectrum.py` copied its parent's `obs` into each modified candidate.
   `select_benchmarks.py` read `candidate.obs`. Thus parent, candidate and
   baseline fields could refer to different definitions or stale predictions.

The historical 1.1% statement is exactly reproduced by comparing the
`baseline.obs` fit value with `candidate.obs` or `baseline.collider`.
The numerical comparison alone does not identify which external analysis
command produced the manuscript sentence, but all those raw fields are present
and reproduce its entire size. No Set A dependence exists in either evaluator.

## Before and after

| Quantity | BP2 | BP5 |
|---|---:|---:|
| Gamma(h -> tau mu), GeV | 1.8521619565874623e-6 | 1.5605166597260300e-6 |
| Fit total width, GeV | 0.004071852625376378 | 0.004071560962449312 |
| HiggsTools total width, GeV | 0.004027875156582147 | 0.004027193525616883 |
| Old baseline `obs.h_tau_mu` | 0.00045486959548695814 | 0.0003832723307149689 |
| Parent/model-width BR | 0.0004598359890973169 | 0.0003874948273033368 |
| Mixed comparison, fit/model - 1 | -1.0800358667% | -1.0896910851% |
| Correct model/model Set A spread | **0 exactly** | **0 exactly** |
| Set A records / baseline passes | 300 / 111 | 300 / 95 |

After normalization, the reported `obs.h_tau_mu` is the collider value for
both the parent and the modified point. The old fit value is retained as
`h_tau_mu_fit` (likewise `h_tau_e_fit`). The underlying widths are unchanged.
Fresh BP2 BR differs from the archived decimal in the last binary digits
(`0.0004598359890973171` versus `0.0004598359890973169`), a relative change
of approximately 5e-16 across software environments. The targeted Set A
evaluations within this environment are bitwise identical for all h outputs.

The raw HiggsSignals chi2 is also constant over all 300 records:
150.94661484341145 for BP2, 150.96923995594656 for BP5. The raw diphoton
ratios are constant at 1.0050218329643814 and 1.0072078537210618.

Fresh evaluations with the pinned HB/HS datasets reproduce these values:
HiggsSignals chi2=150.94661484341145 (BP2) and 150.96923995594653 (BP5),
with both HiggsBounds-allowed. The corresponding differences from the
archived records are 0 and -2.84e-14. The detailed comparisons are in
`results/validation_higgs_lfv/higgs_likelihoods.json`.

## Physics and independent checks

Let `y = (p4^2+p5^2+p6^2+p7^2)/2` and
`s = (p8^2+p9^2)/2` in the ten canonical real-field coordinates of `vac.py`.
The spectator operators are `y^2/2`, `s*y`, and `s^2`.
At the electroweak vacuum every field entering these operators is zero.
Each monomial has degree four in zero-VEV fields. Differentiating at most
three times leaves at least one such field; therefore **every second and
third derivative vanishes exactly**, for arbitrary values of the quartics.
The symbolic test checks 275 independent second/third derivatives per operator.
This argument also survives any fixed linear rotation to the mass basis.

Consequently the tree Hessian, its eigenspaces, the cubic tensor and all
tree scalar trilinears are invariant. The unchanged charged trilinears imply
unchanged charged-scalar h -> gamma gamma contributions and the implemented
Barr-Zee terms. Fixed Yukawas/mixing give unchanged LFV partial widths.
At these benchmarks all exotic two-body h scalar channels are closed.

The six targeted checks compare the complete 10x10 Hessian, the complete
10x10x10 cubic tensor, diagonalized states, analytic charged trilinears,
every exposed HiggsTools effective coupling, partial width, scalar/chain
decay BR and production input for all five scalar particles.

| Maximum absolute targeted residual | BP2 | BP5 |
|---|---:|---:|
| Hessian, GeV^2 | 8.73e-11 | 5.82e-11 |
| Cubic tensor, GeV | 4.37e-13 | 3.27e-13 |
| Analytic charged trilinears | 0 | 0 |
| Light-Higgs partial widths, GeV | 0 | 0 |
| Exposed HiggsTools inputs, mixed units | 3.55e-15 | 8.88e-16 |
| Repeat original input after all variations | 0 | 0 |

The small Hessian/cubic residuals come from subtraction in numerical polynomial
polarization, unlike the exactly vanishing symbolic derivatives. They are
retained in the results. Test error budgets scale with machine epsilon and the
potential evaluation scale; no width is rounded, clipped, or overwritten to
enforce invariance. Input arrays are checked for mutation. Repeating the
original evaluation checks state/cache contamination.

`hcoll` and `hgmodel.evaluate` consume the tree parameters, not the matched
quartics of the subsequent RG trajectories. Matching affects consistency
scales, not the widths compared here. Loop-corrected masses, vertices or wave
functions could introduce spectator dependence in a different perturbative
calculation; no such contribution generated the observed offset.

## Implementation changes and impact

- `hgmodel.apply_higgs_widths` consistently records model-width BRs and keeps
  fit approximations separately. `accept` and `campaign` use it.
- The fit surrogate/acceptance statistic remains as evaluated. Higgs LFV hard
  cuts now use the final model width at the collider stage; the duplicate
  fit-width hard prefilter is removed. Near-limit historical exclusions need
  reassessment under this convention. This does not change BP2/BP5 Set A cuts.
- `fixed_spectrum` labels inherited predictions `source_obs`; `pilot_v7`
  stores the newly evaluated observations in its output candidate.
- The selector and batch plotting read recomputed baseline observations and
  the final collider BR, including for historical records.
- `hcoll.build_predictions` exposes the same prediction object without
  requiring bounds/signals datasets. `run` still applies the existing HB/HS
  tests. Their datasets are loaded lazily.
- A separate ordering defect was fixed: h outputs were read before adding an
  open h -> AA channel. They are now read from the final table. This channel
  is closed in BP2/BP5; it did not cause their 1.1% offset.

Set A RG scales, 111/95 baseline-pass counts and the fixed-spectrum figure
do not need a new scan. Correct the manuscript sentence to:

> In Set A the LFV predictions, including Br(h -> tau mu) evaluated with the
> same model total width, remain unchanged; the scalar consistency scale
> nevertheless varies by many orders of magnitude.

Do not treat copied `candidate.obs` as a modified Set B prediction. Regenerate
tables from `baseline.obs` and `baseline.collider`. Historical records with
an open h -> AA channel require width/BR/collider re-evaluation; no evidence
about their broader acceptance is inferred from this BP2/BP5 check.

## Exact reproduction

Use the dependencies and pinned external inputs in `docs/ENVIRONMENT.md`.
This execution used Python 3.12.16, HiggsTools 1.3.0, numpy 2.3.5,
scipy 1.17.0, sympy 1.14.0, pytest 9.2.0. HiggsTools was built from its v1.3
source release because the package index did not supply a wheel.

```bash
git switch fix/higgs-width-lfv-validation
export ZEE_INPUTS=modern2026
export ZEE_NUFIT_DIR=/absolute/path/to/nufit-src
python gate2/validate_higgs_width.py \
  --records /absolute/path/to/v7fix_NO_19/validation \
  --output /tmp/higgs_width_reproduced.json
python -m pytest tests/test_higgs_width_conventions.py -q
```

Omit `--records` to repeat the six fixture evaluations and symbolic check.
No input archive file is overwritten.

## Executed test summary

The final focused run passed **99 tests** (no failures), with the pinned
HB/HS datasets and NuFIT sources configured. See
`results/validation_higgs_lfv/focused_tests.log` and `validation_summary.json`.
An earlier full-suite attempt had 335 passes, 2 skips and 8 failures from
missing HB/HS datasets; all eight affected tests subsequently passed in the
focused run. A complete green rerun of the full suite is not claimed.
