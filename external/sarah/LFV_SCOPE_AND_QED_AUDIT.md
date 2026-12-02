# LFV scope reduction: QED dipole self-running and cancellation stress test

Diagnostic only, no acceptance status change. User requested dropping
calculations that would require substantial new theoretical work.
Use exact archived BP1/2/5 one-loop complex amplitudes and benchmark
tree inputs. Reconstruct production leading mass-expanded components
grouped by h,H,A,h1,h2 (not individual Feynman diagrams). Candidate
IDs and exact archived normalization checked. Production rates
reproduced to relative <1.3e-14 in all cases. Executed locally
with -W error on exact relevant fields copied from archive JSON
and benchmark reference; no additional scan or native compilation.

## Literature and perturbative scope

- Czarnecki and Jankowski, PRD65 (2002) 113004, hep-ph/0106237:
  dipole-only universal leading QED rate suppression.
- Crivellin, Davidson, Pruna, Signer, JHEP05 (2017) 117,
  arXiv:1702.03020, Eq.35 (U_DD=0.94) and Appendix A: LEFT
  dipole self-running AND other operator mixing below mW.
- Altmannshofer et al., JHEP06 (2025) 156, arXiv:2410.17313v4:
  Sec.5 explicitly excludes two-loop corrections to coupling
  combinations already at one loop, despite the full quadratic
  Yukawa two-loop calculation.
- Zhou and Wu, EPJC27 (2003) 577, hep-ph/0110302, Appendix A:
  subset of double-scalar exchange diagrams, not a complete
  complex nondegenerate Zee calculation. No direct import of
  its simplified result as a bound.

Implement R=1-8 alpha/pi log(high/low) with fixed alpha(0).
At mW to m_mu R=0.8767178023120912. Published rounded LEFT
self-evolution U_DD=0.94 gives rate factor 0.8836, a separate
comparison, NOT multiplied by R. Values conditional on treating
the full supplied dipole as a boundary coefficient at mW.
Do not promote this as complete EFT improved prediction:
the original amplitudes include low-scale loop logarithms and
must be consistently separated into matched Wilson coefficients
and EFT matrix elements before running/mixing. Applying a LEFT
mixing matrix directly to the existing full-theory result may
double count. A single-scale Q0 extrapolation of the QED formula
above mW is recorded for illustration only, not preferred matching.
No QED correction applied to production. No revised acceptance.

## Stress test

Let A be the exact archived one-loop two-chirality vector and A_s
the individual leading-order scalar-group vectors. Define
kappa=sum_s ||A_s||/||A||, and eps_star=(sqrt(BRlimit/BR)-1)/kappa.
If hypothetical corrections obey sum ||delta A_s|| <= eps sum ||A_s||,
then BR_upper=BR*(1+eps*kappa)^2. This is a conditional triangle
envelope, not an actual perturbative error estimate or a rigorous
bound on unknown amplitudes. Corrections can be correlated and
the grouping is a diagnostic convention. No physical variations
of scalar masses or Yukawas done.

| BP | exact BR | kappa | relative headroom | eps_star | BR_upper eps=.01 | dipole-only QED mW BR |
|---|---:|---:|---:|---:|---:|---:|
| BP1 |1.48746448e-13|39.19915|0.42049%|0.010727%|2.88217e-13|1.30409e-13|
| BP2 |5.55403103e-14|70.75859|64.3393%|0.909279%|1.61947e-13|4.86932e-14|
| BP5 |1.84720334e-14|70.99791|184.9629%|2.60519%|5.40128e-14|1.61948e-14|

Adopted archive bound 1.5e-13. Not an updated experimental-limit audit.
Without the QED illustration, 0.1% stress already exceeds the limit
for BP1; 1% exceeds it for BP2; BP5 survives 2% but not 5%.
Do not combine the QED illustration with an arbitrary tolerance
to certify these points. The sensitivity is cancellation-amplified
and no estimated uncertainty is assigned.

## Recommended scope

Remove BP1 from headline viable witnesses; keep as a diagnostic
of cancellation sensitivity if useful. BP2 is a conditional
fixed-order point, not robust to 1% scalar-group stress. BP5 is
the more defensible starting witness, still conditional. Do not
drop experimental constraints just because they are difficult.
Drop the claim of comprehensive two-loop coverage, not the
physical contribution. For a restricted existence paper, retain
explicit leading-order and selected validated enhanced two-loop
predictions, state incomplete channels and scheme limitations,
and only claim compatibility at the stated approximation. If
full LFV viability is essential to the main claim, missing
constraints must be calculated, bounded, or that claim withdrawn.
No universal error tolerance is established here.

Before another scan, integrate tested necessary-screen amplitudes,
fix tau tree normalization and propagate validated dipole terms
coherently, re-evaluate existing archive at fixed order and rank
by cancellation sensitivity/headroom. Do not start a dedicated
full two-loop Zee or full general-gauge tau project unless it is
needed for a central claim. QED/LEFT matching is a separate
optional improvement, not a gate pass. No branch merges or
production modifications in this commit.

Reproduce:
    python3 -W error external/sarah/zeerg_lfv_scope_audit.py --reference external/sarah/benchmark_tree_reference.json --archive results/validation_higgs_lfv/lfv_benchmarks.json --output /tmp/lfv-scope.json
