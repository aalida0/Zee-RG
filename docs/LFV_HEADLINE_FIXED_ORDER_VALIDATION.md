# Prompt 2 consolidated restricted fixed-order validation (2026-12-02)

**UNRESOLVED under the original acceptance criterion.** This report supersedes
the implementation inventory in the historical LFV_HEADLINE_VALIDATION report
where it says all singlet and scalar operator calculations are absent.
Prompt 1 Higgs-width results are unchanged. No scan or refit.

## Integrated calculation
The explicit checkout API zee.lfv_full.fixed_order_observables(x,eta,sm)
and zee.dipfull.exact_lfv_one_loop use the new unified evaluation script.
The legacy scan path, lfv_record, KAPPA3 and acceptance thresholds are not
changed: this is intentional to preserve historical fits. The new
three-body evaluator has no arbitrary quarter normalization. Do not mix
old tree-only values with new combined rates. The new result always
retains UNRESOLVED; below-limit calculated subsets are labelled
BELOW_LIMIT_INCLUDED. Uncalculated Higgs BRs remain NOT_EVALUATED here;
refer to Prompt 1 final-width report, not this script, for those values.

Computed anew from archived BP1/2/5 tree couplings: exact on-shell neutral
and charged physical-scalar dipoles; zero-momentum physical scalar
photon/Z penguins including f; ordered physical scalar boxes and the
additional checked mixed Weyl contraction for mu-e; six-flavour
semileptonic boxes; finite scalar-only mu-e vertices at proposed boundary
Q0=min(mH,mA,mh1); LO nucleon scalar matching and coherent KKO conversion;
coherent three-body phase space including tree/dipole/ordered neutral
and ordinary charged boxes for all six tau channels. No naive double
addition of raw Fierz-rearranged boxes. Tau dipole includes existing
W/HW5/HW6 subsets, checked fermion and charged-scalar photon terms,
finite-mb HW4 and additional calculated charm/tau and transverse charged
Z terms. Does not use unproven kinetic projection or illustrative QED
correction. Mixed HW6 has numerical and doublet-limit checks only.
Neutrino masses neglected in LFV loops. Restricted real-F texture and
specified CP-even/charged rotations only.

SM reference fixture uses logged BP2 native masses and real CKM
at Q=91.1887 GeV, with tree quark alignment reconstructed. These
are explicit illustrative numerical inputs, not established common
MSbar quark matching. Scalar fractions from Durr et al.,
PRL116 (2016)172001, arXiv:1510.08013; no uncertainty propagation.
LO KKO and heavy-quark matching follow hep-ph/0203110 and 1404.7134.
Two-loop reference arXiv:2410.17313v4 and erratum JHEP07(2026)184.
The fixed scalar-Yukawa boundary condition is proposed: the finite
counterterm prescription, VEV/tadpole and archive matching are not
fully established. The small calculated scalar-only ceiling is NOT
an upper bound on all missing amplitudes.

## Executed subset predictions
| Observable | BP1 | BP2 | BP5 |
|---|---:|---:|---:|
| mu_e_g |1.4874647670e-13|5.5540321868e-14|1.8472037988e-14|
| mu_3e |9.0951506583e-16|3.4191429202e-16|1.1368964737e-16|
| Cr_Au |5.7003848333e-16|2.3322783445e-16|7.7396779648e-17|
| Cr_Al |3.8861789005e-16|1.5694820145e-16|5.2093317318e-17|
| tau_mu_g |1.7795233917e-8|1.8636598499e-8|1.1538113027e-8|
| tau_e_g |4.0661650309e-12|4.7761160076e-12|3.3763369681e-12|
| tau_3mu |4.0908861212e-11|4.2626632338e-11|2.6365181137e-11|
| tau_mumue (e- mu- mu+) |8.4465778437e-15|9.9209414938e-15|7.0121304106e-15|
| tau_eee |4.2746355807e-14|5.0209846028e-14|3.5494395858e-14|
| tau_muee |1.8601111907e-10|1.9481275198e-10|1.2060878454e-10|
| tau_mm_eplus |3.5036271786e-29|2.8761819339e-29|7.5704165838e-30|
| tau_ee_muplus |1.1374698131e-32|1.2605846351e-32|3.9664377971e-33|

All evaluated originally adopted headline limits have BELOW_LIMIT_INCLUDED
status. No new limit audit for the additional tau channels and no promotion.
The exact mu dipole complex amplitude comparison to archived independent
quadrature gives relative residuals 9.6323e-8,1.0416e-7,1.2296e-7.
An initial 1e-10 rate tolerance was too tight for different quadrature grids;
final amplitude tolerance 1e-6, rate 2e-6, documented actual residuals retained.
The initial all-point n=8 run timed out; three separate n=6 runs completed
with -W error, each saving its JSON. Nine focused local tests passed:
status handling, four phase-space comparisons to prior integrator,
two scalar normalization checks, coherent complex conversion closure,
and three-benchmark output checks. These are local standalone tests of
the new implementation; no full repository checkout/test suite available
due to network restriction. Repository-facing adapter has not been
end-to-end tested on a full checkout. Original 99 focused tests are
historical evidence, not a rerun against the new commit.

## Remaining Prompt 2 gaps
1. Establish finite scheme and archive-input matching for loop scalar
   vertices, longitudinal Z and full relevant gauge terms; or quantitatively
   control missing amplitudes. Calculated scalar-only conversion ceilings
   on Al/Au around e-24 are not bounds on the omitted remainder.
2. Tau non-dipole gauge/Goldstone, penguins, additional Weyl/crossed
   amplitudes and relevant semileptonic channels remain incomplete.
   Do not assume partial same-sign rates are full predictions.
3. Full two-loop corrections to already-present one-loop structures and
   complete mixed Zee bosonic gauge matching are deferred. BP1 is
   cancellation-sensitive and unsuitable as a robust headline witness;
   BP2 and BP5 conditional only. No arbitrary stress tolerance becomes
   a perturbative error bound. See LFV_SCOPE_AND_QED_AUDIT.
4. Consistent EFT running and threshold matching and updated final
   experimental input audit remain separate optional precision work
   or required when relevant to the specific viability claim.
5. Run full checkout regressions and connect the explicit evaluator
   to final validation workflow only after unresolved contribution policy
   is agreed. No changes to legacy scans or existing Higgs width results.

## Reproduction
From the repository root:
    OPENBLAS_NUM_THREADS=1 python -W error external/sarah/zeerg_headline_fixed_order.py --reference external/sarah/benchmark_tree_reference.json --archive results/validation_higgs_lfv/lfv_benchmarks.json --sm external/sarah/zeerg_lfv_reference_sm.json --output external/sarah/zeerg_headline_fixed_order_results.json --n 6
    OPENBLAS_NUM_THREADS=1 python -m pytest -q external/sarah/test_zeerg_headline_fixed_order.py

Use --benchmark BP1_max_mueg (or other benchmark name) with distinct
output paths to split runs. The tests require the combined three-point
output above. Raw full JSON supplied separately as conversation artifact.

## Proposed manuscript limitation wording (conditional, do not claim complete)
The LFV comparison employs fixed-order physical-scalar one-loop
contributions and selected enhanced two-loop dipoles. The calculated
scalar-only mu-e vertices are evaluated with an explicitly proposed
matching boundary; full finite Yukawa/VEV and longitudinal gauge
matching to the archive inputs remains unresolved. Nuclear conversion
uses LO scalar-density matching and selected nuclear overlaps without
full hadronic uncertainties or operator running. Tau three-body
predictions combine the calculated scalar and dipole amplitudes,
but uncalculated non-dipole and semileptonic channels are not
asserted negligible. Complete two-loop Zee matching, including
higher-order corrections to existing one-loop flavour structures
and the complete mixed charged-scalar bosonic gauge sector, is
beyond this study. Cancellations amplify such effects and the
computed subset rates are not proof of comprehensive LFV viability.
If comprehensive LFV compatibility is required for the central claim,
these limitations cannot substitute for a calculated or bounded remainder.
