# Current status (2026-12-02)

See [consolidated fixed-order validation](LFV_HEADLINE_FIXED_ORDER_VALIDATION.md) for the latest implementation and numerical results. The historical report below is retained for provenance. **Strict Prompt 2 remains UNRESOLVED.**

---

# Headline LFV benchmarks: UNRESOLVED

Date: 2026-12-02. Baseline: `v6v7-merge` at
`2fd4d25f0035826461133f99c5d68c57e841ed52`.
Cards: `results/benchmarks_v7batch4_NO.json`, BP1/cand 801, BP2/cand 1146,
BP5/cand 784. These are the draft-11 benchmarks, not earlier similarly named
points. No scan or BATCH=5 was launched.

**This is an implementation audit and targeted partial validation, not
completion of the requested LFV calculation. None of BP1, BP2 or BP5 is
promoted to LFV_VALIDATED_WITHIN_STATED_ORDER.** The missing renormalised
scalar vertices, singlet non-dipole terms and remaining diagram coverage
have neither been calculated in full nor bounded below their experimental
margins. A numerical estimate cannot repair that absence.

## Coverage inventory

`D` below denotes the Higgs-basis charged-doublet Yukawa matrix and the
charged-singlet coupling is `2f`. The code uses Λh,H,A for real neutral
scalar couplings, in `-L = S lbar_L ΛS l_R + h.c.`.

| Contribution | Actual implementation and evidence | Benchmark coverage status |
|---|---|---|
| Neutral one-loop photon dipoles, all internal charged leptons | `dipfull.amplitudes`, `n1`; production uses heavy-mass logarithms; independent Feynman-parameter evaluation performed | Included; numerical approximation tested below |
| Charged-doublet one-loop dipoles | `ch`, D†D, both charged masses and external flips | Included; independent massless-neutrino reference evaluated |
| Charged-singlet one-loop dipoles | `ch`, (2f)†(2f), both masses and external flips | **Already included**; do not count this as an omitted f contribution |
| Neutral-scalar photon monopole | `lfv_full.penguins`, `sigma_a`; charge/leg subtraction | Included; Ward-function tests pass |
| Charged-doublet photon monopole | `penguins`, `sigma_b`, D†D | Included |
| Neutral Z penguins | Fermion attachments, scalar attachments, and implemented leg subtraction | Included scalar subset; UV-pole algebra tested, not a full Rξ-gauge verification |
| Charged-doublet Z penguins | Scalar mass-basis Z matrix, including off-diagonal charged-scalar entries | Included doublet subset |
| Neutral boxes | `boxes`: ordered h,H,A pairs, parallel/crossed topologies, vector/scalar coefficients | Included; scalar box coefficients are not Higgs penguins |
| Charged-doublet boxes | D†D factors, both charged masses, RR current | Included |
| Singlet photon and Z monopoles | f is not an argument of `penguins` or `operators` | **Missing**, nonzero f†f cannot be discarded solely by texture |
| Singlet and mixed boxes | f is not an argument of `boxes` | **Missing**; mixed-neutrino contractions/chiralities require explicit derivation |
| Neutral-scalar Higgs penguins | No renormalised μeS form factor or its Wilson coefficients | **Missing**; tree Λeμ=0 is insufficient |
| Charged-scalar Higgs penguins | No μeS form factor with charged-scalar trilinears | **Missing** |
| Scalar-density conversion matrix elements | New explicit LO quark→nucleon matching and KKO scalar-overlap assembly | Assembly implemented/tested; benchmark Wilson coefficients **not supplied/calculated** |
| Pure SM gauge/Goldstone flavour change | Diagonal gauge/Goldstone couplings, massless-neutrino approximation | Vanishes in that specific limit by flavour conservation/unitarity; finite-neutrino contribution not included |
| Additional mixed gauge/scalar/Goldstone diagrams and required counterterms | No generated full Rξ vertex/box set | **Not established**; not labelled zero by analogy with the pure SM subset |
| Fermion and W Barr–Zee photon/Z-photon terms | `bzf`, `bzW`; selected two-loop approximation | Included selection; no complete two-loop claim |
| Charged-scalar Barr–Zee terms | `bzC`, charged mass eigenstates/trilinears | Included mapped expression; independent off-diagonal Zee validation incomplete |
| Charged-scalar–W–photon sets | `bzHW`; external-flavour mapping and mixed scalar terms | Included estimate; s∈[−1,1] variation is a sensitivity test, **not an error bound** |
| Tau three-body LFV | Existing tree τ→3μ and τ→eμμ expressions | Tree values only; loop/penguin interference and remaining channels not certified |
| Semileptonic tau LFV, loop muonium and loop Higgs/Z LFV | Not covered by the existing headline constraint table | Relevance and numerical margins still require calculation |

The audit intentionally distinguishes attachments already present in a
penguin from additional graphs. Attaching a Z or photon to the existing
scalar/fermion lines is not a new independent gauge-boson loop to add again.
Conversely, UV cancellation in that subset is not proof that every
renormalised observable has been completed.

## Exact zeros, suppressions and renormalisation

For these cards D_eμ=D_μe=ΛS_eμ=ΛS_μe=0. Thus tree neutral-scalar μ→3e,
tree scalar μ–e conversion, and the implemented two-loop dipole classes
linear in these off-diagonal entries vanish exactly. The numerical component
records verify those zeros. A τ-mediated chain of two or three Yukawa
vertices need not vanish. For example the cubic flavour spurion D D† D is:

| Card | (D D† D)eμ | (D D† D)μe |
|---|---:|---:|
| BP1 | 1.73278e-8 − 3.68977e-8 i | −2.81159e-11 − 2.25226e-11 i |
| BP2 | 1.61576e-8 − 3.61172e-8 i | −1.74117e-11 − 1.38587e-11 i |
| BP5 | 1.61445e-8 − 3.31668e-8 i | −1.62870e-11 − 1.25361e-11 i |

This is a counterexample to the general texture-zero argument, **not a
calculated form factor or a bound**. Small f values similarly suggest a
hierarchy but do not certify singlet monopoles or mixed boxes. Their loop
functions and interference have not been controlled here.

There is a stronger check in a defined limit. With f=0, diagonal first-doublet
charged-lepton Yukawas and this texture, the eμ and μe doublet beta entries
reduce to βD=3 D D† D/(32π²) [R9, Eq. (5c)]; the other terms are diagonal or
multiply the zero entries. Three benchmark tests compare that expression
with the distinct real-scalar/Weyl-tensor implementation and agree to 1e-12
relative precision. Thus these zeros are not protected in a fixed field
basis even without the singlet. This is a local beta evaluation, not an RG
scan or scalar form factor. Running mass-basis rotations and finite on-shell
conditions still need consistent treatment in the vertex calculation.

A scalar μeS form factor in a general Yukawa theory must be defined together
with field, mass, Yukawa and scalar-sector renormalisation. Schematically,

```math
\widehat\Gamma^S_{e\mu}=\Gamma^{S,\mathrm{1PI}}_{e\mu}
+\delta\Lambda^S_{e\mu}
+\tfrac12(\delta Z_L^\dagger\Lambda^S+\Lambda^S\delta Z_R)_{e\mu}
+\text{scalar mixing and tadpole terms}.
```

This expression specifies required classes, not a derived Zee counterterm
formula. An off-diagonal wave-function term can multiply a nonzero diagonal
Yukawa even when the tree μe vertex is zero. Setting that tree vertex to zero
does not set its counterterm to zero. Whether a particular UV pole cancels
between these classes must be shown by calculation. A finite renormalisation
condition for the two-doublet Yukawa parameters and its scale are also
needed to compare benchmark loop vertices. The current archive does not
provide an independently validated such construction for this observable.

Grimus–Löschner [R5] gives a relevant multi-doublet renormalisation framework,
but its neutrino sector is not the Zee singlet. Its counterterms cannot simply
be copied as a completed Zee calculation. A consistent MS-bar Yukawa input at
a stated matching scale is a possible convention; it has not been implemented
and checked here. Do not silently impose on-shell μeS=0 for all S to remove
the missing contribution.

## New scalar-density implementation and limitations

`lfv_full.nucleon_scalar_coefficients` accepts explicit six-flavour scalar
Wilson coefficients, quark masses, nucleon masses and scalar fractions.
For L_eff=C_Xq (ebar P_X μ)(qbar q), it implements

```math
C_{XN}=m_N\left[\sum_{q=u,d,s}f_{Tq}^{N}\frac{C_{Xq}}{m_q}
+\frac{2f_{TG}^{N}}{27}\sum_{Q=c,b,t}\frac{C_{XQ}}{m_Q}\right],
\qquad f_{TG}^{N}=1-\sum_{q=u,d,s} f_{Tq}^{N}.
```

This is LO heavy-quark trace matching [R6, Eq. (10)], with explicit inputs
rather than a fabricated universal scalar fraction. Matching scales, QCD
running, hadronic uncertainty and benchmark form factors remain to be fixed
when actual C_Xq are calculated.

`conversion_amplitudes` uses the KKO Eq. (14) coherent scalar+vector+dipole
sum, including the proper opposite scalar/vector projector labels from KKO
Eq. (1). Scalar P_R interferes with vector P_L and conversely. Gold uses
(S_p,S_n)=(0.0614,0.0918); aluminium uses (0.0155,0.0167). These are distinct
from vector overlaps. Tests check the published overlap values, complex
interference, chirality separation, cancellation, vanishing coefficients
and LO heavy-flavour matching. `CSN=None` retains the earlier **included-only**
prediction; its numerical zero is not a claim that the scalar coefficient
vanishes physically.

`omitted_lfv_bounds.estimate` now always returns UNRESOLVED. The old
`PASS` merely meant that a parametric estimate lay below a limit; it could
not establish the requested bound. Its diagnostic numbers remain available
with `estimate_below_limit`.

## Benchmark results with the currently included terms

The following are reproduced from the cards in fresh evaluations. Higgs
BRs use the final HiggsTools width as established in
`HIGGS_WIDTH_VALIDATION.md`. Tau radiative values use nominal selected
two-loop terms. Three-body tau numbers are **tree-only** and must not be
read as full predictions. Au/Al and μ→3e omit the unresolved classes above.

| Observable | BP1 | BP2 | BP5 | Observed limit adopted |
|---|---:|---:|---:|---:|
| Br(μ→eγ) | 1.4871253e-13 | 5.5551618e-14 | 1.8482028e-14 | 1.5e-13 [E1] |
| Br(μ→3e), included | 9.0948457e-16 | 3.4204987e-16 | 1.1377301e-16 | 1.0e-12 [E2] |
| CR(Au), included | 5.6986037e-16 | 2.3325304e-16 | 7.7423549e-17 | 7.0e-13 [E3] |
| CR(Al), included | 3.8849352e-16 | 1.5696392e-16 | 5.2110558e-17 | None adopted; prediction only |
| Br(τ→μγ), nominal | 1.7766082e-8 | 1.8613806e-8 | 1.1529935e-8 | 4.2e-8 [E4] |
| Br(τ→eγ), nominal | 4.0595028e-12 | 4.7702737e-12 | 3.3739435e-12 | 3.3e-8 [E5] |
| Br(τ→3μ), tree only | 5.4291539e-15 | 4.2074782e-15 | 1.2635024e-15 | 1.9e-8 [E6] |
| Br(τ→eμμ), existing tree expression | 1.2715991e-18 | 1.3757835e-18 | 6.8234965e-19 | 2.7e-8, repository gate; other tau channels not certified |
| Br(h→τμ), model width | 1.2653545e-4 | 4.5983599e-4 | 3.8749483e-4 | 1.5e-3 [E7] |
| Br(h→τe), model width | 2.8226124e-8 | 1.1505317e-7 | 1.1069485e-7 | 2.0e-3 [E8] |
| LFV eligibility | **UNRESOLVED** | **UNRESOLVED** | **UNRESOLVED** | No promotion |

Current-limit searches were checked on 2026-12-02. The 2026 Belle II τ→μγ
publication reports 9.5e-8 at 90% CL [E9], which does not supersede Belle's
stronger 4.2e-8 bound. Future projected aluminium sensitivities are not
observed limits. The remaining tau and semileptonic limits have not been
exhaustively refreshed or applied; that is another explicit eligibility gap.

The tree-only τ→3μ numbers are particularly incomplete. The known
dipole-dominance relation applied to nominal τ→μγ gives approximately
3.9820e-11, 4.1720e-11 and 2.5843e-11 for BP1/BP2/BP5. These exceed the
listed tree rates by several orders of magnitude, although they remain
below 1.9e-8. They are diagnostics, not complete rates or bounds: scalar/vector
penguins, boxes and interference are absent from that relation. The analogous
τ→3e diagnostics are in the JSON. The current tree tau constraints must not
be described as a full three-body LFV calculation.

## Independent dipole check and experimental headroom

The distinct `dipole_xcheck` method constructs loop numerators with explicit
Dirac matrices, integrates Feynman parameters, and extracts on-shell dipole
coefficients. It retains internal/external lepton masses for neutral loops
and external masses for massless-neutrino charged loops. It is independent
of production's closed-form leading logarithms, but both implementations
are in this repository; this is **independently checked**, not reproduction
by a separate external program. Maximum spinor-fit residuals are 5.7–6.2e-15.

| Card | Independent one-loop Br(μ→eγ) | Change from production | Rate margin below 1.5e-13 |
|---|---:|---:|---:|
| BP1 | 1.4874644805e-13 | +0.022808% | 0.83570% |
| BP2 | 5.5540310297e-14 | −0.020355% | 62.9731% |
| BP5 | 1.8472033445e-14 | −0.054078% | 87.6853% |

BP1 does **not** fail this check, so the conditional request to replace a
failed BP1 is not triggered. It has only about 0.42% worst-phase amplitude
headroom. Generic uncomputed two-loop corrections are not bounded by that
margin merely because the implemented Barr–Zee terms vanish. BP2/BP5 are
safer exploratory candidates but cannot substitute for a quantitative bound.
Full headroom tables in JSON include rate/limit and
sqrt(limit)−sqrt(included rate); the latter is an amplitude budget in sqrt(BR)
or sqrt(CR), not a bound on omitted terms.

The HW-multiplier ranges reproduce the intended artificial sensitivity test:

| Card | τ→μγ range over s∈[−1,1] | τ→eγ range over s∈[−1,1] |
|---|---:|---:|
| BP1 | 2.05349e-9 … 1.77661e-8 | 4.68870e-13 … 4.05950e-12 |
| BP2 | 2.68630e-9 … 1.86138e-8 | 6.87930e-13 … 4.77027e-12 |
| BP5 | 1.77455e-9 … 1.15299e-8 | 5.18983e-13 … 3.37394e-12 |

These ranges do not bound errors in the Zee mapping of charged-scalar
Barr–Zee contributions, singlet terms, or unrelated missing two-loop terms.
Diagonal aligned-2HDM anchors alone are insufficient for that claim.

## Interference and numerical checks

Every isolated component and pairwise interference term is stored in
`results/validation_higgs_lfv/lfv_benchmarks.json`, together with the complex
Wilson coefficients, penguin amplitudes, Λ, D, f and cards.

| Quantity | BP1 | BP2 | BP5 |
|---|---:|---:|---:|
| μ→3e: total/dipole-only−1 | −0.1950% | +0.4842% | +0.4603% |
| Au: total/dipole-only−1 | −2.3796% | +6.9672% | +6.7194% |
| Au dipole–vector interference term in CR | −1.57336e-17 | +1.30200e-17 | +4.03816e-18 |

Thus interference is not universally destructive; its sign depends on the
benchmark's complex amplitudes. It must not be replaced by incoherent rates.
Closure of summed isolated and interference terms is at floating-point scale.

Existing limiting tests were run for dipole dominance, vanishing LFV,
decoupling, random-complex-coupling Z-pole cancellation and loop-function
quadratures. These validate the implemented subset. They do **not** test
the Ward identities, UV finiteness or gauge independence of an absent
Higgs-penguin/singlet completion. Those mandatory checks remain open.

## What is needed to resolve Prompt 2

1. Derive the neutral and charged scalar μeS vertex, including external-leg
   terms, flavour counterterms, scalar mixing/tadpoles, and a stated finite
   Yukawa renormalisation condition/scale. Match scalar electron/quark
   operators with consistent complex signs and chiralities.
2. Complete or rigorously bound singlet photon/Z monopoles and all singlet
   and mixed boxes using actual cards and evaluated loop functions. Establish
   which mixed gauge/Goldstone topologies vanish and demonstrate the required
   gauge/UV cancellations for those that remain.
3. Supply scheme-consistent scalar Wilson coefficients and hadronic inputs
   to the new coherent conversion assembly. Validate against an independent
   scalar-dominated reference and vary physical hadronic uncertainties.
4. Complete the relevant tau three-body and semileptonic constraints and
   quantify the off-diagonal charged-scalar Barr–Zee approximation. Preserve
   interference throughout. A multiplier exercise is insufficient.
5. Apply the resulting complete/bounded calculation to BP1/BP2/BP5 before
   changing any eligibility status. If BP1 then fails, re-evaluate a nearby
   existing-archive candidate with more margin, without relaxing MEG II.

There is no justified numerical upper bound on the missing total in this
deliverable. This report does not manufacture one from a loop function
assumed to be ≤1, a 4π surrogate coupling or a vector overlap substituted
for a scalar overlap.

## Existing scan records

The old included μ→3e and conversion rates are reproduced to floating-point
precision. No new benchmark scalar coefficient has been inserted into those
rates. Keep the existing 439 scalar-sector witnesses, but retain their
**LFV UNRESOLVED** eligibility. Recompute their LFV records after the missing
calculation is established; scalar RG trajectories do not need repeating
merely to add an LFV evaluator. Exclusion/selection must then be reassessed.
Old parametric-estimate PASS labels need relabelling as estimates, not
interpretation as completed LFV constraints.

## Reproduction and evidence

```bash
export ZEE_INPUTS=modern2026
export ZEE_NUFIT_DIR=/path/to/the/four/NuFIT61/tables
python gate2/audit_lfv_benchmarks.py --output results/validation_higgs_lfv/lfv_benchmarks.json
python -m pytest -q tests/test_lfv_benchmark_audit.py tests/test_lfv_scalar_conversion.py tests/test_lfv_full.py tests/test_lfv_loops.py tests/test_dipfull.py tests/test_dipole_xcheck.py tests/test_stat_v2.py tests/test_omitted_bounds.py
```

The final focused test run and environment are recorded alongside the JSON
outputs. See the executed-test summary below. A complete green rerun of the
full repository suite is not claimed.

### Primary theory sources inspected

- **R1:** Herrero-García et al., [1701.05345](https://arxiv.org/abs/1701.05345),
  JHEP 04 (2017) 130, §§3.3–3.5: Zee conventions and LFV observables. Its
  approximation is not proof of bounds on all diagrams omitted here.
- **R2:** Kuno–Okada, [hep-ph/9909265](https://arxiv.org/abs/hep-ph/9909265):
  effective LFV operator normalisations and three-body/dipole limits.
- **R3:** Kitano–Koike–Okada,
  [hep-ph/0203110](https://arxiv.org/abs/hep-ph/0203110), Eqs. (1), (14)–(18),
  Table 1: coherent conversion, projector conventions and overlaps.
- **R4:** Lavoura, [hep-ph/0302221](https://arxiv.org/abs/hep-ph/0302221):
  general one-loop radiative-transition framework. The numerical reference
  used here is the explicit-integral method, not an unverified transcription
  of every published formula.
- **R5:** Grimus–Löschner,
  [1807.00725v5](https://arxiv.org/abs/1807.00725), §§4.3–4.4,
  Eqs. (168)–(174): multi-doublet Yukawa/field renormalisation and gauge
  dependence; model differences stated above.
- **R6:** Crivellin–Hoferichter–Procura,
  [1404.7134v2](https://arxiv.org/abs/1404.7134), especially Eq. (10):
  scalar nucleon matching and hadronic uncertainties.
- **R7:** Omura–Senaha–Tobe,
  [1511.08880](https://arxiv.org/abs/1511.08880): general-2HDM radiative
  amplitudes; no charged singlet, so does not alone validate the Zee mapping.
- **R8:** Ilisie, [1502.04199](https://arxiv.org/abs/1502.04199), published
  JHEP 04 (2015) 077, §4: aligned-2HDM Barr–Zee classes; full text checked
  through the published SCOAP3 PDF. It is a diagonal-moment reference.
- **R9:** Ferreira–Lavoura–Silva,
  [1001.2561](https://arxiv.org/abs/1001.2561), Eq. (5c): general
  multi-doublet charged-lepton Yukawa running; used only in the f=0 limit.

### Experimental provenance

- **E1:** [MEG II, EPJC 85 (2025) 1177](https://doi.org/10.1140/epjc/s10052-025-14906-3).
- **E2:** [SINDRUM μ→3e publication record](https://inspirehep.net/literature/251865).
- **E3:** SINDRUM II Au bound as cited in R6, Eq. (2); also draft-11 Ref. 35.
- **E4:** Belle, [JHEP 10 (2021) 019](https://doi.org/10.1007/JHEP10(2021)019).
- **E5:** BaBar, [PRL 104 (2010) 021802](https://doi.org/10.1103/PhysRevLett.104.021802).
- **E6:** Belle II, [JHEP 09 (2024) 062](https://doi.org/10.1007/JHEP09(2024)062).
- **E7:** CMS, [2105.03007](https://arxiv.org/abs/2105.03007).
- **E8:** ATLAS, [2302.05225](https://arxiv.org/abs/2302.05225).
- **E9:** [Belle II publication database, τ→μγ](https://docs.belle2.org/pub_data/publications/4644/),
  2608.23009; inspected for the current-limit comparison.
- Additional channel inventory:
  [HFLAV Tau LFV combinations](https://hflav-eos.web.cern.ch/hflav-eos/tau/end-2023/lfv-combinations.html).

Search scope: targeted Zee/general-LFV theory sources and current experimental
limits; not an exhaustive forward/backward citation-graph review. No external
full Zee LFV calculator was run. Missing or unperformed checks stay UNKNOWN.

**Final verdict: UNRESOLVED. The requested full headline LFV validation is not complete.**

## Executed test summary

The final focused run passed **99 tests** (no failures), with the pinned
HB/HS datasets and NuFIT sources configured. See
`results/validation_higgs_lfv/focused_tests.log` and `validation_summary.json`.
An earlier full-suite attempt had 335 passes, 2 skips and 8 failures from
missing HB/HS datasets; all eight affected tests subsequently passed in the
focused run. A complete green rerun of the full suite is not claimed.
