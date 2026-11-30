# V7 agreed pilot (ChatGPT, Gemini, Grok)

This is the finite pre-production implementation. It does **not** certify the
physics and does not authorize full production. The old campaign and finalist
archives retain historical meanings; use gate2/pilot_v7.py for V7. The reference
search, sample and validations run in separate stages with a frozen checkout.

## AF workflow

Use the existing ~/zee_env venv and pinned NuFIT/HiggsTools data, with pytest and
mpmath installed. From a working clone of this branch:

    export ZEE_INPUTS=modern2026 ZEE_DATA=$HOME/zee_env/zee_data
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    PY=$HOME/zee_env/venv/bin/python
    "$PY" -m pytest -q tests/test_scan_order.py tests/test_v7_policy.py tests/test_rgfull.py tests/test_bfb2.py tests/test_vac_failclosed.py tests/test_bmixing.py tests/test_btaunu.py tests/test_lfv_full.py tests/test_universality.py tests/test_stat_v2.py

Do not submit on regression failure. The new complex-quartic tests must pass.
Use an allocated worker for expensive tests rather than the login node.
Then from the working clone:

    # Use separate immutable run directories. Repeat with ORD=IO.
    export ORD=NO
    RUN=v7pilot_${ORD}_01
    (cd condor && bash make_run.sh "$RUN" "$(git rev-parse HEAD)")
    R=$HOME/zee_env/runs/$RUN
    "$PY" "$R/repo/gate2/pilot_v7.py" submit "$R" prepare
    condor_submit "$R/prepare.sub"

Wait for the preparation job to finish and inspect reference_candidates.json,
reference.json and starts.json. No historical reference is accepted silently.
If the reference search cannot find a feasible point, stop. A feasible
reference is an upper bound on the baseline objective minimum, conditional on
included amplitudes and the current gates, not a global minimum certificate.

    "$PY" "$R/repo/gate2/pilot_v7.py" submit "$R" explore
    condor_submit "$R/explore.sub"

After all jobs finish (or report a failure), select the finite sample and submit:

    "$PY" "$R/repo/gate2/pilot_v7.py" select "$R"
    "$PY" "$R/repo/gate2/pilot_v7.py" submit "$R" validate
    condor_submit "$R/validate.sub"

After validation:

    "$PY" "$R/repo/gate2/pilot_v7.py" summarize "$R"

The baseline archive is sampled by nonoverlapping screen-scale strata, with
population and sample counts recorded. Targeted high-LFV tier probes are separate.
Wilson intervals are descriptive diagnostics of the resolved pilot sample, not
parameter-space probabilities. Unresolved evaluations are separately reported;
no missing run or absent upper-tier witness is a physical exclusion.

## Finite budget and exit rules (proposed pilot settings)

- At most nine bounded reference polishes (250 evaluations as scipy max_nfev),
  historical and new candidates rechecked by the same gates.
- Up to four distinct starts, 24 chains (baseline + 6,8,10,11,12), 2000 proposals
  per chain, 25% burn-in, fixed proposal-indexed storage, 7200 s cap.
- Up to 120 distinct validation candidates: at most 90 baseline-stratified and
  30 targeted probes. A shortfall below 100 means calibration evidence is limited;
  report it, supplement only with a documented second finite batch if necessary.
- Proposed execution targets: >=80% chain completion; >=3 baseline chains
  reaching post-burn sampling; >=2 completed target chains per tier before
  allocating production at that tier. Diagnostics, not physical exclusions.
- Full retained-Yukawa (t,b, charged-lepton matrices and f) evolution with
  singular-value tests and complex lambda5,6,7,10 at 100 scales/decade for the
  11 nominal and 2 stress variants in central and ep. Compare projected real
  evolution at the identical central default boundary. Light-generation quark
  Yukawas and imaginary quark-Yukawa components are still outside the solver
  scope: quantify the residual before claiming full-theory precision.
- Tree-level vacuum search now includes uncapped heavy-field radii and
  quartic-scaled radii (with a numerical floor in the scale heuristic).
- Report the included LFV contributions, amplitude headroom for missing
  contributions, tau tree rates, GF shift, STU domain diagnostic and trilinear
  indicators. The amplitude headroom is NOT a computed omission bound.
- Production remains NO-GO until quantitative bounds/checks of omitted LFV
  amplitudes (including cancellation region), electroweak-input approximations,
  complex RG solver and vacuum diagnostics pass; at least one reproducible
  validated baseline witness is required. Review the projected/complex shifts
  and numerical convergence. For a headline point perform the deeper vacuum
  search, exact dipoles near cancellations, and verify all applicable controls.
- Freeze a screen offset from paired underestimation (not overestimation),
  trilinear control criteria using the pilot probes, the reference and the
  release manifest. No automatic freeze or GO from a small sample. Re-anchor
  if a lower feasible reference is found. Central-only points are not counted
  as cross-checked. Artificial stress outcomes never veto nominal eligibility.
- Local extremal polishing, physical lambda5 variations, fixed-spectrum
  spectator variations and representative two-loop checks follow exploration.
  No new one-loop vacuum framework or universal two-loop requirement.

Important: the branch contains source changes and regression tests, not
executed results. Do not describe the pilot as passed until the evidence exists.

## NO and IO comparison

Run the same sequence separately with `export ORD=NO` and `export ORD=IO`.
Every Condor job receives ORD from the submit file. The CLI also accepts
`--ordering NO|IO`; use the same choice at every stage. Both NuFIT TByes
caches must be available before make_run.sh. Each ordering has its own freshly
validated reference and independent chains. The 0.12 eV generation cut and
0.0642/0.072 eV diagnostic classes are identical in both. The IO seeds are
historical fits with new spectator starting values, not accepted witnesses.
If the bounded IO reference search finds no feasible point, report unresolved
search, not exclusion of IO. No extra physics modules are required.

    "$PY" "$R/repo/gate2/compare_orderings.py" "$HOME/zee_env/runs/v7pilot_NO_01" "$HOME/zee_env/runs/v7pilot_IO_01" "$HOME/zee_env/ordering_comparison.json"

The comparison retains the NuFIT ordering offset in the raw objective and
reports both within-ordering and common-reference differences, without claiming
ordering significance from an approximate objective or a finite search.
Re-anchor globally if either run yields a lower feasible objective. Maximum
pilot budget is 24 chains and 120 validation candidates **per ordering**.
