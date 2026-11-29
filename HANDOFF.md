# HANDOFF (V16 state)

Frozen configuration: `ZEE_INPUTS=modern2026`, general charged-charged T term, legacy T OFF (only `tests/legacy_archive` uses it, in its own process).
Reproduce: `scripts/reproduce.sh quick` (tests + tables/figures from stored records). `scripts/reproduce.sh full` is a PARTIAL rerun from the frozen benchmark vectors (fresh reference minimum, variations, benchmark records, validations, interference, conversion removal, matched two-loop), written to `results/reproduced/`; it does not repeat the campaign/search, never overwrites frozen records, and has NOT been run to completion on an independent machine.

## V16 changes
- `reproduce.sh full`: run-specific directory (refuses a non-empty RUN_DIR), pins verified first (`scripts/verify_pins.py`, HiggsTools 1.3.0; V14 tree hashes were not reproducible and are replaced, commits unchanged), environment recorded per run, `dipole_interference.py` takes the fresh benchmark and reference files (`DI_BENCH`, `DI_CMIN_FILE`, hashes in `__meta__`), `gate2/compare_fresh_frozen.py` reports reference/eligibility differences. Full mode has still NOT been run to completion.
- Fig. 1 candidate selection checked: all 209 corrected-gate passes were first-release passes; 207 distinct points drawn (two lack a 13-variant screen); witness labels stacked.
- BP3 collider sensitivity: `results/corrected/bp3_hb_sensitivity.json` (sigma(ggH)=1.01 pb, sigma(ggA)=1.94 pb; H alone 0.45, A alone 0.48, sum 0.933; +7.2% common rate change reaches the limit). Not an independent ggF calculation.
- Manuscript: new title, shorter abstract (96.8-99.8% internal-flip cancellation, tau rates as estimates, minima of the artificial multiplier), "matching-complete" replaces "robust", DY text corrected, Fig. 4 caption (deep minimum, not zero), local wording of conclusions, BM2/BP1 as prescription-dependent comparison points.
- BP3b = BP3 with lambda5+0.05 (fixed Yukawas): gate PASS (chi2 14.067, margin 0.42), matching-complete 7/7 (min 10^11.26, same with all Yukawas), vacuum ok, BR(mu e gamma)=6.56e-14 (1.09x MEG II design), tau->mu gamma 1.71e-8, h->tau mu 2.0e-4, HB ratio 0.933 unchanged; no matched two-loop run. Records: `results/corrected/validation/validate_BP3b.json`, `results/corrected/benchmarks_BP3b.json`.
- Clean clone: `quick` passes (193+18 tests) with ZEE_NUFIT_DIR set (NuFIT tables are an external input; pinned hashes). Found and fixed: the NuFIT cache is git-ignored and was previously required to exist.

## V15 changes
- Reproducibility: `gate2/aggregate_reference.py` (re-evaluates the best vector of every batch under the active inputs; refuses to overwrite the frozen reference), unique TAG/OUT_DIR per batch in `refit_multistart.py`, isolated and fail-closed `refit_variations.sh`/`input_sensitivity.py`/`conversion_removal.py`, `two_loop_matched.py` records completeness and `__meta__` (source hash, RGE hash, inputs).
- Final-vector sensitivities: `results/corrected/threshold_nbhd.json` (boundary quartics, final BM1/BM2/BP1/BP3c) and the `spec_*` entries of `results/corrected/benchmarks_corrected.json`; tests check they belong to the final vectors.
- Matched two-loop (BM1, BP3c): all 7 prescriptions complete; +0.56..0.70 (BM1), +0.57..0.60 (BP3); minima 11.37->11.96, 11.31->11.89.
- Gauge/Goldstone STU terms: removing them changes chi2 by 2e-5, 8.9e-3, 8.5e-3, 5.8e-3 (`results/corrected/stu_vvphi_effect.json`). They are not independently checked.
- BP3 dominant HiggsBounds limit: CMS 1911.10267 ggH->mu tau, H+A combined, obs/limit 0.933 (theory-uncertainty caveat in the paper).
- Manuscript: "robust" = matching-prescription-complete; abstract with tau nominal range and local input dependence; Table 3 split in physical and RG tables; shorter App D/E; conversion terms stated as incomplete, not a constraint; HiggsTools issue draft NOT filed.

## Open
- Certified global minimum; campaign rerun with the corrected statistic.
- Matched two-loop for BP1, BM2; independent check of c_{beta-alpha}^2 terms of S,T,U and of Barr-Zee dipole terms.
- PTEP class file `ptephy_v1.cls` and subject-index codes are not available offline (manuscript falls back to `article`); journal fields of three arXiv-only references (Chen:2025yuk, DESI:2024vi, BelleII:2026tmg) are empty.
- HiggsTools upstream dataset issue not filed.
