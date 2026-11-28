# HANDOFF (V14 state)

Frozen configuration: `ZEE_INPUTS=modern2026`, general charged-charged T term, legacy T OFF (only `tests/legacy_archive` uses it, in its own process).
Reproduce: `scripts/reproduce.sh quick` (tests + tables/figures from stored records) or `full` (also reference minimum, input variations, archive re-evaluation, four validations, interference study; ~1-2 days on 2 cores).

## Done in V14
- S, T, S+U corrected; independent real-field check (`gate2/stu_xcheck.py`, 1e-8). The c_{beta-alpha}^2 terms of S,T,U are not independently checked.
- Reference minimum 10.6459 (upper bound; multistart A/B + polishing P, `results/refit_ms_*.json`, `results/refit_reference_corrected.json`). Local minima differ by 0.04-0.1.
- BM1, BP1 polished (trust box, criterion unchanged). Margins: BM1 0.24, BM2 1.41, BP1 0.76, BP3 0.86.
- Validations (`results/corrected/validation`): BM1 and BP3c robust over 7 prescriptions (11.37, 11.31); BP1 and BM2 EP-clean only.
- Interference study (`results/corrected/dipole_interference.json`): mu->e gamma is the residual of a 97-99.8% H/A cancellation; lambda5 shifts of 0.05 change it by 0.24-2.3. BM1 stays above MEG II design only for -0.075 < d(lambda5) < +0.03.
- Matched two-loop check (BM1, BP3c): +0.56..0.70 dex. DY: NOT_TESTED explicit. Conversion-term removal: no change.
- HiggsTools pins: `results/release_pins.json`; upstream dataset issue draft: `docs/upstream_hbdataset_issue.md` (not filed).

## Open
- Certified global minimum; rerun of the campaign with the corrected statistic.
- Boundary-quartic and spectrum shifts (`threshold_nbhd.py`, `spec_*`) for polished BM1/BP1 (the manuscript text says they used the earlier BM1 vector).
- Matched two-loop for BP1, BM2; PTEP class file and subject-index codes (manuscript falls back to `article`).
