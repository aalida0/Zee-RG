# V6 pre-scan review: checklist and changelog

Scope rule kept: no new sampling algorithm, no new theory programme, no enlargement of the texture/parameter box, no full two-loop matching.
Status words: DONE (code + executable test), TEXT (manuscript only), OPEN (not done; stated, not hidden).

## P0.1 Flavour windows are requirements
- DONE `zee/hgmodel.py`: `window_limits()`, `window_ok()` (NaN fails); Δm_Bs/SM ∈ [0.897, 1.110], R(B→τν) ∈ [0.573, 2.135] as hard cuts.
  Wired into `gate2/accept.py` (`win_*` cuts), `gate2/campaign.py` `stage_gate` (reject reason `flavour`), and the reference objective (`res_acc` hinges).
- DONE release manifest records the windows and the SM inputs (`campaign.manifest()['flavour_windows']`).
- DONE tests: `tests/test_flavour_windows.py`; B→Xsγ pure-doublet / degenerate-mass limits already in `tests/test_bsg.py`.
- TEXT Sec. 3 quark paragraph: windows are cuts; the B→τν envelope is not a calibrated combined CL; obsolete "classes" wording removed.
- Result: all five pilot starts and the historical 5.62 witness pass both windows (Δm_Bs ratio 1.039, B→τν ratio 1.000).

## P0.2 LFV
- DONE the cheap gate and the final record use the same complete one-loop validator (no separate conversion screen; `CR_lo` text removed).
- DONE `H.lfv_record(ob)`: per-observable value / limit / ratio / status; μ→3e (1.0e-12) is in the limit table; conversion and μ→3e are `PASS_INCLUDED`
  and the overall status is `UNRESOLVED` while the omitted amplitudes (Higgs penguins, S^(N) overlaps, Goldstone/gauge, f-channel) are not bounded. Stored in `full_record`, `accept`, collector.
- DONE test: Barr–Zee classes and H±W∓γ vanish for μ↔e in the texture (`tests/test_dipfull.py`).
- OPEN bounds or inclusion of the omitted amplitudes at headline points (dipole-cancellation region, large f/D); independent limiting check of chirality/interference
  beyond the existing Born/Ward/a_μ anchors; separate check of the conversion semileptonic matching. Until then no headline LFV statement is `PASS`.

## P0.3 Universality
- DONE tests: SM limit (all ratios 1, χ² = 1.80), coherent singlet V−A interference (constructive), G_F cancellation in the two independent ratios, complex D entries (phase-independent).
- TEXT wording "tree-level rate including the listed operators"; 0.526 bound stated for complex off-diagonal entries (diagonal has the extra mass term); G_F shift δ_μe stored (≈2e-13 at the witness), not propagated.

## P0.4 RG status logic
- DONE `gate2/matched_scales.py`: 11 required labels decide nominal completeness (`required_complete`, `min_required`); qscale labels are stress only; distinct boundary problems computed once (`piece_matched_all`, `n_distinct`).
- DONE `gate2/validate_finalist.py::assess`: `nominal` block (central `full-hpole-sym` and `ep` kept separate, spread, tier agreement, other prescriptions diagnostic), `witness_eligible` requires the full-Yukawa runs (central and ep).
- TEXT strict λ_h > 0, flat (not necessarily unbounded) at λ_h = 0, explicit negative direction of the portal form for the old reference failure; BFB statuses and ε_bfb = 1e-6 frozen; 0.02 is a scan policy only.
- OPEN a stratified full-Yukawa pilot (large D/f, tanβ, cutoff) and the singular-value monitor over a run.

## P0.5 Vacuum / trilinear
- DONE `zee/vac.py`: starts at M/(v√λ), μ/(v√λ) besides M/v, μ/v; charge-breaking start count recorded; test in `tests/test_campaign_v2.py`.
- TEXT 30 v is a search convention; unresolved separate from deeper; claims restricted to controlled points.
- OPEN trilinear thresholds (`rgstatus.TRILINEAR_THRESHOLDS`) are NOT_FROZEN: to be frozen from the pilot.

## P0.6 Reference / gate
- DONE generation window Δχ² ≤ 10 (`AC.DCHI2_GEN`), nested sensitivity classes 3.84 / 6 / 10 (`AC.chi2_class`) stored per point; HiggsSignals margin unchanged at 3.84.
- DONE the historical witness is re-evaluated under all V6 gates and archived: `results/v2/witness_reeval_v6.json`
  (PASS, χ²_acc = 5.6178, class D3.84, flavour windows pass, DY, HiggsTools, vacuum; LFV overall UNRESOLVED).
- DONE collector keeps one validation per exact key with dwell counts, records χ² class and LFV status; extremal eligibility is per tier (existing `best-obs@Λ_k`).
- TEXT tier-specific Λ_k, validated screen rejects remain eligible, "more than two decades" correction, stratum-specific rates, unresolved ≠ exclusion, R̂/ESS diagnostics only, pilot exit contract.
- OPEN global-multistart reference under the final gates (CMIN is an upper bound, NOT_RUN); the 126-candidate matched validation; numerical pilot thresholds, budget, seeds, hashes.

## P1 manuscript
- TEXT m_ββ: KamLAND-Zen 28–122 meV (arXiv:2406.11438), classification only (`H.M_EE_CLASS = 0.122`); no NO preference inferred from the 0.12 eV cut.
- TEXT |Δa_e| convention (absolute value of the new-physics part, signed value stored); φ1, φ2 as the initial Higgs-basis fields; splitting dominance conditional on the actual total amplitude, M^-4 scaling in decoupling, spectator-quartic caveat; DY NOT_TESTED wording (> 500 GeV and total leptonic BR ≤ 5 %) made consistent.
- OPEN move implementation logs / historical Higgs mass / old optimiser numbers to an appendix; reference and TODO clean-up after the pilot; citation for the measured a_e.

## Verification
- Full suite: 318 passed, 1 skipped.
- Draft: 25 pages, no undefined references.
