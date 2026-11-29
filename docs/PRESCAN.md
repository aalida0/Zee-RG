# Pre-scan decisions (V17)

Status of the items that must be settled before a large scan.  Nothing here is a physics result for the paper; it fixes the configuration the scan will run under.

## 1. Statistic and reference minimum
- Production statistic: `hgmodel.evaluate`, `ZEE_INPUTS=modern2026`.
- Reference minimum 10.6459 (normal ordering) is the lowest local minimum found by multistart + polishing from archived points.  It is an upper bound on the true minimum.
- Independent from-scratch search (`gate2/global_search.py`, `gate2/global_polish.py`): scalar parameters sampled by Sobol with rejection of penalised points; Yukawas first fitted to the neutrino data alone (Gaussian pulls; the NuFIT-table chi2 has plateaus and does not converge from random starts), then the full 22-parameter fit.  Seed 2026, 160 starts (87 finite): best minima after polishing 15.14, 21.23, 23.85, 32.49, 35.06.  None below the reference; the 10.65 basin was not rediscovered from scratch.  A second run (seed 11, 800 starts, 3962 s): 485 finite, 23 below 30, 11 below 20; best 14.63 before and 14.62 after polishing (next 15.83, 16.82, 16.95).  Over the 960 from-scratch starts nothing came below 14.6, so the 10.65 basin is narrow and was never reached independently; the landscape has many local minima above it.  The global minimum is therefore not certified, and may be lower than the reference.
- Margin rule for the scan: margins are quoted against the lowest chi2 found in the whole programme (updated after the scan) and are upper bounds on the true margin; points within 0.1 of the limit are flagged marginal.

## 2. Likelihood completeness (scan configuration)
- Conversion: `ZEE_NO_CONV=1` (the incomplete estimate is removed from statistic and cuts; changes chi2 of the four witnesses by < 1e-5, `tests/test_scan_config.py`).
- h -> tau mu: the two published limits (CMS 0.15%, ATLAS 0.18%) are applied directly in the gate; the unreleased hbdataset development branch is not used (its ATLAS entry is stored with a wrong exponent).  The upstream issue remains unfiled.
- Drell-Yan above 500 GeV: still NOT_TESTED, but every record now carries the expected number of pair events at 139/fb before and after the squared leptonic branching ratios (`N_pair_139fb`, `N_lep_pair_139fb`), which quantifies the absence of sensitivity.
- Gluon-fusion rates of heavy H, A: HiggsTools effective-coupling predictions, not independent.  Scan configuration `ZEE_HB_RATIO_MAX=0.8` requires a worst observed-to-limit ratio <= 0.8 for H and A (25% headroom against a common rate change); the ratio is recorded as `HB_max_obsRatio_HA` in every collider record.  BP3 (0.93) would not pass this configuration.
- tau -> mu gamma: unchanged; the gate requires the limits for s = 0, +1, -1 of the H+-W-gamma set, and rates are reported as a range.

## 3. Scan pilot (results/preScan/pilot1, summary in pilot1_summary.json)
Configuration: the existing adaptive-Metropolis driver (`gate2/campaign.py sample`) under the scan configuration (`ZEE_INPUTS=modern2026`, `ZEE_NO_CONV=1`, `ZEE_HB_RATIO_MAX=0.8`, reference `results/refit_reference_corrected.json`), cutoff target 10^12 in the coarse score (default + quartics x1.1, x0.9), stored points certified over the matching variants.  The five old campaign starts (`results/preScan/scan_starts.json`) all pass the new gate; the fit minima themselves do not (light H+- fails the HB headroom, or the quartics fail at the start).  10 chains (5 starts x 2 seeds), 4000 proposals each, 25% burn-in.
- Throughput 8.5 proposals/s per chain (17/s on the 2 cores): 10^5 proposals = 1.6 h, 10^6 = 16 h on this machine.
- 13.7% of proposals accepted; rejections: chi2 37%, cutoff 9%, start-of-flow RG 4%; HB headroom, limits and DY reject < 0.1%.
- Only 6 of 10 chains reached the cutoff target (the climb phase accepts only non-decreasing reach and the step collapses to 1e-3 for start 2 and for 3 chains of starts 3 and 4); the other 4 stored no points.  The climb is the weak stage.
- Stored points (150, 6 chains x 25-30): all meet the certified cutoff 10^12 (certified minimum 12.0-15.9, median 12.3), chi2 13.3-14.49, log10 Br(mu e gamma) -18.5 to -13.1 (median -14.6; none above 8e-14), Br(tau mu gamma) 2e-9 to 1.1e-8 (nominal), Br(h tau mu) 2.6e-8 to 6e-4.
- Not converged: split-R-hat between the two chains of a start is 1.1-2.3 for the observables with ~15 stored points per chain.  A production scan needs far longer chains (>= 10^5 proposals each) and at least 4 chains per start, and R-hat < 1.1 on the reported observables before any distribution is quoted.
- Consequence for claims: the sampled region is the neighbourhood of the five starts (tan(beta) 0.4); this is a local exploration, not a global scan.

## 4. Cutoff definition (item 3)
The reported scale of a point is the minimum over the 13 boundary-scale/rescaling/input variants and over the matching prescriptions for which all 13 variants are defined and physical (matching-complete set; a prescription with an undefined or numerically stopped variant is excluded from the minimum, not averaged in).  One-loop scale is the headline value; the PyR@TE two-loop beta functions applied to the same matched boundaries raise it by +0.4 to +0.8 in log10 at every witness (all complete prescriptions: BM1 +0.6..0.7, BM2 +0.6..0.7, BP1 +0.5..0.6, BP3b +0.6, BP3c +0.6); the shift is a statement about the beta functions only (top-only Yukawa effects, one-loop boundary values, no two-loop thresholds), so the one-loop scale is the conservative number.  Records: `results/corrected/two_loop_matched_{BM1,BM2,BP1,BP3b,BP3c}.json` (BM2, BP1, BP3b new).

## 5. Mechanisms (item 4; `gate2/mechanism_checks.py`, `results/corrected/mechanism_checks.json`, `tests/test_mechanisms.py`)
- m_H^2 - m_A^2 = lambda5 v^2 to <= 7% (BM1: 1e-5) and its shift per unit lambda5 is exactly v^2 on every slice.
- Internal-flip H/A cancellation: with the tau in the loop, A_S ~ +-(m_tau/m_S^2)[ln(m_S^2/m_tau^2) - 3/2]; C = |g(m_H^2) - g(m_A^2)|/(|g(m_H^2)| + |g(m_A^2)|) ~ (m_H - m_A)/m (L - 5/2)/(L - 3/2) reproduces the numerical decomposition C = 0.032, 0.0024-0.0026, 0.021, 0.013 to within 1-9%.
- Along lambda5 at fixed Yukawas Br(mu e gamma) is a parabola in s = (m_H^2 - m_A^2)/v^2, Br = alpha s^2 + beta s + gamma, fitted over 31 points to median 0.1% and max 0.4% for all five witnesses (the vertex is a deep minimum, 1e-17 to 1e-19, at s/v^2 = 0.0175-0.17 for BM2, BP1, BP3b, BP3c; BM1's vertex lies outside the slice).
- c_{beta-alpha} = -lambda6 v^2/(m_H^2 - m_h^2) (slope reproduced to < 0.002 on all five) and Br(h -> tau mu)/c_{beta-alpha}^2 is constant (0.44-0.50) along the slice.
- Slices for BM2, BP1, BP3b: `results/corrected/physics_slices_others.json`.
- Not established: how the Yukawa-dependent prefactors (alpha, beta, gamma) vary across the sampled region.

## 6. Vacuum and tau -> mu gamma (item 5)
- Vacuum: `gate2/vacuum_deep.py`, 4027 starts per witness (4000 random + 27 structured) over all ten real fields of the potential (both doublets and the charged singlet, so charge-breaking directions are included): no point deeper than the EW vacuum, two distinct stationary values found, same for all five witnesses.  A search of the tree-level potential at the input spectrum, not a proof; metastability and the matched potential are not treated.
- tau -> mu gamma: no independent check of the off-diagonal H+-W-gamma terms or of the charged-scalar/singlet mixing is available (GM2Calc does not contain them).  Decision: tau -> mu gamma is reported as a range over the overall multiplier s = 0, +-1 of the set and is never used to claim a rate; the gate requires the limits for s = 0, +-1.
