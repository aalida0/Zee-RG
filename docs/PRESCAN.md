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
