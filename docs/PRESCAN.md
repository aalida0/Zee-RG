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
