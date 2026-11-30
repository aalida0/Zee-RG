# Local pilot, run 2 (no condor): vacuum test in the chain gate, 2000 proposals per chain

Changes against run 1 (`docs/PILOT_local_v5_report.md`): tree-level vacuum search (80 starts) added to the chain gate (`gate2/campaign.py`); 2000 proposals per chain (burn-in 500, long enough for the covariance adaptation); wall cap 2400 s. 20 chains from the 5 V2 starts, 2 in parallel (~11 h CPU-core time in total, ~5.5 h wall). Outputs `results/pilot_v5_run2/`. Execution test, not a physics result; CMIN = 5.6178 is an upper bound on the minimum (global multistart NOT_RUN); scale values are 10/decade screening values.

| Item | Run 1 (1000 prop.) | Run 2 (2000 prop., vacuum gate) |
|---|---|---|
| Chains finished all proposals | 20/20 | 16/20 (4 hit the 2400 s wall at 1807-1932 proposals: the logL-14 maximisers from starts 0/1) |
| Chains that reached their target | 11/20 | 12/20 (start 4 never leaves the climb phase: 3 chains; logL-14 from start 1/0: 5 chains) |
| Stored records | 119 (108 PASS, 11 FAIL: deeper vacuum) | 126, all PASS (vacuum ok), NOMINAL_COMPLETE 126, STRESS_PASS 126 |
| Post-burn acceptance, sample chains | 0.08-0.15 | 0.20-0.52 (median 0.30), inside the 0.2-0.7 checklist range |
| Rejections (proposals) | chi2 13908, rg_start 388, cutoff 245, higgs 139, limit 129 | chi2 14293, cutoff 2761, rg_start 1519, limit 1002, higgs 986, vacuum 1295 |
| Maximisers (lower bounds) | mu->e gamma 1.50e-13 (scale 10^11.1), tau->mu gamma 1.89e-8 (10^15.0), h->tau mu 5.4e-4 | mu->e gamma 1.49e-13 (10^10.6-11.4), tau->mu gamma 1.96e-8 (10^14.3), h->tau mu 5.8e-4 (10^12.0) |

Findings: (1) the vacuum gate removes the deeper-minimum states (1295 proposals rejected; none stored). (2) Acceptance is in range once the burn-in exceeds the covariance-learning threshold (300 states). (3) The logL-14 chains and all chains from start 4 (start scale 10^2.8 GeV) do not reach their target within 2000 proposals; the pilot needs better/higher starts or longer climbs for these strata.

## Screen error rates (`gate2/screen_rates.py`, `results/pilot_v5_run2/screen_rates.json`)
Screen = chain gate (coarse default-boundary reach + 5-variant certificate, 10/decade) at logL = 10; reference = 13 variants, tree-level boundary, 100 scales/decade. Matched prescriptions NOT included.
* Accepted sample 12: 0 below logL on the fine reference (false-accept 0/12, Wilson 95% upper limit 24%).
* Rejected sample (neighbours rejected only by the coarse cutoff, coarse reach in [8.5, 10)) 5: 0 at or above logL (false-negative 0/5, Wilson 95% upper limit 43%).
The samples are far too small to freeze a threshold or to justify a conservative pre-screen: P(valid | screen reject) is bounded only to < 43%, and the rejected stratum has 5 points. The 100-200 candidate pilot design of V5 is NOT met.

Not done: convergence diagnostics (chains short, single chains per start), matched (ep, full-hpole-sym) validation of stored points, freezes (thresholds, seeds, hashes, schema).
