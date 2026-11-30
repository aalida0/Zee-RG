# Local pilot (no condor), run v5pilot_local — execution test, not a physics result

Setup: 20 chains from the 5 V2 starts (`results/v2/pilot_starts.json`; 4 reference points + 1 from the 300-start search), job list `condor/expected_jobs_pilot_v5pilot.json`, 1000 proposals per chain (shortened), 2 chains in parallel, code at the commit of this report, `ZEE_INPUTS=modern2026`, complete LFV validator in the cuts, CMIN = 5.6178 (upper bound on the minimum; global multistart NOT_RUN). Outputs: `results/pilot_v5/out/`.

| Item | Result |
|---|---|
| Chains complete (1000 proposals) | 20/20; mean wall 393 s (173–989 s) |
| Chains that reached their target (left the climb phase) | 11/20. Not reached: 4 chains at logL 14 (start 0/1/1/4), 3 from start 4 (logL 10/12 and tau_mu_g 10), plus 2 more logL-14 maximisers: climb needs more than 1000 proposals |
| Stored records | 119 (all sample chains that reached target): 108 PASS, 11 FAIL |
| Cause of the 11 FAIL | all `vacuum = deeper` (a deeper tree-level minimum found at storage); the chain gate has no vacuum test, so the chain walks through such states: DESIGN ISSUE |
| Nominal / stress status of the 119 records | NOMINAL_COMPLETE 119; STRESS_PASS 119 (all physical-failure scales, 5 screening variants) |
| Post-burn acceptance, sample chains | min 0.08, median 0.11, max 0.15 (below the 0.2–0.7 checklist range) |
| Rejections (all proposals) | chi2 13908, rg_start 388, cutoff 245, higgs 139, limit 129, box 168 |
| Maximisers (existence, lower bounds) | mu->e gamma 1.50e-13 (at the 1.5e-13 limit, certified scale 10^11.1, start 0), tau->mu gamma 1.89e-8 (10^15.0 screening scale), h->tau mu 5.4e-4 |

Not done: no convergence diagnostics (chains too short), no P(valid | screen reject) / P(screen reject | valid), no 13-variant or matched validation of stored points, scale values are 10/decade SCREENING scales. Thresholds, seeds, hashes and schema are NOT frozen.
