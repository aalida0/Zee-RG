# AF campaign (current)
1. `bash setup.sh` once on login.af.uchicago.edu (builds venv + HiggsTools; needs `~/zee_small.tar.gz` with `zee_data/_nufit_cache`).
2. `bash make_run.sh RUN_ID COMMIT` (frozen checkout), then `python3 make_campaign_sub.py RUN_ID pilot` (20 chains) -> `campaign.sub`; submit, inspect with the collector, and only then `python3 make_campaign_sub.py RUN_ID full` (1986 chains, start/logL-aware quotas after pilots 1 and 2; `pilot2` = 11 chains re-testing the changed cases; default WALL 2400 s; this also writes `expected_jobs_<kind>_<RUN_ID>.json`, the exact expected job IDs).
3. `condor_submit campaign.sub`; outputs `$HOME/zee_env/runs/RUN_ID/out/camp_RUN_<mode>_<logL>_<seed>.json` (atomic writes, `complete` flag, manifest with code/data hashes).
4. Copy `runs/RUN_ID/out/` here and, from the SAME frozen checkout (the collector compares code/data/package/collider-dataset hashes with the chains' manifests and stops on any mismatch, dirty checkout, missing HiggsTools or duplicate job), run `EXPECT_FILE=expected_jobs_pilot_RUN_ID.json ZEE_OUT=$HOME/zee_env/collect_RUN_ID ZEE_CACHE=$HOME/zee_env/collect_RUN_ID/bench_cache PLOTDIR=$HOME/zee_env/collect_RUN_ID/plots ZEE_DATA=$Z/zee_data ZEE_INPUTS=modern python3 -W ignore gate2/collect_campaign.py OUTDIR` (the checkout is read-only by design, so ALL outputs go to ZEE_OUT/ZEE_CACHE/PLOTDIR in a writable directory; EXPECT_FILE = exact expected job IDs, a mismatch stops the collector, ALLOW_MISSING=1 inspects a partial run; pilot and production use different RUN_IDs). Screening scales stored in the chains and in the collector (10 points per decade) are NOT final scales: final scales come from `gate2/benchmarks.py` (100 per decade) run on the finalists, with `ZEE_CACHE` and `BM_OUTPUT` pointing to the writable directory. Chains are classified COMPLETE_TARGET_SAMPLED / COMPLETE_NO_TARGET / TIMEOUT / NUMERICAL_FAILURE in the summary; plots are written separately for all stored states (raw_*) and gate-passing states (pass_*), plus verified_lfv_cutoff.pdf for the re-verified points. Finalists can then be ranked for robustness with `BM_INPUT=results/campaign_finalists.json BM_OUTPUT=results/campaign_threshold.json python3 gate2/threshold_nbhd.py`.
Starts: `results/campaign_starts.json` holds five gate-valid starts (index 0,1 = BM1, BM2; 2-4 from `gate2/make_starts.py`, m_A 0.73-1.25 TeV); the campaign explores around these only, and convergence (split R-hat, ESS) is judged per start, never pooled across starts.
Chain length is fixed at CAMP_NPROP=8000 proposals (about 0.1 s per proposal incl. certification on the dev machine = ~15 min of the 23-min wall); the pilot is for execution discovery (timing per proposal on the worker nodes, crashes, output paths); if chains hit the wall limit prefer raising WALL (or a longer queue) to shortening the chains, since a shorter chain only removes sampling time.
Pilot checklist (20 chains): every chain `complete`, no `start fails the gate`/HiggsTools errors (exit 3/4), acceptance of post-burn-in proposals 0.2-0.7, stored points > 20 per sample chain, collector prints verified/meet-cutoff counts and finalists.
Each chain applies the staged gate (gate2/campaign.py); without the Higgs module points are marked UNRESOLVED and the collector reruns the full gate.
`legacy/` holds the earlier submit files.

## What a chain does (gate2/campaign.py)
* `sample`: Metropolis walk with adaptive-covariance Gaussian proposals (learned in the first 25% of the wall time, then frozen), proposals outside the
  parameter box rejected. Stationary measure: uniform in the sampling coordinates on the region R_L = {staged gate, coarse default-input cutoff >= LOGL}.
  Every 40th accepted post-burn-in step is stored and certified over 5 matching variants (gate2/cert.py).
* `max:OBS`: hill climb; a new best point is recorded only if its certified scale (5 variants) is >= LOGL; the walk uses LOGL+1 as a prefilter.
* The collector reports split R-hat and ESS per (logL, start) basin, per-basin fractions with a chain-bootstrap interval, re-verifies with the
  full gate (HiggsTools, 200-start vacuum search, 13-variant certification) and writes `results/campaign_finalists.json` for
  `BM_INPUT=results/campaign_finalists.json BM_OUTPUT=results/campaign_bench.json python3 gate2/benchmarks.py` (100 scales/decade, 17 pieces).

## Speed test and tan(beta) profile on worker nodes (writable clone)
```
Z=$HOME/zee_env; git clone https://github.com/aalida0/Zee-RG.git $Z/work && cp -r $Z/zee_data/_nufit_cache $Z/work/zee/   # once; later: git -C $Z/work pull
cd $Z/work/condor
condor_submit node_speed.sub        # prints CPU model, evaluate and gate times for 1 and 10 processes -> $Z/logs/speed.out.<cluster>
condor_submit profile_tb.sub        # 80 single-core jobs = 10 starts x 8 tan(beta) values (DIRECT mode: each point rescaled from its start with the neutrino matrix invariant);
                                    # results in $Z/work/results/profile_tb/<start>_tb<value>.json (optimiser status, nfev, chi2 restarts, low-energy gate for chi2<=13.82)
```
`node_profile.sub` (the older fixed-tan(beta) refit from the stored minima, without the neutrino-invariant rescaling) is superseded and should not be used for any statement about tan(beta).
`+queue = "short"` and the 23-minute wall of the campaign suggest a short wall limit: if the profile jobs are killed, submit with fewer tan(beta) values per job.

## V2/V5 changes (pilot)
* Gate statistic: `chi2_acc <= CMIN + 3.84` with CMIN from `results/v2/ref_polish.json` (an UPPER bound on the minimum, not a certified one; the global multistart under the final gates is NOT_RUN); hard cuts include the COMPLETE mu->3e / conversion validator (`zee/lfv_full.py`, run lazily after the cheap tests); `ZEE_INPUTS=modern2026`.
* Records carry `nominal`, `stress`, `n_distinct_variants` (zee/rgstatus.py) and `lfv_full`. Chains certify 5 variants (screening); the collector re-verifies with 13 variants and the matched proxy for `ep` and `full-hpole-sym`.
* Starts: `results/v2/pilot_starts.json` (built by `gate2/make_starts_v2.py`; currently ONE gate-valid start, the witness; the pilot's start-finding stage must add diverse starts before chains are submitted).
* Cost (1 core, witness): ~0.17 s per proposal (was ~0.1 s), 5-variant certificate 1.2 s, tree 13 variants (100/decade) ~150 s, one matched variant ~21 s (ep + full-hpole-sym over 13 variants ~9 min).

## Pilot DAG (`pilot.dag`, run id v5pilot)
`condor_submit_dag pilot.dag`: STARTS (40 jobs x 20 from-scratch Sobol starts, polished with the production statistic; `ZEE_LFV_FULL=0` only during the polish for speed, the complete validator is applied in the gate) -> MKSTARTS (`gate2/make_starts_v2.py`: the RG-only quartics lambda_2, lambda_9, lambda_h, which do not enter any measured quantity or hard cut, are chosen on a small grid because the polish leaves them at 0, where the strict BFB test fails; complete gate = PASS required) -> CHAINS (20 chains from `starts/pilot_starts.json`).
Local test: 16 starts took 103 s on 2 cores; 1 of 16 reached the chi2 window (best 9.97, window limit 9.46 with the reference 5.62) and the rest stalled on the penalty plateau, so expect a yield of order 5% and size the number of starts accordingly. The reference points BP3c, BM2, BP1, BM1 pass the complete gate once the RG-only quartics are set (4 starts).

Measured start yield (local, 300 from-scratch Sobol starts, seed 11, `results/v2/start_search_local_seed11.json`, 32 min on 2 cores): 175 converged to finite chi2, 25 with chi2_acc <= 13, 6 inside the window (<= 9.46). Of the 12 best, 11 fail the start gate for EVERY choice of the RG-only quartics (BFB@start with large lambda_3..6, small tan(beta), heavy spectra), so they are boundary failures at the matching scale and not eligible for R_base. One new valid start (seed 28, chi2 9.03). Yield of new R_base starts: ~0.3% of Sobol starts, so the 800-start condor stage is expected to give only a few new starts; the four reference points plus these are the pilot's starts unless a gate-aware start search is added.
