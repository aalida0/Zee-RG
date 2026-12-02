# LFV remaining contributions: restricted audit (2 December 2026)

Status: PARTIAL_UNRESOLVED. This extends the headline fixed-order audit; it is not a production gate and does not change benchmark eligibility.

- Finite boundary response: direct scalar exchange from a shift in the two complex off-diagonal Higgs-basis Yukawa entries. Triangle-inequality norm budgets for Au are 9.38e-4, 1.40e-2, 1.20e-3 for BP1/2/5. These are conditional tolerances, not computed finite counterterms and not bounds on other induced LFV. Full finite VEV, tadpole, field rotation and archive matching remain open. See Grimus–Löschner arXiv:1807.00725.
- Known longitudinal Z propagator correction: maximum scalar Wilson coefficient 4.13e-25 GeV^-2; isolated mu3e rate <6e-41. Conserved coherent vector current eliminates the corresponding longitudinal term in conversion. This does not establish a full Slavnov–Taylor identity or determine independent longitudinal vertices.
- Tau physical-scalar photon/Z penguins at q^2=0 and mixed-Weyl vector contractions are added coherently to the existing tree, dipole and ordered box terms. Native isolated Box4Lcross order1 comparison over both permutations for all six channels at BP2/BP5 gives maximum relative residual 7.89e-16. Raw scalar cross coefficients are not independently mapped. Gauge/Goldstone, remaining scalar counterterms and finite-q^2 effects, including light-fermion thresholds, are unresolved. All six calculated tau three-body rates change by less than 0.2 percent; largest ratio to frozen limit 0.0149822 (BP2 mu ee).
- Six single-pseudoscalar tau channels: tree A exchange using Celis, Cirigliano, Passemar arXiv:1309.3564, Eqs.45–48, Table 4; heavy-quark anomaly at LO, aligned up/down couplings +tb/-tb and exact daughter mass phase space. Largest calculated BR 3.72085e-13 (BP2 mu eta prime), ratio 4.3266e-6 to frozen HFLAV end-2023 combined 90 percent CL limit. No claim of full semileptonic coverage; axial vector and loop terms, vector and multi-hadron final states not completed.

Run in repository root after producing the prior headline JSON:
```bash
OPENBLAS_NUM_THREADS=1 python -W error external/sarah/zeerg_lfv_remaining_audit.py --reference external/sarah/benchmark_tree_reference.json --prior /path/to/zeerg_headline_fixed_order_results.json --output /tmp/zeerg_lfv_remaining_audit.json
OPENBLAS_NUM_THREADS=1 python -W error external/sarah/zeerg_tau_weyl_native_audit.py --native /path/to/ZeeRG --common /path/to/common --scale /path/to/scale --output /tmp/zeerg_tau_weyl_native_audit.json
```

No new scan, no production integration, no promotion of unresolved LFV to PASS.
