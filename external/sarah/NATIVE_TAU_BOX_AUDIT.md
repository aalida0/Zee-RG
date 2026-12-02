# Tau box topology audit — restricted diagnostic, not a production gate

At exact logged BP2/BP5 native inputs, independently integrate the two ordered neutral physical-scalar pairings and ordinary charged-scalar box for each of the six tau channels. Generalize the existing mu-e semileptonic box radial kernels, retaining masses, complex chiral Yukawas and both charged scalars. No external exchanged graph in ordered coefficient; subtract exchanged spinor tensor explicitly in amplitude. Tensor convention sigma^{mu nu}=i[gamma^mu,gamma^nu]/2. No native full rebuild. Temporary harness splits generated Box4L and Box4Lcross by all three insertion orders; validates source hash and counts all diagram markers. Run full, neutral-only and charged-only evaluations. The remainder is a native gauge/Goldstone-associated coefficient diagnostic (not a gauge-invariant matching subset). Uses running native lepton masses for phase space and fixed tau lifetime, not archive physical rates.

## Reproduction

    OPENBLAS_NUM_THREADS=1 python3 -W error external/sarah/zeerg_tau_box_audit.py --native /path/native --common /path/common --scale /path/scale --output /tmp/tau-box.json

Same source and scale archives as previous audit. Requires gfortran, NumPy, SciPy and earlier audit modules. Do not run with -O. Locally executed; code blob a929ef4356227e3497be2fb9d500e8a4a940d2f9. Full output provided as conversation artifact.

## Executed results

Max over all twelve channels/points: original native coefficient closure 1.98432e-16; separated order sum tensor closure 5.05388e-16; independent ordered neutral tensor comparison (minus native Box4L order1 and order2) 4.34832e-9; ordinary charged box (minus Box4L order2 charged-only) 6.11950e-16. No native generated expressions changed. First attempted diagram parser missed the first marker without leading whitespace; corrected parser counts all markers and closure verified. Initial failed temporary compilation from name collision with common library constant ic fixed by local index names. Final -W error run completed.

Native raw coefficient Euclidean norms (GeV^-2) of remainder full minus neutral minus charged:

| mode | BP2 | BP5 |
|---|---:|---:|
| eee |1.9480621e-17|1.3299079e-17|
| mumumu |2.5447185e-13|1.6246729e-13|
| emumu |4.0034275e-15|2.7284820e-15|
| muee |1.2240278e-15|7.8073026e-16|
| mm_eplus |1.0819681e-34|1.2901919e-35|
| ee_muplus |2.4812459e-39|4.9447404e-39|

Remainder is nonzero and dominates the raw coefficient norm in ordinary channels. It cancels to rounding for same-sign channels, consistent with the texture zeros, not a general-gauge proof. Do not omit the mixed gauge terms in tau channels.

## Crossed convention remains unresolved

Test of native Box4L order3 against the negative exchanged independently evaluated order1 Dirac tensor fails (relative norms ~0.66–1). This is a diagnostic of a proposed mapping, not proof of an upstream physics error: external permutations and operator normalization/Fierz conventions require separate derivation. Naively interpreting the full native neutral coefficient as an ordered L_eff and then antisymmetrizing is not justified. For tau->mu- mu- e+, that naive procedure gives a tensor discrepancy of 0.0902 (BP2), 0.1003 (BP5) even after antisymmetrization, and yields different subset rates. Keep the two ordered independent graphs and explicit final-state exchange; do not insert the raw crossed coefficient sum.

## Independent same-sign partial contact rates

| mode | BP2 neutral only | BP5 neutral only | BP2 neutral+ordinary charged | BP5 neutral+ordinary charged |
|---|---:|---:|---:|---:|
| mm_eplus |2.1624832e-29|6.2742154e-30|2.4816776e-29|6.8967285e-30|
| ee_muplus |1.0807788e-32|3.6104999e-33|1.0807838e-32|3.6105084e-33|

Neutral only integration n=8 vs n=10 agrees to <2.2e-7 relative. These are partial coherent rates for ordered physical scalar boxes, not full predictions or bounds. Additional Weyl contractions, crossed matching, scalar penguins, full gauge/Goldstone and finite counterterm prescriptions, plus momentum dependence of light-lepton photon monopoles remain open. No benchmark refit, scan or production changes. Next prioritize those remaining amplitudes and independent Barr-Zee validation; do not mark tau LFV complete.
