# Basis test and infrared diagnostic

User reported rates invariant to printed precision (BP2) and 1.06e-9
(BP5), but coefficient-family maximum relative differences 0.6654257
and 0.5231343. Both bases have 2700 IR and 2700 C0check warnings per
benchmark. Keep coefficient gate FAIL. Need actual complex differences
and magnitudes; rank_native_basis_differences.py records these without
changing thresholds. Ratios of tiny cancellation-dominated quantities
can be misleading, but cannot be dismissed without absolute analysis.

Re-examined exact supplied generated LFV/QFV source files. Identified
16 LFV and 3 QFV vector-penguin C0check assignments where both internal
fermions are Fv and every use of int3 in the diagram is multiplied
by mF1*mF2. At fixed nonzero third mass the zero-mass C0 diverges
logarithmically, but the mass-weighted expression tends to zero.
Avoid evaluation in this specific limit, rather than redefining C0
globally. patch_weighted_c0_limit.py checks exact source hashes,
line sites, neutrino assignments and all four weighted uses before
applying. Leave B0C0check and C00_3m untouched; their internal
implementation still needs source review. No guarantee this accounts
for every warning. No arbitrary finite neutrino masses.

Use copied diagnostic installations, first run without --apply.
Repeat same input cards for both bases, compare warnings and rates
and full coefficient changes. Do not waive basis failure. No native
compile or rerun executed here. Common loop-library source (C0check,
B0C0check, C00_3m and C0_3m) required to understand residual warnings.
No benchmark promotion or scan.
