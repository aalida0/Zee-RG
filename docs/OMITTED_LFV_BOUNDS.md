# Omitted LFV amplitudes: conservative estimates (V7 pilot, tier-12 points)

Script: `gate2/omitted_lfv_bounds.py` (assumptions A1-A4 in its docstring). Historical outputs for cand_048, 057, 058, 064, 065, 072, 073 were labelled PASS; these labels do not establish LFV eligibility. The script now always returns UNRESOLVED and reports separately whether its estimate is below the limit.
These are parametric upper estimates, not computed bounds: scalar vertex bounded with a 4*pi coupling, SM-like h Yukawas, f_N <= 0.5, S^(N) overlap
replaced by the vector overlap, amplitudes added by the triangle inequality. Omitted/included amplitude ratio: ~1e-5 (mu->3e), ~0.25-0.3 (CR(Au));
totals stay >2 orders below the limits (mu->3e < 1e-12, CR(Au) < 7e-13).
Not estimated: Goldstone/gauge loops (m_l/v), f-channel (|f|~1e-6). Those stay documented as parametric; a full calculation remains UNRESOLVED.

See `LFV_HEADLINE_VALIDATION.md` for the targeted BP1/BP2/BP5 audit and remaining requirements.
