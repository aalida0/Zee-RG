# IR-fixed pilot and box cancellation diagnostics

User confirms all four IR-fixed runs exit 0. Both 2700-count IR/C0check
warning classes disappear in both bases and both benchmarks. Rate and
coefficient basis residuals remain unchanged. The specified mass-weighted
C0 limit is numerically successful at these points, not proof of general
IR/UV/gauge completeness.

Largest isolated coefficient differences: BP2 6.36236e-24 (BOlluuVLL),
BP5 1.10152e-23 (same). BOllddVLL relative differences 0.6654257 and
0.5231343 correspond to absolute changes 1.27757e-25 and 6.58322e-26.
Total VLL coefficients are stable at ~3e-7 to 7e-7 in the reported
channels. Keep original coefficient basis gate FAIL pending numerical
explanation; this is consistent with but not proof of GIM cancellation.
No universal absolute tolerance or relaxation.

The actual supplied LFV source contains 22,22,31 VLL updates in
CalculateBox2L2d, CalculateBox2L2u, CalculateBox4L, respectively.
The pure W boxes sum over degenerate massless neutrino indices, so
unitarity can cause cancellation of large individual summands.
patch_box_trace.py instruments these 75 sites only for external indices
(2,1,1,1), full-model calls. It logs each term times oo16pi2 without
changing the existing accumulator. Source hash is the user-confirmed
IR-fixed LFV file. compare_box_trace.py uses math.fsum on real and
imaginary parts, checks closure to the native coefficients, reports
individual diagram absolute differences and sum-of-absolute-terms
scales. fsum addresses accumulation error only, not errors already
present in couplings or individual integral evaluations. A small
difference relative to the cancellation scale is diagnostic, not an
automatic pass; determine whether the responsible diagram is an
analytically vanishing GIM sum or a nonzero contribution that needs
stable evaluation. Inspect trace manifest for topology. No native
execution performed here. No benchmark promotion or scan.
