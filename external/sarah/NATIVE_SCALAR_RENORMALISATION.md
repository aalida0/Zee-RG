# Native scalar-penguin renormalisation source audit

Exact user-supplied library src/LoopFunctions.f90 SHA256
8142a813fcc00283d1de2865266be04ff1de25c09422b24b04d57523a6595a24.
Private divergence=0 at line 33; A0 line 340 and B0 748/751 use it.
B1 derives from A0/B0 (767--921). C00_3m uses vertexC0tilde (1537--1541);
vertexC0tilde's explicit divergence addition is commented at 13062,
whereas vertexC0tildeaux adds it at 10767/10769. KilianB0C0 has a
two-small-mass finite limit at 10736. Do not simply toggle a private
divergence variable: the pole bookkeeping would be inconsistent.
Settings.f90 line 47 has a distinct divergence symbol used by
AddLoopFunctions, SA_B0 etc. SetDivergenceAdd at 1740--1750 changes that
symbol, not the private one. FlavorKit_LFV imports LoopFunctions and
uses its functions, not SA_B0 and the divonly machinery. Local Finite
is not a UV-pole switch. No proof of a model-specific finite
renormalised Yukawa vertex from setting the pole part to zero.
Generated H2l includes the tree and wave/vertex terms, no explicit
Zee Yukawa counterterm identified. The MS-like finite parts alone do
not establish scheme matching, scale independence or completeness.

The original LowEnergy code runs to MZ, constructs couplings, replaces
neutral masses and calls 24 full-model LFV routines between original
lines 4499 and 5498. The actual loop-integral Q may differ from the
nominal matching scale; log it, do not assume. patch_native_scale_trace
changes only this block's loop-log scale with ZEERG_SCALE_FACTOR,
then restores it. All masses, couplings and external indices fixed;
logs all full-model operator outputs including crossed boxes,
photon monopoles, dipoles, H and Z vertices and tau channels. Verify
actual fixed input logs before evaluating slopes. The scale response
is a diagnostic for explicit logarithmic dependence, not a direct
UV-pole calculation or an RG scale uncertainty. Nonzero scalar slopes
can be physical at fixed running Yukawas, and must be matched to
running, mass-basis rotations and renormalisation before interpretation.

Generated MuEconversion (464--639) uses only u,d,s, fixed GSp/GSn
and Zeff/Fp, not Zee-RG's KKO six-flavour scalar matching. Native
PengS2L2d enumerates d,s only; PengS2L2u enumerates u only (4918/5062).
Additional calls extract raw c,b,t scalar penguins into separate scratch
outputs, not original rate arrays. Their validity as heavy-quark
matching coefficients still needs checking (kinematics, normalization,
QCD matching, gauge and UV tests). Do not use the numbers as a certified
bound or replace KKO with native conversion.
Common-library Model_Data.f90 line 2114 writes out of bounds in
Initialize_RPexplicit, a legacy RPV squark initialization routine.
Only call sites found in supplied common src are RPtools 1098/1841,
not generated SPhenoZeeRG main. This narrows the warning, but a full
reachability/bounds-check run is still needed; no unrelated edits.
Source patterns for 24 calls and their outputs checked against original
uploaded source. Native compile/run not executed by assistant.
No parameter scan, no promotion.
