# Native one-loop neutrino diagnostic: user report 2026-12-02

Both scalar native tree gates pass: max relative mass-square residuals
BP2 3.292404e-9, BP5 1.974672e-9. Tree UV remains zero, so tree-only
LFV is not accepted. With SPhenoInput 55=1, both runs exit 0.
BP2 masses (eV) 0.00412031339, 0.00955956041, 0.0506548607;
BP5 0.00438077175, 0.00971325968, 0.050208971.
UV unitarity errors 1.059084e-9 and 7.961172e-10.

native_neutrino_match.py reuses the actual Zee-RG finite loop kernel
(zee/neutrino.py) and output SLHA running parameters, not pole masses.
It compares the full complex matrices at both tree-run and loop-run
running inputs, with Fzee=2f and Ye2W=D_HG (the repository's D_LR
is its Hermitian conjugate). It records separate sign/conjugation
hypotheses; no selection by best residual, phase fitting or Yukawa refit.
The native Takagi convention VL=UV vL must be checked in generated
Fortran, and the actual self-energy input scale/masses and lepton
basis must be verified before promotion. Source inspection is mandatory
even if one residual is small. Tree UV defect remains open for LFV
internal couplings; loop UV output alone is insufficient to establish
which mixing is used in FlavorKit. Common-library warning open.
No new spectrum run or LFV calculation in this script. It has not
been executed against the user's files by the assistant.

## Executed numerical matrix result

User's neutrino-match-01 report: BP2 direct relative matrix residual
4.1670632133e-9, BP5 2.6446941488e-9 at loop-run inputs. Eigenvalue
residuals 4.5276411784e-9 and 2.3205230815e-9. At tree-run inputs
relative matrix differences are 0.0250786568 and 0.0249639925.
Both UELMIX/UERMIX are identity. No fit or phase adjustment.
Numerical neutrino matrix gate PASS at native loop-run inputs; source
review still pending. User grep locates OneLoopFv at line 3310 and
Sigma1LoopFv at 3604 in generated LoopMasses_ZeeRG.f90; call-site
and diagonalisation body not yet inspected. Internal UV used by
FlavorKit is not established by the SLHA output alone.

## First FlavorKit diagnostic

native_lfv_pilot.py reuses the successful loop-enabled cards, enabling
only SPhenoInput 57=1. It checks prior gate receipts and binary hash,
records new/changed blocks, LFV blocks, output UV unitarity, log and
spectrum. No new scan or refit. This run is for inspection only;
no rates may be promoted before internal UV and identical-order,
identical-input dipole checks. FlavorKit does not automatically supply
the full Barr-Zee or renormalised LFV scalar calculation. Inspect the
generated call chain and couplings, and then compare one-loop dipole
amplitudes separately from two-loop terms. No pilot executed by assistant.
