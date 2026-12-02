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
