# Native SARAH check: user-supplied diagnostic, 2026-12-02

SARAH 4.15.4 returned all requested scalar matrices and vertices.
Analytic inspection of the supplied output gives the draft mass matrices
at v2=0 and the stated tree tadpole conditions (excluding Rxi gauge fixing).
In particular, the physical charged off-diagonal is -MuZ v1/sqrt(2).
The neutral PL/PR vertex in the diagonal charged-lepton basis fixes
Ye2W = D^dagger; the antisymmetric charged singlet coefficient is Fzee,
consistent in magnitude with Fzee=2f. The relative complex signs must
still be tested with the one-loop neutrino mass matrix.
The charged trilinear also has the expected -MuZ/sqrt(2) potential
coefficient for phi1 H2+ S- and its conjugate (Feynman rule -i times
the potential derivative).

Full CheckModel warnings were not included in the excerpt.
The structural check is therefore not a complete native validation.
Run validate_tree.wls for numerical signed rotations and mass comparisons
and to print the quark/gauge vertices. This script has not been executed
in a Mathematica environment by the author of this commit.

Status: symbolic scalar matrices matched by inspection; native benchmark
test pending; LFV unresolved. No scan or RG execution.
