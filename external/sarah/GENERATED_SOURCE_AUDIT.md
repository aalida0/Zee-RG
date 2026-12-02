# Local generated-source audit (2026-12-02)

Inspected both user-uploaded tar archives (SARAH 4.15.4/SPheno 4.0.5).
TreeLevelMasses_ZeeRG.f90: CalculateMFv at 994--1157, EffPot at
2033--2175, both exactly zero symmetric matrices passed to eigensolver.
TreeMasses calls CalculateMFv then SortGoldstones; observed zero UV.
LowEnergy_ZeeRG.f90: local UV at 491; TreeMasses 1766, AllCouplings
1818; fresh TreeMasses 4463, AllCouplings 4476; Gamma2l 5398, H2l
5428; OneLoopMasses only later at 6017. CouplingFvFecHmT (Couplings
3976--4045) uses UV in both chiral couplings. LoopMasses 3356--3405
confirms M=UV^T diag(m) UV; output UV=UV_1L at 253. Numerical matrix
gate at matched loop inputs remains PASS for original binary.

FlavorKit_Observables_ZeeRG.f90 47 uses wrong hLoc=MaxLoc(Abs(ZH(2,:)),1);
53 fixed SM fallback width with decays off; kinematic factor parentheses
incorrect. Diagnostic patch chooses ZH(:,1), fixes parentheses, logs
partial width and fallback. Not a validated total-width prescription.
Do not promote Higgs BR.

QFV epsTree=1e-20 at LowEnergy line 534. Seven full-model loop calls
guarded by nested checks on all tree scalar/vector operators at
2204--2580; SM-only loop calls unguarded. Removing the seven vetoes
is a diagnostic correction, not proof of recovered QFV predictions.
QFV has other limitations: generated SM masks for scalar states need
review and numerical NaN-to-zero code is present. No QFV acceptance.

FlavorKit_LFV contains generated CalculatePengS2L2d/u, PengV2L2d/u,
PengS4L/cross, PengV4L/cross, Box2L2d/u, Box4L/cross, Gamma2l, H2l,
Z2l. Presence is not proof of completeness or finite renormalisation.
Gamma2l includes charged scalar/neutrino and gauge couplings. H2l includes
tree and wave/vertex terms; explicit scheme and UV/gauge checks remain.
LowEnergy 4487--4494 replaces neutral tree masses with loop masses after
constructing tree couplings; thus exact matched-input comparison must
use actual internal inputs rather than SLHA pole masses indiscriminately.
Native FWCOEF contains QFV, not all LFV Wilson coefficients.

patch_native_diagnostic.py checks three exact SHA256 values and patches
only a COPY of generated source. Two massless tree neutrino choices
(identity and real 45-degree rotation) support basis-invariance testing.
It logs UV, LFV dipoles and selected raw Wilson operator components.
No original binary changed, no benchmark refit, no new scan. Native
compile and rerun required; diagnostic-only, no production promotion.
Common-library warnings remain open. Subsequent comparison should check
new neutrino mass matrix against prior matched inputs and prove basis
invariance for inclusive charged-lepton LFV. For quark channels with
identified neutrino mass eigenstates, individual coefficients need not
be basis invariant; compare inclusive sums in the degenerate limit.
