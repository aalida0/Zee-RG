# Charged-singlet and mixed one-loop operators: restricted mu-e audit

Branch lfv/singlet-mixed-operators starts from b1e2de33d5ddbcad274080a9570570a61f9541aa on lfv/sarah-zee-rg. The original branch and production solver are untouched.

## Executed native extraction

The supplied source-audit, renormalisation-source and scale-validation tarballs
were unpacked locally. Compiled isolated Gamma2l (OA1 only), PengV2L2d/u,
PengV4L, Box2L2d/u, Box4L and Box4Lcross from original generated Fortran
with actual common Control, Mathematics and LoopFunctions. The prior
16-site mass-weighted C0 limit is reproduced only in temporary source;
remove the OA2 updates and their temporaries from Gamma2l because the
separate dipole-only functions are not supplied in these archives and
have already been audited. No full model compilation or source-tree edits.
For all routines use external indices (2,1,1,1) or (2,1) for the monopole.
Box4Lcross at 2111 is hypothetical: LowEnergy calls it only for four
tau channels, not mu3e. Do not double-count it.

Scale only the two conjugate singlet charged-lepton vertices by real
factors -2000,-1000,0,1000,2000. All other masses and vertices fixed.
Interpolate the degree <=4 polynomial, evaluate at physical F and at
withheld 3000 F, and also run direct physical and pure-singlet selections.
The large multipliers are numerical isolation devices, not model points
or parameter scans. All physical coefficients quoted at original F.
BP2/BP5 max direct reconstruction residual 2.16790e-29 / 6.72365e-29,
max withheld residual 3.43470e-27 / 6.56332e-28 (absolute, mixed operator
dimensions). No reported IR/C0 numerical problems in temporary fort.10.
Odd powers consistent with numerical rounding in these mu-e cases.
This is not independent diagram completeness or a gauge test.
Pure-singlet selections zero other lepton scalar Yukawas and W-neutrino
vertices solely for isolating terms; they are not physical models.

## Independent loop-integral reference

F=2f, D=LR doublet charged coupling; G=F^dag F, H=D^dag D.
U=(cos(phi),-sin(phi)), S=(sin(phi),cos(phi)), w=U*S and a,b=m_charged^2.
In existing zee/lfv_full.py convention:
a_L^f = -G_e_mu sum S_a^2/m_a^2 /(288 pi^2).
The Z charge matrix for negative charged scalars is
g_ab=sW^2 delta_ab-U_a U_b/2. Internal antineutrino minus
external left-lepton charge is -sW^2. The diagonal singlet charge
cancels the fermion/leg term, leaving
z_L^f=G_e_mu w_1^2 J(a,b)/(32 pi^2),
J=0.5(log a+log b)-integral_0^1 log[(1-t)a+tb] dt.
Here z dimensionless, a_L in GeV^-2; sign follows current production
penguin conventions. Stable symmetric quadrature uses
J=0.5 integral_0^1 [log(1-x^2)-log(1-x^2 t^2)]dt,
x=(b-a)/(a+b).
For direct four-lepton charged-scalar boxes at zero momentum:
B_ab=integral_0^1 dt/[(1-t)a+t b].
Candidate extensions of the existing doublet box sign are
C_LL=-G_e_mu G_ee (S^2)^T B S^2/(64 pi^2),
C_RL=-H_e_mu G_ee w^T B w/(64 pi^2),
C_LR=-G_e_mu H_ee w^T B w/(64 pi^2).
The sign/Fierz derivation is not independent of existing conventions.
Semileptonic two-charged-scalar integrals evaluated independently via
int_0^infty dt t/[(t+m_q^2)(t+a)(t+b)] and explicit conjugate quark
vertex products. Reference semileptonic results are in raw native
convention only. F_e_mu=0 makes the single-singlet W-H contribution
vanish in the restricted mu-e texture by flavour algebra.
All tests with real F at BP2/BP5; a complex-F matrix algebra test
is not a native complex-F amplitude test.

| Quantity | BP2 | BP5 |
|---|---:|---:|
| aL GeV^-2 | 1.7027599982e-21 | 3.3212197348e-21 |
| zL dimensionless | 4.7963694354e-17 | 5.1265800088e-17 |
| abs direct box LL GeV^-2 | 1.1050465508e-32 | 2.0956913623e-32 |
| abs direct box RL GeV^-2 | 9.8497838398e-30 | 9.4692343145e-30 |
| abs direct box LR GeV^-2 | 3.5610434384e-33 | 3.3234350509e-33 |
| max native singlet semileptonic box GeV^-2 | 2.2228750861e-31 | 2.7393869760e-31 |
| max comparison residual, fixed signs | 1.4276382199e-13 | 1.5713784718e-13 |

Fourteen comparisons per point: photon, six Z exchange coefficients
(e,u,d chiralities), three direct four-lepton box structures, four
semileptonic box structures. Photon matches OA1L/e directly.
Z and direct four-lepton box coefficients computed in existing Zee-RG
conventions match MINUS the raw native coefficients. The semileptonic
reference deliberately uses the native raw signs, so its agreement
does not determine the physical L_eff sign. Do not call this an
independent sign validation or silently flip native coefficients:
the existing convention and all relative interference signs must be
checked with explicit spinor/Fierz amplitudes. Unit tests for F=0,
F scaling, charged-mass relabeling, degeneracy, unmixed Z, photon/box
mass scaling and a complex phase algebra identity passed.
The very small contributions at these matched inputs are not rigorous
bounds on omitted diagrams or full LFV rates. No BP promotion or scan.
BP1 archive inputs can be evaluated through --reference; native
singlet comparisons for BP1 and tau remain outstanding.

## Reproduction

From Zee-RG root on this branch, unpack the three existing archives
into separate native, common and scale directories; they must contain
Observables/, src/ and lfv-scaletrace/ respectively. Run:

    python3 external/sarah/zeerg_singlet_native_audit.py --native /path/native --common /path/common --scale /path/scale --output /tmp/singlet-native.json
    python3 external/sarah/zeerg_singlet_reference.py --native-result /tmp/singlet-native.json --scale /path/scale --reference external/sarah/benchmark_tree_reference.json --output /tmp/singlet-reference.json

Requires gfortran, NumPy and SciPy. Both scripts executed locally
without --reference for the native comparison; optional archive
evaluation not part of this receipt. Exact standalone files and full
numeric JSON results supplied as conversation artifacts. No source
archive or private machine path committed. No production code change.

Next: common operator/interference sign audit, gauge completeness,
tau channels (where F_e_tau and F_mu_tau do not vanish), then Barr-Zee
validation and integration. Keep finite scalar scheme issue open.
