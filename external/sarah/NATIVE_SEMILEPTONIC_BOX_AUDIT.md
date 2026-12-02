# Physical scalar semileptonic box matching

Executed diagnostic at BP2/BP5, fixed logged native inputs. This is not a
production conversion gate. Existing zee/lfv_full.py operators builds CQ
from photon and Z penguins; semileptonic scalar and vector boxes are absent
there, including doublet contributions. Do not double count leptonic boxes.

## Independent matching
Use stripped physical vertices i*c_X, row=bar fermion, col=fermion,
and external order incoming lepton A, outgoing B, incoming quark C,
outgoing D. Real neutral scalars allow connected pairings AD/CB and
AC/BD. Fermion momenta respectively k,k and k,-k at zero external
momenta. Four i vertices, four i propagators, no closed fermion loop.
Euclidean Wick rotation gives minus for k^2 and plus for mass product.
Thus the vector term of the former pairing is -I_v/(64pi^2) and of
the latter +I_v/(64pi^2), while both scalar terms are +m_f*m_g I_s/(16pi^2).
Sum over ordered physical h,H,A masses and all internal lepton/quark
flavours. Charged scalars allow AD/CB for d and AC/BD for u only.
Both physical charged scalars and both singlet and doublet Yukawas
are retained. Charged scalar mass-product terms vanish for m_nu=0.
Use direct Euclidean radial integrals
I_v = int_0^infty dt t^2/[(t+f)(t+g)(t+a)(t+b)],
I_s = int_0^infty dt t/[(t+f)(t+g)(t+a)(t+b)], squared masses.
Equal mass M^2=100 test: I_v=1/300, M^2 I_s=1/600, passed.
At zero neutrino mass skip mass-product integral (not zero times
an IR divergence). All evaluated coefficients in GeV^-2.

## Executed independent native comparisons
Use original generated Box2L2d/u, hash verified, compiled in temporary
harness with supplied Control, Mathematics, LoopFunctions.
Isolate neutral and charged physical scalar vertices separately by
zeroing irrelevant vertices, no source modification or model build.
Complex coefficient family norm residuals, C_ind + C_native,
normalized to max norm. Max neutral vector residual BP2 3.00017e-15,
BP5 7.33234e-15; scalar 3.82729e-11, 2.02444e-10;
charged vector 3.88470e-16, 3.02639e-15. Both charged scalar families
exact zero. For these tested mu-e texture points, sum of physical
scalar boxes reproduces minus the FULL logged u,d raw native box
coefficient families, including original gauge/Goldstone diagrams:
vector max 2.78894e-15, 6.89069e-15; scalar 3.82729e-11, 2.02444e-10.
The native tensor coefficients are not independently validated.
The match supports vanishing of remaining native gauge/Goldstone
contributions in this restricted leading approximation: each single
physical-scalar plus gauge or Goldstone pair requires a direct mu-e
transition, absent for this texture; pure gauge is flavour diagonal
in the massless-neutrino identity basis. Not a full R_xi calculation,
and not applicable to generic tau transitions.

## Aligned quark projection and six-flavour scalar-density matching
At the native inputs, max abs first-generation vector coefficient
1.68743e-21 / 1.17539e-21; largest originates in neutral up-sector
FCNC, consistent with earlier matching problem. Restore tree-level
quark alignment by reconstructing neutral quark couplings from
native local running masses, v, ZH/ZA and archived tb; charged
couplings from native masses, g2 and CKM extracted from W vertex
(unitarity checked). This also restores CKM-mediated top/down boxes,
not simply zeroing a single problematic coefficient. Projected
max first-generation vector 7.54811e-21 / 4.32129e-21;
max first-generation scalar 3.25991e-30 / 1.11927e-30.
This is a controlled projection at native masses, not exact archived
benchmark SM input matching or a native rerun at new parameters.
All six flavours evaluated with independent formula, but only u,d
cross-checked with isolated native routines.

For coherent conversion use the existing LO KKO vector charges and
overlaps, scalar density C_Xq=(C_XL^S+C_XR^S)/2. Conditional upper
ceiling |C_XN| <= 0.94 GeV max_q |C_Xq/m_q| follows from nonnegative
light fractions with sum <=1 and LO 2/27 heavy matching. Combine
vector norm and scalar ceiling by triangle inequality. These
are standalone calculated box-subset ceilings, not bounds on
uncalculated terms nor errors on the total rate. No unknown
interference with dipoles or other penguins inferred.
| Point | CR(Al) vector only | CR(Au) vector only | Al coherent box ceiling | Au coherent box ceiling |
| BP2 aligned | 4.15267e-30 | 1.32213e-29 | 3.59904e-26 | 4.45518e-26 |
| BP5 aligned | 1.36108e-30 | 4.33340e-30 | 6.68194e-27 | 8.30712e-27 |
No threshold running or NLO QCD matching. No full rate accepted.

## Reproduction
    python3 external/sarah/zeerg_semileptonic_box_audit.py --native /path/native --common /path/common --scale /path/scale --reference external/sarah/benchmark_tree_reference.json --output /tmp/semileptonic-box.json

Requires NumPy, SciPy, gfortran and prior source/scale archives.
Executed with the exact reference values (tb from benchmark JSON).
Results JSON retained in conversation artifact. Script records family
residuals rather than asserting a physics acceptance tolerance.
Only new diagnostic files on lfv/singlet-mixed-operators; no new
production solver import. Remaining Z/scalar matching and full
interference checks, complete tau LFV and Barr-Zee validation still
open. No BP promotion or scan.
