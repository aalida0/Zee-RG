# Box cancellation results and matched-input dipole trace

User-reported trace: for BP2/BP5 in Box2L2d, Box2L2u and Box4L, the
accurately summed (math.fsum) complex VLL values are identical across
the two massless-neutrino bases. Native absolute differences respectively
(1.277566e-25, 6.362361e-24, 5.353715e-24) and
(6.583216e-26, 1.101518e-23, 4.355495e-24).
Sum of absolute summands ranges 4.757364e-8 to 3.330432e-7.
Native discrepancies are of roundoff scale relative to those sums.
Trace closure to the native coefficient still needs checking from the
JSON, which was not supplied; no general coefficient basis PASS claimed.
Only three VLL structures were traced, no waiver for other structures.
No physical rates changed and weighted C0 warnings are gone.

Next independent dipole check must use the actual arguments of
CalculateGamma2l, not archived benchmarks or indiscriminately SLHA pole
masses: LowEnergy computes couplings at its local matched scale, then
replaces neutral masses by pole-like values. The previous logs do not
provide all exact internal complex vertices. patch_dipole_trace.py
logs them and separates all seven nonzero vertex diagram topologies
(14 chiral updates), plus the native normalized raw OA2l total.
The ten external-leg wave topologies have zero dipole updates in the
supplied generated source. This does not certify their monopole terms.
Full-model only logs, unchanged amplitudes. Reconstruct the native
K2 convention from LowEnergy (factor -1/(2 e(MZ) m_parent_running)),
compare individual amplitudes to gate2/dipole_xcheck with matching
couplings, masses, orientation and chirality; pure gauge and mixed
pieces are separately traced. Do not mix in Barr-Zee contributions.
No new physics parameters, no scan, no LFV acceptance. Source pattern
counts checked against supplied original Gamma2l body; native patch
compile/execution not performed by assistant.
