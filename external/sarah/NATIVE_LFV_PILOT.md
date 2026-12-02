# First FlavorKit pilot: not validated

User run 2026-12-02, binary SHA256 1747b08d8f31fbd15cc16847f4ad1caa131e25429a976d7481f41c202b6dda61.
Both BP2 and BP5 exit 0. Output spectrum hashes 4696808664c9388da0e088e56b4f46617f01bbed7b15a575919536fee85d9940 and d4dc9b25852a3d71ce4baee56d6974f96b0d3a470eef644d6fa948d4d6d8d4c3.
Only SPHENO, SPHENOLOWENERGY, FLAVORKITQFV, FLAVORKITLFV, FWCOEF and IMFWCOEF blocks change relative to loop spectrum.
 
| Observable | BP2 | BP5 |
|---|---:|---:|
| mu e gamma | 5.57333774e-14 | 2.07033687e-14 |
| mu 3e | 3.93640979e-16 | 1.46170315e-16 |
| CR Au | 2.70967051e-16 | 1.00289286e-16 |
| CR Al | 1.83572916e-16 | 6.79439977e-17 |
| tau mu gamma | 1.70068053e-12 | 1.47172756e-12 |
| h mu tau | 0.647141461 | 0.687509937 |
| Delta MBs/SM | 0.0615155329 | 0.0609399066 |
| B K mu mu | -4.45603273e-8 | -4.45140235e-8 |

Native mu e gamma is +0.35% / +12.08% compared with the archived independent one-loop references (not matched inputs). Native tau dipoles are not comparable with the total selected two-loop predictions. Higgs rates are not valid for comparison with the model-width results: decay calculation was disabled, likely normalization problem; inspect actual denominator. Negative B K mu mu rate, zero total C9/C10 and Bs VLL while SM references nonzero are serious QFV red flags. No native QFV acceptance/rejection. Investigate matching, CKM rotations and generated operators.

User's generated SPhenoZeeRG.f90 lines 404-420 show CalculateLowEnergyConstraints receives running Lagrangian parameters, not UV; nuMasses=MFv is set globally. The public SARAH master Package/SPheno/SPhenoLowEnergy.m generates fresh TreeMasses and AllCouplings before LFV operators (around 3256, 3280), and calls OneLoopMasses later in the low-energy routine. This identifies a concrete risk that zero tree UV feeds the charged scalar/gauge couplings. It is not proof of the local generated runtime value. Inspect local 4.15.4 code and instrument immediately before AllCouplings; require unitary neutrino basis, massless-neutrino basis invariance, and singlet/doublet isolated probes. Do not copy pole UV into an inconsistent tree coupling basis blindly. Identity is legitimate for exactly massless tree neutrinos if all neutrino-dependent interactions use it consistently. Audit both QFV and LFV contexts. Do not change generated code or model until source trace. No new scan, no benchmark promotion, no production code changes.
