(* First native low-energy build: tree and one-loop spectrum, FlavorKit.
   Boundary is Higgs basis, not the generic-basis beta convention.
   No physical LFV acceptance implied by generation. *)
OnlyLowEnergySPheno = True;
(* SM matching uses a single VEV-carrying doublet in the Higgs basis.
   This flag controls SPheno's SM matching, not the physical field content. *)
AddOHDM = True;
MINPAR = {
 {1,InputLam1},
 {2,InputLam2},
 {3,InputLam3},
 {4,InputLam4},
 {5,InputLam5},
 {6,InputLam6},
 {7,InputLam7},
 {8,InputLam8},
 {9,InputLam9},
 {10,InputLam10},
 {11,InputLamH},
 {12,InputZeeMassH2Sq},
 {13,InputZeeMassSingSq},
 {14,InputMuZ},
 {15,Inputtb}
};
RealParameters = {InputLam1,InputLam2,InputLam3,InputLam4,InputLam5,InputLam6,InputLam7,InputLam8,InputLam9,InputLam10,InputLamH,InputZeeMassH2Sq,InputZeeMassSingSq,InputMuZ,Inputtb};
ParametersToSolveTadpoles = {ZeeMassH1Sq,ZeeMassMixSq};
DEFINITION[MatchingConditions] = {
 {v1,vSM}, {v2,0},
 {Ye,YeSM}, {Yd,YdSM}, {Yu,YuSM},
 {g1,g1SM}, {g2,g2SM}, {g3,g3SM}
};
BoundaryLowScaleInput = {
 {Lam1,InputLam1},
 {Lam2,InputLam2},
 {Lam3,InputLam3},
 {Lam4,InputLam4},
 {Lam5,InputLam5},
 {Lam6,InputLam6},
 {Lam7,InputLam7},
 {Lam8,InputLam8},
 {Lam9,InputLam9},
 {Lam10,InputLam10},
 {LamH,InputLamH},
 {ZeeMassH2Sq,InputZeeMassH2Sq},
 {ZeeMassSingSq,InputZeeMassSingSq},
 {MuZ,InputMuZ},
 {Ye2W,LHInput[Ye2W]},
 {Fzee,LHInput[Fzee]},
 {Yu2,-Inputtb Yu},
 {Yd2,-Inputtb Yd}
};
(* Matched SM Yukawas are running quantities. Compare actual output
   matrices before using the benchmark tree reference or LFV results.
   No automatic adjustment of the input Ye2W or Fzee to restore oscillations. *)
ListDecayParticles = {Fu,Fe,Fd,hh,Ah,Hm};
ListDecayParticles3B = {{Fu,"Fu.f90"},{Fe,"Fe.f90"},{Fd,"Fd.f90"}};
AddTreeLevelUnitarityLimits = False;
DefaultInputValues = {
 InputLam1->0.2615256822974506, InputLam2->0.2505686239409261,
 InputLam3->0.554595255908688, InputLam4->-0.24776623376050502,
 InputLam5->0.15560040813187284, InputLam6->-0.10923308724870952,
 InputLam7->0.1257030565866512, InputLam8->-0.04434458708987855,
 InputLam9->0.309909176638582, InputLam10->-0.0581665397194178,
 InputLamH->0.21540146947834138,
 InputZeeMassH2Sq->223966.2714748721, InputZeeMassSingSq->822460.1433780686,
 InputMuZ->604.941421635289, Inputtb->0.4311667876318832
};
(* The template's defaults are not a physical BP2 without the full
   complex Yukawa input blocks. *)
