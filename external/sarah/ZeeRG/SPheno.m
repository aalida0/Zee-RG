(* First native low-energy build: tree and one-loop spectrum, FlavorKit.
   Boundary is Higgs basis, not the generic-basis beta convention.
   No physical LFV acceptance implied by generation. *)
OnlyLowEnergySPheno = True;
MINPAR = {
 {1,Lam1IN},
 {2,Lam2IN},
 {3,Lam3IN},
 {4,Lam4IN},
 {5,Lam5IN},
 {6,Lam6IN},
 {7,Lam7IN},
 {8,Lam8IN},
 {9,Lam9IN},
 {10,Lam10IN},
 {11,LamHIN},
 {12,ZeeMassH2SqIN},
 {13,ZeeMassSingSqIN},
 {14,MuZIN},
 {15,tbIN}
};
RealParameters = {Lam1IN,Lam2IN,Lam3IN,Lam4IN,Lam5IN,Lam6IN,Lam7IN,Lam8IN,Lam9IN,Lam10IN,LamHIN,ZeeMassH2SqIN,ZeeMassSingSqIN,MuZIN,tbIN};
ParametersToSolveTadpoles = {ZeeMassH1Sq,ZeeMassMixSq};
DEFINITION[MatchingConditions] = {
 {v1,vSM}, {v2,0},
 {Ye,YeSM}, {Yd,YdSM}, {Yu,YuSM},
 {g1,g1SM}, {g2,g2SM}, {g3,g3SM}
};
BoundaryLowScaleInput = {
 {Lam1,Lam1IN},
 {Lam2,Lam2IN},
 {Lam3,Lam3IN},
 {Lam4,Lam4IN},
 {Lam5,Lam5IN},
 {Lam6,Lam6IN},
 {Lam7,Lam7IN},
 {Lam8,Lam8IN},
 {Lam9,Lam9IN},
 {Lam10,Lam10IN},
 {LamH,LamHIN},
 {ZeeMassH2Sq,ZeeMassH2SqIN},
 {ZeeMassSingSq,ZeeMassSingSqIN},
 {MuZ,MuZIN},
 {Ye2W,LHInput[Ye2W]},
 {Fzee,LHInput[Fzee]},
 {Yu2,-tbIN Yu},
 {Yd2,-tbIN Yd}
};
(* Matched SM Yukawas are running quantities. Compare actual output
   matrices before using the benchmark tree reference or LFV results.
   No automatic adjustment of the input Ye2W or Fzee to restore oscillations. *)
ListDecayParticles = {Fu,Fe,Fd,hh,Ah,Hm};
ListDecayParticles3B = {{Fu,"Fu.f90"},{Fe,"Fe.f90"},{Fd,"Fd.f90"}};
AddTreeLevelUnitarityLimits = False;
DefaultInputValues = {
 Lam1IN->0.2615256822974506, Lam2IN->0.2505686239409261,
 Lam3IN->0.554595255908688, Lam4IN->-0.24776623376050502,
 Lam5IN->0.15560040813187284, Lam6IN->-0.10923308724870952,
 Lam7IN->0.1257030565866512, Lam8IN->-0.04434458708987855,
 Lam9IN->0.309909176638582, Lam10IN->-0.0581665397194178,
 LamHIN->0.21540146947834138,
 ZeeMassH2SqIN->223966.2714748721, ZeeMassSingSqIN->822460.1433780686,
 MuZIN->604.941421635289, tbIN->0.4311667876318832
};
(* The template's defaults are not a physical BP2 without the full
   complex Yukawa input blocks. *)
