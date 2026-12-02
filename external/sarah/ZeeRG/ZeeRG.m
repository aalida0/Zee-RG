(* Zee-RG draft-11 Eqs. (1), (6)-(8); CP-conserving scalar boundary.
   Candidate for SARAH 4.15.x. No Z2 and no Type-II assumption.
   v2 is symbolic for tadpoles; impose v2=0 when evaluating the Higgs basis.
   Independent Yukawas at symbolic level, boundary alignment only.
   Native generation/vertex conventions still require validation. *)
Model`Name = "ZeeRG";
Model`NameLaTeX = "Zee RG";
Model`Authors = "Zee-RG";
Model`Date = "2026-12-02";

Gauge[[1]] = {B,U[1],hypercharge,g1,False};
Gauge[[2]] = {WB,SU[2],left,g2,True};
Gauge[[3]] = {G,SU[3],color,g3,False};
FermionFields[[1]] = {q,3,{uL,dL},1/6,2,3};
FermionFields[[2]] = {l,3,{vL,eL},-1/2,2,1};
FermionFields[[3]] = {d,3,conj[dR],1/3,1,-3};
FermionFields[[4]] = {u,3,conj[uR],-2/3,1,-3};
FermionFields[[5]] = {e,3,conj[eR],1,1,1};
ScalarFields[[1]] = {H1,1,{H1p,H10},1/2,2,1};
ScalarFields[[2]] = {H2,1,{H2p,H20},1/2,2,1};
ScalarFields[[3]] = {Splus,1,Sp,1,1,1};

NameOfStates = {GaugeES,EWSB};
DEFINITION[GaugeES][LagrangianInput] = {
 {LagNoHC,{AddHC->False}}, {LagHC,{AddHC->True}}
};
LagNoHC = -(ZeeMassH1Sq conj[H1].H1 + ZeeMassH2Sq conj[H2].H2 + ZeeMassSingSq conj[Splus].Splus
 + Lam1/2 conj[H1].H1.conj[H1].H1
 + Lam2/2 conj[H2].H2.conj[H2].H2
 + Lam3 conj[H1].H1.conj[H2].H2
 + Lam4 conj[H1].H2.conj[H2].H1
 + LamH conj[Splus].Splus.conj[Splus].Splus
 + Lam8 conj[Splus].Splus.conj[H1].H1
 + Lam9 conj[Splus].Splus.conj[H2].H2);
LagHC = -(-ZeeMassMixSq conj[H1].H2
 + Lam5/2 conj[H1].H2.conj[H1].H2
 + Lam6 conj[H1].H1.conj[H1].H2
 + Lam7 conj[H2].H2.conj[H1].H2
 + Lam10 conj[Splus].Splus.conj[H1].H2
 + MuZ H1.H2.conj[Splus]
 + Yd conj[H1].d.q + Yd2 conj[H2].d.q
 - Yu H1.u.q - Yu2 H2.u.q
 + Ye conj[H1].e.l + Ye2W conj[H2].e.l
 + Fzee/2 l.l.Splus);
DEFINITION[EWSB][GaugeSector] = {
 {{VB,VWB[3]},{VP,VZ},ZZ},
 {{VWB[1],VWB[2]},{VWm,conj[VWm]},ZW}
};
DEFINITION[EWSB][VEVs] = {
 {H10,{v1,1/Sqrt[2]},{sigma1,I/Sqrt[2]},{phi1,1/Sqrt[2]}},
 {H20,{v2,1/Sqrt[2]},{sigma2,I/Sqrt[2]},{phi2,1/Sqrt[2]}}
};
DEFINITION[EWSB][MatterSector] = {
 {{phi1,phi2},{hh,ZH}},
 {{sigma1,sigma2},{Ah,ZA}},
 {{conj[H1p],conj[H2p],conj[Sp]},{Hm,ZP}},
 {{{dL},{conj[dR]}},{{DL,Vd},{DR,Ud}}},
 {{{uL},{conj[uR]}},{{UL,Vu},{UR,Uu}}},
 {{{eL},{conj[eR]}},{{EL,Ve},{ER,Ue}}},
 {{vL},{VL,UV}}
};
DEFINITION[EWSB][DiracSpinors] = {
 Fd->{DL,conj[DR]}, Fu->{UL,conj[UR]}, Fe->{EL,conj[ER]},
 Fv->{VL,conj[VL]}
};
