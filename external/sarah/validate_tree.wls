(* Step 3: fixed-input tree matrices and rotations, plus quark vertices.
   No spectrum generation, no running, no LFV acceptance. *)
args = Rest[$ScriptCommandLine];
If[Length[args] != 1, Print["Usage: wolframscript -file external/sarah/validate_tree.wls /path/to/SARAH.m"]; Exit[2]];
sarah = ExpandFileName[First[args]];
models = DirectoryName[ExpandFileName[$InputFileName]];
Get[sarah];
SARAH[InputDirectories] = Prepend[SARAH[InputDirectories], models];
Start["ZeeRG"];
refs = Import[FileNameJoin[{models,"benchmark_tree_reference.json"}],"RawJSON"];
failed = {};
check[name_, value_] := (Print[name, " : ", If[TrueQ[value],"PASS","FAIL"]]; If[!TrueQ[value], AppendTo[failed,name]]);
zeroMatrixQ[a_] := And @@ (TrueQ[FullSimplify[# == 0]] & /@ Flatten[a]);
hbRules = {v2->0,ZeeMassH1Sq->-Lam1 v1^2/2,ZeeMassMixSq->Lam6 v1^2/2,RXi[_]->0};
even = FullSimplify[MassMatrix[hh] /. hbRules];
odd = FullSimplify[MassMatrix[Ah] /. hbRules];
charged = FullSimplify[MassMatrix[Hm] /. hbRules];
a2 = ZeeMassH2Sq+(Lam3+Lam4-Lam5) v1^2/2;
expectedEven = {{Lam1 v1^2,Lam6 v1^2},{Lam6 v1^2,a2+Lam5 v1^2}};
expectedOdd = {{0,0},{0,a2}};
expectedCharged = {{0,0,0},{0,ZeeMassH2Sq+Lam3 v1^2/2,-MuZ v1/Sqrt[2]},{0,-MuZ v1/Sqrt[2],ZeeMassSingSq+Lam8 v1^2/2}};
check["symbolic CP-even",zeroMatrixQ[even-expectedEven]];
check["symbolic CP-odd",zeroMatrixQ[odd-expectedOdd]];
check["symbolic charged",zeroMatrixQ[charged-expectedCharged]];

lamSymbols = {Lam1,Lam2,Lam3,Lam4,Lam5,Lam6,Lam7,Lam8,Lam9,Lam10,LamH};
Do[
 b = refs["benchmarks"][name];
 rules = Join[Thread[lamSymbols->b["quartics"]],
   {v1->refs["v"],v2->0,ZeeMassH1Sq->b["m11"],ZeeMassH2Sq->b["m22"],ZeeMassMixSq->b["m12"],ZeeMassSingSq->b["ms2"],MuZ->b["mu"],RXi[_]->0}];
 eMat = N[MassMatrix[hh] /. rules];
 oMat = N[MassMatrix[Ah] /. rules];
 cMat = N[MassMatrix[Hm] /. rules];
 rE = b["rotation_even"]; rC = b["rotation_charged"];
 masses = b["masses"];
 eTarget = {masses["h"]^2,masses["H"]^2};
 oTarget = {0,masses["A"]^2};
 cTarget = {0,masses["h1"]^2,masses["h2"]^2};
 residuals = {Max[Abs[Flatten[rE.eMat.Transpose[rE]-DiagonalMatrix[eTarget]]]],
   Max[Abs[Flatten[oMat-DiagonalMatrix[oTarget]]]],
   Max[Abs[Flatten[rC.cMat.Transpose[rC]-DiagonalMatrix[cTarget]]]]};
 Print[name," residuals (GeV^2): ",residuals];
 check[name <> " signed rotations and masses", VectorQ[residuals,NumericQ] && Max[residuals]<10^-6];
 ,{name,Keys[refs["benchmarks"]]}];

Print["UP_NEUTRAL=",InputForm[Vertex[{bar[Fu],Fu,hh}]]];
Print["DOWN_NEUTRAL=",InputForm[Vertex[{bar[Fd],Fd,hh}]]];
Print["QUARK_CHARGED=",InputForm[Vertex[{bar[Fd],Fu,Hm}]]];
Print["SINGLET_Z=",InputForm[Vertex[{conj[Hm],Hm,VZ}]]];
Print["SINGLET_PHOTON=",InputForm[Vertex[{conj[Hm],Hm,VP}]]];
Print["TREE_MATRIX_GATE=",If[Length[failed]==0,"PASS","FAIL"]];
Print["FAILED_CHECKS=",failed];
Print["NOTE: vertices printed for review, not automatically validated; no LFV gate."];
Exit[If[Length[failed]==0,0,1]];
