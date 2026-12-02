(* Step 1: native structural/vertex evidence, not SPheno generation. *)
args = Rest[$ScriptCommandLine];
If[Length[args] != 1, Print["Usage: wolframscript -file external/sarah/check_model.wls /absolute/path/SARAH.m"]; Exit[2]];
sarah = ExpandFileName[First[args]];
models = DirectoryName[ExpandFileName[$InputFileName]];
If[!FileExistsQ[sarah] || !FileExistsQ[FileNameJoin[{models,"ZeeRG","ZeeRG.m"}]], Print["Missing SARAH.m or ZeeRG model"]; Exit[2]];
Get[sarah];
SARAH[InputDirectories] = Prepend[SARAH[InputDirectories], models];
Start["ZeeRG"];
CheckModel[];
Print["CHECKMODEL_RETURNED (review warnings; not a PASS)"];
Print["MASS_EVEN=",InputForm[MassMatrix[hh]]];
Print["MASS_ODD=",InputForm[MassMatrix[Ah]]];
Print["MASS_CHARGED=",InputForm[MassMatrix[Hm]]];
Print["NEUTRAL_YUKAWA=",InputForm[Vertex[{bar[Fe],Fe,hh}]]];
Print["PSEUDOSCALAR_YUKAWA=",InputForm[Vertex[{bar[Fe],Fe,Ah}]]];
Print["CHARGED_YUKAWA=",InputForm[Vertex[{bar[Fe],Fv,Hm}]]];
Print["CHARGED_TRILINEAR=",InputForm[Vertex[{hh,conj[Hm],Hm}]]];
Print["END_OF_DIAGNOSTICS"];
