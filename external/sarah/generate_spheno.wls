(* Run first native SPheno+FlavorKit generation only. *)
args = Rest[$ScriptCommandLine];
If[Length[args]!=1,Print["Usage: wolframscript -file external/sarah/generate_spheno.wls /path/to/SARAH.m"];Exit[2]];
sarah = ExpandFileName[First[args]];
models = DirectoryName[ExpandFileName[$InputFileName]];
If[!FileExistsQ[sarah] || !FileExistsQ[FileNameJoin[{models,"ZeeRG","SPheno.m"}]],Print["Missing SARAH.m or SPheno.m"];Exit[2]];
Get[sarah];
SARAH[InputDirectories] = Prepend[SARAH[InputDirectories], models];
Start["ZeeRG"];
Print["GENERATION_OPTIONS=",InputForm[Options[MakeSPheno]]];
MakeSPheno[TwoLoop->False,IncludeFlavorKit->True,IncludeLoopDecays->False,Include2loopMasses->False];
Print["MAKE_SPHENO_RETURNED: inspect output files and warnings before compilation"];
