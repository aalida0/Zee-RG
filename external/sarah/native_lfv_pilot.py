#!/usr/bin/env python3
"""Run the first two fixed-input FlavorKit diagnostics, not LFV acceptance."""
import argparse
import json
import re
import subprocess
from pathlib import Path
import numpy as np
from native_input_gate import NAMES, sections, replace_entries, read_matrix, sha
from native_spectrum_gate import scalar

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-gate",type=Path,required=True)
    p.add_argument("--spectrum-gate",type=Path,required=True)
    p.add_argument("--neutrino-match",type=Path,required=True)
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    base=json.loads((a.input_gate/"report.json").read_text())
    spec=json.loads((a.spectrum_gate/"report.json").read_text())
    nu=json.loads(a.neutrino_match.read_text())
    exe=a.exe.resolve()
    if base["status"]!="NATIVE_INPUT_GATE_PASS" or sha(exe)!=base["binary_sha256"] or spec["input_gate_sha256"]!=sha(a.input_gate/"report.json"):
        raise ValueError("input provenance mismatch")
    for name in NAMES:
        if spec["tree"][name]["scalar_status"]!="PASS" or spec["loop"][name]["status"]!="NONZERO_UNITARY_DIAGNOSTIC":
            raise ValueError("prior spectrum diagnostic failed")
        if nu["cases"][name]["comparisons"]["loop_run_inputs"]["relative_residual_direct"]>1e-6:
            raise ValueError("prior matrix diagnostic failed")
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report={"status":"LFV_DIAGNOSTIC_ONLY","binary_sha256":sha(exe),"neutrino_report_sha256":sha(a.neutrino_match),"cases":{}}
    for name in NAMES:
        old=a.spectrum_gate/name/"input.in"
        old_spc=a.spectrum_gate/name/"output.spc"
        if sha(old)!=spec["loop"][name]["input_sha256"] or sha(old_spc)!=spec["loop"][name]["spectrum_sha256"]:
            raise ValueError("loop provenance mismatch")
        case=out/name; case.mkdir()
        sec=sections(old.read_text())
        # Keep loop masses and every model input unchanged. Enable only low-energy observables.
        sec["SPHENOINPUT"]=replace_entries(sec["SPHENOINPUT"],{57:1})
        inp=case/"input.in"; spc=case/"output.spc"
        inp.write_text("\n".join(l for lines in sec.values() for l in lines)+"\n")
        rec={"input_sha256":sha(inp)}
        report["cases"][name]=rec
        try:
            run=subprocess.run([str(exe),str(inp),str(spc)],cwd=case,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=300)
            (case/"run.log").write_text(run.stdout)
            rec.update(exit_code=run.returncode,log_tail=run.stdout.splitlines()[-30:])
            if run.returncode or not spc.is_file():
                raise RuntimeError("native LFV execution failed")
            rec["spectrum_sha256"]=sha(spc)
            blocks=sections(spc.read_text()); prev=sections(old_spc.read_text())
            rec["info"]=blocks.get("SPINFO",[])+blocks.get("SPHENOINFO",[])
            if any(re.match(r"\s*4\s",l) for l in rec["info"]):
                raise RuntimeError("native error status")
            u=np.array(read_matrix(blocks,"UVMIX"))
            rec["output_uv_unitarity_residual"]=float(np.max(np.abs(u@u.conj().T-np.eye(3))))
            rec["changed_common_blocks"]=[k for k in prev if k in blocks and prev[k]!=blocks[k]]
            rec["new_blocks"]=[k for k in blocks if k not in prev]
            rec["lfv_blocks"]={k:"\n".join(v) for k,v in blocks.items() if re.search(r"LFV|FLAVORKIT|FWCOEF|WCXF",k,re.I)}
            rec["status"]="OUTPUT_AVAILABLE_NOT_VALIDATED" if rec["lfv_blocks"] else "NO_RECOGNIZED_LFV_BLOCK"
        except Exception as e:
            rec.update(status="NATIVE_LFV_DIAGNOSTIC_ERROR",error=str(e))
        print(name,rec["status"],"new blocks:",rec.get("new_blocks",[]),flush=True)
        for k,v in rec.get("lfv_blocks",{}).items():
            if "LFV" in k:
                print(v,flush=True)
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["status"])

if __name__=="__main__":
    main()
