#!/usr/bin/env python3
"""Audit native tree spectrum and run isolated one-loop mass diagnostics.
No LFV calculation, no refit, no benchmark promotion."""
import argparse
import json
import re
import subprocess
from pathlib import Path
import numpy as np
from native_input_gate import REF, NAMES, sections, numeric, replace_entries, sha

def block(text,n):
    return numeric(text.splitlines(),n)

def scalar(text):
    # SPheno repeats HMIX 12. Accept only identical duplicate values.
    out={}
    for line in text.splitlines()[1:]:
        data=line.split("#",1)[0].split()
        if len(data)!=2:
            continue
        key=int(data[0]); val=float(data[1].replace("D","E"))
        if key in out and out[key]!=val:
            raise ValueError(f"inconsistent duplicate entry {key}")
        out[key]=val
    return out

def matrix(text,n):
    d=block(text,2)
    return np.array([[d[i,j] for j in range(1,n+1)] for i in range(1,n+1)])

def audit_tree(c,b):
    v=scalar(c["HMIX"])[11]
    l=scalar(c["ZEERG"])
    masses=scalar(c["MASS"])
    even=np.array([[l[21]+1.5*l[1]*v*v,-l[23]+1.5*l[6]*v*v],
      [-l[23]+1.5*l[6]*v*v,l[22]+.5*(l[3]+l[4]+l[5])*v*v]])
    odd=np.diag([0.,l[22]+.5*(l[3]+l[4]-l[5])*v*v])
    charged=np.array([[0.,0.,0.],[0.,l[22]+.5*l[3]*v*v,-l[25]*v/np.sqrt(2)],
      [0.,-l[25]*v/np.sqrt(2),l[24]+.5*l[8]*v*v]])
    results={}
    for key,mat,ids in (("SCALARMIX",even,[25,35]),("PSEUDOSCALARMIX",odd,[None,36]),("CHARGEMIX",charged,[None,37,9000037])):
        rot=matrix(c[key],len(ids))
        target=np.diag([0 if i is None else masses[i]**2 for i in ids])
        res=float(np.max(np.abs(rot@mat@rot.T-target)))
        scale=max(float(np.max(np.abs(target))),1.)
        results[key]={"mass_squared_residual_GeV2":res,"relative_residual":res/scale,
                      "orthogonality_residual":float(np.max(np.abs(rot@rot.T-np.eye(len(ids)))))}
    uv=matrix(c["UVMIX"],3)
    uv_res=float(np.max(np.abs(uv@uv.T-np.eye(3))))
    return {"vev":v,"reference_vev":REF["v"],"mh":masses[25],
            "tadpole_m11_residual":l[21]+l[1]*v*v/2,
            "tadpole_m12_residual":l[23]-l[6]*v*v/2,
            "scalar_checks":results,
            "scalar_status":"PASS" if all(x["relative_residual"]<1e-6 and x["orthogonality_residual"]<1e-6 for x in results.values()) else "FAIL",
            "tree_uv_unitarity_residual":uv_res,
            "tree_uv_status":"PASS" if uv_res<1e-6 else "FAIL"}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-gate",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--exe",type=Path)
    args=ap.parse_args()
    src=args.input_gate.resolve()
    report=json.loads((src/"report.json").read_text())
    if report["status"]!="NATIVE_INPUT_GATE_PASS":
        raise RuntimeError("input gate did not pass")
    exe=args.exe.resolve() if args.exe else None
    if exe and sha(exe)!=report["binary_sha256"]:
        raise RuntimeError("binary differs from input gate")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    result={"input_gate_sha256":sha(src/"report.json"),"tree":{},"loop":{}}
    for name in NAMES:
        key=name+"_baseline"
        old=src/key/"input.in"
        if sha(old)!=report["cases"][key]["input_sha256"]:
            raise RuntimeError("input changed after gate")
        result["tree"][name]=audit_tree(report["cases"][key],REF["benchmarks"][name])
        print(name,"TREE",json.dumps(result["tree"][name]),flush=True)
        if not exe:
            continue
        case=out/name
        case.mkdir()
        sec=sections(old.read_text())
        # Only enable loop masses. Preserve matching flags and all inputs.
        sec["SPHENOINPUT"]=replace_entries(sec["SPHENOINPUT"],{55:1})
        inp=case/"input.in"; spc=case/"output.spc"
        inp.write_text("\n".join(l for lines in sec.values() for l in lines)+"\n")
        rec={"input_sha256":sha(inp)}
        result["loop"][name]=rec
        try:
            run=subprocess.run([str(exe),str(inp),str(spc)],cwd=case,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=240)
            (case/"run.log").write_text(run.stdout)
            rec.update(exit_code=run.returncode,log_tail=run.stdout.splitlines()[-25:])
            if run.returncode or not spc.exists():
                raise RuntimeError("native loop run failed")
            rec["spectrum_sha256"]=sha(spc)
            blocks=sections(spc.read_text())
            rec["info"]=blocks.get("SPINFO",[])+blocks.get("SPHENOINFO",[])
            if any(re.match(r"\s*4\s",l) for l in rec["info"]):
                raise RuntimeError("native error status")
            m=scalar("\n".join(blocks["MASS"]))
            rec["neutrino_masses_eV"]=[abs(m[k])*1e9 for k in (12,14,16)]
            u=matrix("\n".join(blocks["UVMIX"]),3).astype(complex)
            if "IMUVMIX" in blocks:
                u+=1j*matrix("\n".join(blocks["IMUVMIX"]),3)
            rec["uv_unitarity_residual"]=float(np.max(np.abs(u@u.conj().T-np.eye(3))))
            rec["status"]="NONZERO_UNITARY_DIAGNOSTIC" if min(rec["neutrino_masses_eV"])>=0 and max(rec["neutrino_masses_eV"])>0 and rec["uv_unitarity_residual"]<1e-6 else "NEUTRINO_DIAGNOSTIC_FAIL"
        except Exception as e:
            rec.update(status="NATIVE_LOOP_ERROR",error=str(e))
        print(name,"LOOP",json.dumps(rec),flush=True)
        (out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    result["status"]="DIAGNOSTIC_ONLY_NEUTRINO_MATCH_PENDING"
    (out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["status"])

if __name__=="__main__":
    main()
