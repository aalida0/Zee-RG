#!/usr/bin/env python3
"""Log the exact Gamma2l inputs and individual vertex dipole summands."""
import argparse
import hashlib
import json
import re
from pathlib import Path

EXPECTED="b14d09073d6647cffdbed48fd0bb2b004d6d53ceb79b1cb6dcdcccf24d8b80d0"
BODY_HASH="10b431cfa2f621c6051518d4dafbaf90b10f8aba63c028237eb8240d2455d751"
ARGS=("MAh","Mhh","MHm","MFe","MFv","MVWm","MVZ",
      "cplcFeFehhL","cplcFeFehhR","cplcFeFeAhL","cplcFeFeAhR",
      "cplFvFecHmL","cplFvFecHmR","cplcFeFvHmL","cplcFeFvHmR",
      "cplcFeFeVPL","cplcFeFeVPR","cplcFeFeVZL","cplcFeFeVZR",
      "cplFvFecVWmL","cplFvFecVWmR","cplcFeFvVWmL","cplcFeFvVWmR",
      "cplHmcHmVP","cplHmcVWmVP","cplcHmVPVWm","cplcVWmVPVWm")

def sha(b):
    return hashlib.sha256(b).hexdigest()

def instrument(s):
    m=re.search(r"(?ims)^Subroutine CalculateGamma2l\(.*?^End Subroutine CalculateGamma2l\b",s)
    if not m or sha(m.group().encode())!=BODY_HASH:
        raise ValueError("unrecognized Gamma2l body")
    b=m.group()
    ds=list(re.finditer(r"(?m)^\s*! ?Loop particles:[^\n]*",b))
    if len(ds)!=17:
        raise ValueError(f"unexpected diagram count {len(ds)}")
    labels=("Ah","Hm","W_Hm","Hm_W","W","hh","Z")
    pat=r"(?m)^[ \t]*(OA2lS[LR])\s*=\s*\1([^\n]*(?:\n[ \t]*&[^\n]*)*)"
    replacements=[]
    manifest=[]
    for d,tag in zip(ds[10:],labels):
        i=ds.index(d)
        end=ds[i+1].start() if i+1<len(ds) else len(b)
        for u in re.finditer(pat,b[d.end():end]):
            expr=re.sub(r"&[ \t]*\n[ \t]*&"," ",u[2]).strip()
            if "\n" in expr or not expr.startswith(("+","-")):
                raise ValueError("unexpected summand")
            old=u.group()
            line=(old+"\nIf (.not.OnlySM) Then\n"
                  f" Write(*,*) 'ZEERG_DIPOLE_TERM {tag}_{u[1][-1]} ',gt1,gt2,oo16pi2*({expr})\n"
                  "End If")
            replacements.append((d.end()+u.start(),d.end()+u.end(),line))
            manifest.append({"diagram":d.group().strip(),"tag":tag+"_"+u[1][-1],"expression":expr})
    if len(replacements)!=14:
        raise ValueError(f"expected 14 nonzero dipole updates, got {len(replacements)}")
    for start,end,line in reversed(replacements):
        b=b[:start]+line+b[end:]
    anchor="OA2lSL=0._dp"
    if b.count(anchor)!=1:
        raise ValueError("unexpected init")
    logs=["If (.not.OnlySM) Then"]
    logs.extend(f" Write(*,*) 'ZEERG_DIPOLE_ARG {a} ',gt1,gt2,{a}" for a in ARGS)
    logs.append("End If")
    b=b.replace(anchor,"\n".join(logs)+"\n"+anchor)
    anchor="OA2lSR=oo16pi2*OA2lSR"
    if b.count(anchor)!=1:
        raise ValueError("unexpected normalization")
    b=b.replace(anchor,anchor+"\nIf (.not.OnlySM) Then\n"
        " Write(*,*) 'ZEERG_DIPOLE_TOTAL ',gt1,gt2,OA2lSL,OA2lSR\nEnd If")
    return s[:m.start()]+b+s[m.end():],manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    path=a.model_dir/"Observables/FlavorKit_LFV_ZeeRG.f90"
    raw=path.read_bytes()
    if sha(raw)!=EXPECTED:
        raise ValueError("use a clean copy of the exact IR-fixed diagnostic source, not boxtrace")
    new,manifest=instrument(raw.decode())
    receipt={"status":"DIPOLE_TRACE_APPLIED" if a.apply else "DRY_RUN_ONLY","source_sha256":EXPECTED,
             "patched_sha256":sha(new.encode()),"summands":manifest,"arguments":ARGS}
    if a.apply:
        path.write_text(new)
        (a.model_dir/"zeerg_dipole_trace.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt["status"],len(manifest),"summand sites")
if __name__=="__main__":
    main()
