#!/usr/bin/env python3
"""Trace individual VLL box summands without changing native accumulations."""
import argparse
import hashlib
import json
import re
from pathlib import Path

EXPECTED="b14d09073d6647cffdbed48fd0bb2b004d6d53ceb79b1cb6dcdcccf24d8b80d0"
ROUTINES=(("Box2L2d","BOllddVLL",22),("Box2L2u","BOlluuVLL",22),("Box4L","BO4lVLL",31))

def sha(b):
    return hashlib.sha256(b).hexdigest()

def instrument(s):
    manifest={}
    for name,op,n in ROUTINES:
        pattern=rf"(?ims)^Subroutine Calculate{name}\(.*?^End Subroutine Calculate{name}\b"
        hits=list(re.finditer(pattern,s))
        if len(hits)!=1:
            raise ValueError(f"unexpected routine count {name}")
        m=hits[0]; body=m.group()
        updates=rf"(?m)^[ \t]*{op}\s*=\s*{op}([^\n]*(?:\n[ \t]*&[^\n]*)*)"
        diagrams=list(re.finditer(r"(?m)^! Generic diagram:[^\n]*",body))
        entries=list(re.finditer(updates,body))
        if len(diagrams)!=n or len(entries)!=n:
            raise ValueError(f"unexpected diagram/update count {name}: {len(diagrams)}, {len(entries)}")
        rows=[]
        for i,(dg,up) in enumerate(zip(diagrams,entries),1):
            if not dg.end()<up.start() or (i<n and up.end()>=diagrams[i].start()):
                raise ValueError(f"diagram pairing failed {name} {i}")
            expr=re.sub(r"&[ \t]*\n[ \t]*&"," ",up[1]).strip()
            if "\n" in expr or not expr.startswith(("+","-")):
                raise ValueError(f"unexpected summand {name} {i}")
            tag=f"{name}_{i:02d}"
            rows.append({"tag":tag,"diagram":dg.group(),"preceding_lines":body[:dg.start()].splitlines()[-3:],"summand":expr})
        def add(up):
            i=next(i for i,e in enumerate(entries) if e.start()==up.start())
            row=rows[i]
            return (up.group()+"\n"
              "If ((.not.OnlySM).and.(gt1.eq.2).and.(gt2.eq.1).and.(gt3.eq.1).and.(gt4.eq.1)) Then\n"
              f" Write(*,*) 'ZEERG_BOXTERM {row['tag']} ',oo16pi2*({row['summand']})\n"
              "End If")
        changed=re.sub(updates,add,body)
        s=s[:m.start()]+changed+s[m.end():]
        manifest[name]=rows
    return s,manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    path=a.model_dir/"Observables/FlavorKit_LFV_ZeeRG.f90"
    raw=path.read_bytes()
    if sha(raw)!=EXPECTED:
        raise ValueError("use a clean copy of the exact IR-fixed diagnostic source")
    new,manifest=instrument(raw.decode())
    report={"original_sha256":EXPECTED,"patched_sha256":sha(new.encode()),"routines":manifest}
    if a.apply:
        path.write_text(new)
        (a.model_dir/"zeerg_box_trace.json").write_text(json.dumps(report,indent=2)+"\n")
    print("TRACE_APPLIED" if a.apply else "DRY_RUN_ONLY",sum(map(len,manifest.values())),"summand sites")
if __name__=="__main__":
    main()
