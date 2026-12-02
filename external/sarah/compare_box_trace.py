#!/usr/bin/env python3
"""Summarize diagram-level box cancellation and compare the two bases."""
import argparse
import json
import math
import re
from pathlib import Path
from compare_native_bases import audit
from native_input_gate import NAMES, sha

OPS={"Box2L2d":"BOllddVLL2111","Box2L2u":"BOlluuVLL2111","Box4L":"BO4lVLL2111"}
PAT=re.compile(r"ZEERG_BOXTERM\s+(\w+)\s+\(\s*([^,]+),\s*([^)]+)\)")
def csum(values):
    return complex(math.fsum(x.real for x in values),math.fsum(x.imag for x in values))
def trace(path):
    terms={}
    for tag,x,y in PAT.findall((path/"run.log").read_text()):
        z=complex(float(x),float(y))
        if not (math.isfinite(z.real) and math.isfinite(z.imag)):
            raise ValueError("nonfinite term")
        terms.setdefault(tag,[]).append(z)
    if not terms:
        raise ValueError("no box summands")
    return terms
def serial(z):
    return [z.real,z.imag]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--identity",type=Path,required=True)
    p.add_argument("--rotated",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report={"status":"CANCELLATION_DIAGNOSTIC_ONLY","cases":{}}
    for name in NAMES:
        ip=a.identity/name; rp=a.rotated/name
        if sha(ip/"input.in")!=sha(rp/"input.in"):
            raise ValueError("different input cards")
        ra,qa,ca,ua,sa,ma=audit(ip)
        rb,qb,cb,ub,sb,mb=audit(rp)
        ta,tb=trace(ip),trace(rp)
        if set(ta)!=set(tb):
            raise ValueError("different diagram coverage")
        case={}
        for routine,op in OPS.items():
            rows=[]; va=[]; vb=[]
            for tag in sorted(ta):
                if not tag.startswith(routine+"_"):
                    continue
                x,y=ta[tag],tb[tag]
                if len(x)!=len(y):
                    raise ValueError(f"different summand counts {tag}")
                sx,sy=csum(x),csum(y)
                scale=max(math.fsum(map(abs,x)),math.fsum(map(abs,y)),1e-300)
                rows.append({"tag":tag,"n_terms":len(x),"identity":serial(sx),"rotated":serial(sy),
                    "abs_difference":abs(sx-sy),"sum_abs_scale":scale,
                    "difference_over_sum_abs":abs(sx-sy)/scale})
                va.extend(x); vb.extend(y)
            if not rows:
                raise ValueError(f"missing {routine}")
            sx,sy=csum(va),csum(vb)
            scale=max(math.fsum(map(abs,va)),math.fsum(map(abs,vb)),1e-300)
            rec={"native_identity":serial(ca[op]),"native_rotated":serial(cb[op]),
                 "fsum_identity":serial(sx),"fsum_rotated":serial(sy),
                 "native_abs_difference":abs(ca[op]-cb[op]),"fsum_abs_difference":abs(sx-sy),
                 "identity_trace_closure":abs(sx-ca[op]),"rotated_trace_closure":abs(sy-cb[op]),
                 "sum_abs_scale":scale,"fsum_difference_over_sum_abs":abs(sx-sy)/scale,
                 "diagrams":sorted(rows,key=lambda r:r["abs_difference"],reverse=True)}
            case[routine]=rec
            print(name,routine,"native delta",rec["native_abs_difference"],"fsum delta",rec["fsum_abs_difference"],
                "sum_abs",scale,"delta/scale",rec["fsum_difference_over_sum_abs"])
            for r in rec["diagrams"][:3]:
                print(" ",r["tag"],"delta",r["abs_difference"],"delta/scale",r["difference_over_sum_abs"])
        report["cases"][name]=case
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    main()
