#!/usr/bin/env python3
"""Compare fixed-input logs at Q/2, Q, 2Q. No physics acceptance."""
import argparse
import json
import math
import re
from pathlib import Path
from native_input_gate import NAMES, sha
def read(path):
    s=(path/"run.log").read_text()
    if "Finished!" not in s or not (path/"output.spc").is_file():
        raise ValueError(f"unfinished {path}")
    inp={}; coef={}; begin=[]; end=[]
    def f(x): return float(x.replace("D","E").replace("d","e"))
    for l in s.splitlines():
        m=re.search(r"ZEERG_SCALE_(BEGIN|END|INPUT|COEF)\s+(.*)",l)
        if not m: continue
        tag,tail=m.groups()
        if tag=="BEGIN": begin.append(list(map(f,tail.split())))
        elif tag=="END": end.append(f(tail))
        elif tag=="INPUT":
            k,v=tail.split(maxsplit=1)
            if k in inp: raise ValueError(f"duplicate input {k}")
            inp[k]=v
        else:
            c=re.fullmatch(r"(\w+)\s+([\d\s]+)\(\s*([^,]+),\s*([^)]+)\)\s*",tail)
            if not c: raise ValueError(f"invalid coefficient {tail}")
            k=c[1]+":"+ ",".join(c[2].split())
            z=complex(f(c[3]),f(c[4]))
            if k in coef or not (math.isfinite(z.real) and math.isfinite(z.imag)):
                raise ValueError(f"duplicate/nonfinite {k}")
            coef[k]=z
    if len(begin)!=1 or len(end)!=1 or not coef or not inp:
        raise ValueError(f"incomplete trace {path}")
    q0,q=begin[0]
    if abs(end[0]/q-1)>1e-12:
        raise ValueError("loop scale changed inside LFV block")
    messages=(path/"Messages.out").read_text()
    return q0,q,inp,coef,messages
def serial(z): return [z.real,z.imag]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result={"status":"SCALE_DIAGNOSTIC_ONLY","cases":{}}
    for name in NAMES:
        paths=[a.root/q/name for q in ("half","nominal","double")]
        if len({sha(x/"input.in") for x in paths})!=1: raise ValueError("different cards")
        lo,mid,hi=map(read,paths)
        if not(lo[2]==mid[2]==hi[2]): raise ValueError("different internal vertices/masses")
        if not(set(lo[3])==set(mid[3])==set(hi[3])): raise ValueError("different coverage")
        if any(abs(x[0]/mid[0]-1)>1e-12 for x in (lo,hi)): raise ValueError("different base scales")
        for x,factor in zip((lo,mid,hi),(.5,1.,2.)):
            if abs(x[1]/x[0]-factor**2)>1e-12: raise ValueError("unexpected scale")
        rows={}
        for k,z in mid[3].items():
            l,h=lo[3][k],hi[3][k]
            slope=(h-l)/(2*math.log(4))
            curvature=h+l-2*z
            rows[k]={"nominal":serial(z),"half":serial(l),"double":serial(h),
                     "dC_dlogQ2":serial(slope),"abs_slope":abs(slope),
                     "abs_curvature":abs(curvature)}
        groups={}
        for k,v in rows.items():
            family=k.split(":")[0]
            key="heavy" if family.startswith("HEAVY_") else "scalar_penguin" if family.startswith("PSO") else "vector_penguin" if family.startswith("PVO") else "box" if family.startswith("BO") else "tree" if family.startswith(("TSO","TVO")) else "Higgs" if family.startswith("OH2l") else "dipole" if family.startswith("OA2l") else "photon_monopole" if family.startswith("OA1") else "other"
            groups.setdefault(key,[]).append(k)
        stats={}
        for key,ks in groups.items():
            worst=max(ks,key=lambda k:rows[k]["abs_slope"])
            scale=max(abs(mid[3][k]) for k in ks)
            stats[key]={"max_abs_slope":rows[worst]["abs_slope"],"largest_slope_key":worst,
                        "max_nominal_magnitude":scale,
                        "max_abs_curvature":max(rows[k]["abs_curvature"] for k in ks)}
        result["cases"][name]={"Q_GeV":math.sqrt(mid[0]),"n_coefficients":len(rows),
                              "groups":stats,"coefficients":rows,
                              "messages":{q:x[4].splitlines() for q,x in zip(("half","nominal","double"),(lo,mid,hi))}}
        print(name,"Q=",math.sqrt(mid[0]),"coefficients=",len(rows))
        for key,v in stats.items(): print(key,json.dumps(v))
    if a.output.exists(): raise FileExistsError(a.output)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    main()
