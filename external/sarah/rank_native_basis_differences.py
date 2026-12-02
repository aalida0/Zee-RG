#!/usr/bin/env python3
"""Rank absolute complex coefficient changes; do not relax existing basis gate."""
import argparse
import json
import re
from pathlib import Path
from compare_native_bases import audit
from native_input_gate import NAMES, sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--identity",type=Path,required=True)
    p.add_argument("--rotated",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result={}
    for name in NAMES:
        ip=a.identity/name; rp=a.rotated/name
        if sha(ip/"input.in")!=sha(rp/"input.in"):
            raise ValueError("different input cards")
        ra,qa,ca,ua,sa,ma=audit(ip)
        rb,qb,cb,ub,sb,mb=audit(rp)
        if set(ca)!=set(cb) or not ca:
            raise ValueError("different coefficient sets")
        rows=[]
        for k in ca:
            x,y=ca[k],cb[k]
            rows.append({"coefficient":k,"identity":[x.real,x.imag],"rotated":[y.real,y.imag],
                "absolute_change":abs(x-y),"relative_change":abs(x-y)/max(abs(x),abs(y),1e-30)})
        result[name]={"largest_absolute":sorted(rows,key=lambda r:r["absolute_change"],reverse=True)[:30],
            "largest_relative":sorted(rows,key=lambda r:r["relative_change"],reverse=True)[:30],
            "all":rows}
        print(name)
        for label in ("largest_absolute","largest_relative"):
            print(label)
            for r in result[name][label][:8]:
                print(r["coefficient"],"abs",r["absolute_change"],"rel",r["relative_change"])
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    main()
