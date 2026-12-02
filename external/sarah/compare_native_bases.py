#!/usr/bin/env python3
"""Compare inclusive LFV and complex logged operators across massless UV bases."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
from native_input_gate import NAMES, sections, numeric, read_matrix, sha

def audit(path):
    log=(path/"run.log").read_text()
    if "Finished!" not in log:
        raise ValueError(f"incomplete run: {path}")
    sec=sections((path/"output.spc").read_text())
    if any(re.match(r"\s*4\s",l) for l in sec.get("SPINFO",[])):
        raise ValueError(f"SPINFO error: {path}")
    rates=numeric(sec["FLAVORKITLFV"],1)
    qfv=numeric(sec["FLAVORKITQFV"],1)
    c={}; uv=[]
    for line in log.splitlines():
        m=re.search(r"ZEERG_AUDIT\s+(\w+)\s+(.*)",line)
        if not m:
            continue
        key=m[1]
        z=[complex(float(x),float(y)) for x,y in re.findall(r"\(\s*([^,]+),\s*([^\)]+)\)",m[2])]
        if key=="UV":
            if len(z)!=9:
                raise ValueError("invalid UV")
            uv.append(np.array(z).reshape(3,3,order="F"))
        elif len(z)==1:
            if key in c or not np.isfinite(z[0]):
                raise ValueError(f"duplicate/nonfinite coefficient {key}")
            c[key]=z[0]
    if len(uv)!=2 or max(np.max(np.abs(u@u.conj().T-np.eye(3))) for u in uv)>1e-10:
        raise ValueError("internal UV diagnostic failed")
    messages=(path/"Messages.out").read_text()
    return rates,qfv,c,uv,sec,{"IR":messages.count("Infrared singularity"),"C0check":messages.count("Numerical problem in C0check")}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--identity",type=Path,required=True)
    p.add_argument("--rotated",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report={"status":"BASIS_TEST_PENDING","cases":{}}
    for name in NAMES:
        ip=a.identity/name; rp=a.rotated/name
        if sha(ip/"input.in")!=sha(rp/"input.in"):
            raise ValueError("different input cards")
        ra,qa,ca,ua,sa,ma=audit(ip)
        rb,qb,cb,ub,sb,mb=audit(rp)
        if set(ra)!=set(rb) or set(ca)!=set(cb) or not ca:
            raise ValueError("missing rates or coefficients")
        if min(np.linalg.norm(x-y) for x,y in zip(ua,ub))<0.1:
            raise ValueError("bases not distinct at both call sites")
        rate_errors={str(k[0]):abs(ra[k]-rb[k])/max(abs(ra[k]),abs(rb[k]),1e-30) for k in ra}
        # Use family-relative floor for tiny cancellation-dominated coefficients.
        groups={}
        for k in ca:
            family=re.sub(r"(?:[LSRVT]+)?\d+$","",k)
            groups.setdefault(family,[]).append(k)
        coeff_errors={}
        for family,keys in groups.items():
            scale=max(max(abs(ca[k]),abs(cb[k])) for k in keys)
            coeff_errors[family]=max(abs(ca[k]-cb[k]) for k in keys)/max(scale,1e-30)
        status="PASS" if max(rate_errors.values())<1e-5 and max(coeff_errors.values())<1e-5 else "FAIL"
        rec={"status":status,"rate_relative_errors":rate_errors,"coefficient_family_relative_errors":coeff_errors,"identity_messages":ma,"rotated_messages":mb,"spectrum_mass_block_identical":sa["MASS"]==sb["MASS"]}
        report["cases"][name]=rec
        print(name,status,"max_rate",max(rate_errors.values()),"max_coefficient",max(coeff_errors.values()),"warnings",ma,mb)
    report["status"]="BASIS_TEST_PASS_DIAGNOSTIC_ONLY" if all(c["status"]=="PASS" for c in report["cases"].values()) else "BASIS_TEST_FAIL"
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(report["status"])
    return 0 if report["status"].startswith("BASIS_TEST_PASS") else 1

if __name__=="__main__":
    raise SystemExit(main())
