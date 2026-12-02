#!/usr/bin/env python3
"""Diagnostic analytic zero-mass limit for selected C0 mass-weighted terms."""
import argparse
import hashlib
import json
import re
from pathlib import Path

SITES={
    "FlavorKit_LFV_ZeeRG.f90":(
        "02210346cd157352302ce74c9059280f1ea1794a9c495206330e6c49c5c3dc12",
        [8296,8350,17593,17647,27053,27107,27702,27756,43873,43927,44522,44576,45171,45225,45767,45821]),
    "FlavorKit_QFV_ZeeRG.f90":(
        "aa9a62fc205d5d90be9d901eb2bb0b8479768e9b02a7697e04ba1725d8e4e149",
        [8945,8999,11826]),
}
def sha(b):
    return hashlib.sha256(b).hexdigest()

def patch(data, expected_hash, sites):
    if sha(data)!=expected_hash:
        raise ValueError("unrecognized original source")
    lines=data.decode().splitlines(keepends=True)
    for n in sites:
        line=lines[n-1]
        m=re.fullmatch(r"\s*int3=C0check\((mF12|mF22), (mF12|mF22), (mS12|mV12)\)\s*",line)
        if not m or m[1]==m[2]:
            raise ValueError(f"unexpected C0 call at {n}")
        before="".join(lines[n-20:n-1])
        if not all(re.search(rf"(?m)^{x}\s*=\s*{y}\(",before) for x,y in (("mF1","MFv"),("mF2","MFv"),("mF12","MFv2"),("mF22","MFv2"))):
            raise ValueError(f"not two neutrino propagators at {n}")
        after="".join(lines[n:n+22])
        uses=re.findall(r"\bint3\b",after)
        weighted=re.findall(r"\bint3\*mF1\*mF2\b",after)
        if len(uses)!=4 or len(weighted)!=4:
            raise ValueError(f"unexpected int3 usage at {n}")
        # int3 is only a placeholder here, never a value assigned to bare C0.
        # m_a m_b C0(m_a²,m_b²,M²) -> 0 as both masses -> 0, M²>0.
        lines[n-1]=(
            "  ! ZEERG: analytic limit of mass-weighted C0, not bare C0\n"
            f"  If ((mF1.eq.0._dp).and.(mF2.eq.0._dp).and.({m[3]}.gt.0._dp)) Then\n"
            "    int3=0._dp\n"
            "  Else\n"+line+
            "  End If\n")
    return "".join(lines).encode()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    root=a.model_dir/"Observables"
    changes={}
    report={"status":"DRY_RUN_ONLY","sites":{}}
    for name,(expected,sites) in SITES.items():
        path=root/name
        changes[path]=patch(path.read_bytes(),expected,sites)
        report["sites"][name]={"n":len(sites),"original_sha256":expected,"patched_sha256":sha(changes[path]),"original_lines":sites}
    if a.apply:
        for path,data in changes.items():
            path.write_bytes(data)
        report["status"]="ANALYTIC_WEIGHTED_C0_LIMIT_PATCH_APPLIED"
        (a.model_dir/"zeerg_weighted_c0_patch.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
