#!/usr/bin/env python3
"""Version-locked, diagnostic-only patches for the supplied SARAH 4.15.4 output.
Apply to a COPY of the SPheno tree; not a production physics implementation."""
import argparse
import hashlib
import json
import re
from pathlib import Path

HASHES = {
    "TreeLevelMasses_ZeeRG.f90": "f8f9ba5e58b187d235a0ec7d28e8d1522d6e322b46fa9a7f26878bd1290b29f0",
    "Observables/LowEnergy_ZeeRG.f90": "c92bf5326e2530aac8bd6e6f140728b0d8dea3d9435074587a8a9e9fdb4d7f37",
    "Observables/FlavorKit_Observables_ZeeRG.f90": "a67e671a157421eda888a68bf181b6ed510b12b25d3870c80c064c1ac4829ad5",
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def once(s, old, new, n=1):
    if s.count(old)!=n:
        raise ValueError(f"expected {n} matches for {old!r}, got {s.count(old)}")
    return s.replace(old,new)

def tree(s,basis):
    # Both functions contain exactly zero tree Majorana matrices, verified
    # again here. Do not patch the distinct one-loop diagonalisation.
    for name in ("CalculateMFv","CalculateMFvEffPot"):
        pattern=rf"(?im)^Subroutine {name}\(UV,MFv,kont\)[^\n]*\n[\s\S]*?^End Subroutine {name}\b[^\n]*"
        found=list(re.finditer(pattern,s))
        if len(found)!=1:
            raise ValueError(f"unexpected {name} layout")
        m=found[0]
        body=m.group()
        zero=re.findall(r"(?im)^\s*mat\((\d),(\d)\)\s*=\s*0\._dp\s*$",body)
        if set(zero)!={("1","1"),("1","2"),("1","3"),("2","2"),("2","3"),("3","3")}:
            raise ValueError(f"{name} not an exactly zero tree matrix")
        if basis=="identity":
            rot="UV(1,1)=1._dp\nUV(2,2)=1._dp\nUV(3,3)=1._dp"
        else:
            rot=("UV(1,1)=1._dp/sqrt(2._dp)\nUV(1,2)=1._dp/sqrt(2._dp)\n"
                 "UV(2,1)=-1._dp/sqrt(2._dp)\nUV(2,2)=1._dp/sqrt(2._dp)\nUV(3,3)=1._dp")
        new=f"""Subroutine {name}(UV,MFv,kont)
Integer, Intent(inout) :: kont
Real(dp), Intent(out) :: MFv(3)
Complex(dp), Intent(out) :: UV(3,3)
! ZEERG diagnostic: exactly massless tree neutrinos, a unitary basis.
MFv=0._dp
UV=0._dp
{rot}
End Subroutine {name}"""
        s=s[:m.start()]+new+s[m.end():]
    return s

def low(s,keep_veto):
    if not keep_veto:
        # Remove only the two nested tree-coefficient IF guards surrounding
        # each of the seven full QFV loop calls, retaining all original
        # arguments and loop bounds. The SM-only calls are not modified.
        names=[]
        pattern=(r"(?im)^If \(\(Abs\(TSO[^\n]*\n"
                 r"(?:(?!^Call |^End do\b)[\s\S])*?"
                 r"(^Call Calculate(\w+)\(gt1,gt2,gt3,gt4,\.False\.,[^\n]*\n"
                 r"(?:^&[^\n]*\n)+)"
                 r"\s*End if\s*\n\s*End if\s*\n")
        def ungate(m):
            names.append(m.group(2).lower())
            return "! ZEERG diagnostic: no tree veto on loop contributions\n"+m.group(1)
        s=re.sub(pattern,ungate,s)
        expected={"box2d2l","pengs2d2l","pengv2d2l","box2d2nu","pengs2d2nu","pengv2d2nu","box4d"}
        if len(names)!=7 or set(names)!=expected:
            raise ValueError(f"unexpected veto matches {names}")
    # Log actual local UV before both QFV and LFV coupling construction.
    anchor="Call AllCouplings("
    s=once(s,anchor,"Write(*,*) 'ZEERG_AUDIT UV ',UV\n"+anchor,2)
    # Complex coefficient arrays in native FlavorKit conventions. Dump all
    # components for the mu->e quark and four-lepton operators separately.
    # Log before the observable wrapper, not after a BR-only conversion.
    lines=["Write(*,*) 'ZEERG_AUDIT VEV ',v1,v2",
           "Write(*,*) 'ZEERG_AUDIT MFe ',MFe",
           "Write(*,*) 'ZEERG_AUDIT Mhh ',Mhh",
           "Write(*,*) 'ZEERG_AUDIT MAh ',MAh",
           "Write(*,*) 'ZEERG_AUDIT MHm ',MHm",
           "Write(*,*) 'ZEERG_AUDIT ZH ',ZH",
           "Write(*,*) 'ZEERG_AUDIT ZP ',ZP",
           "Write(*,*) 'ZEERG_AUDIT Alpha ',Alpha,Alpha_MZ",
           "Write(*,*) 'ZEERG_AUDIT K1L21 ',K1L(2,1)",
           "Write(*,*) 'ZEERG_AUDIT K1R21 ',K1R(2,1)"]
    for i,j in ((2,1),(3,1),(3,2)):
        for k in ("K2L","K2R"):
            lines.append(f"Write(*,*) 'ZEERG_AUDIT {k}{i}{j} ',{k}({i},{j})")
    for stem in ("Olldd","Olluu","O4l"):
        for chir in ("SLL","SRR","SLR","SRL","VLL","VRR","VLR","VRL","TLL","TRR"):
            for prefix in ("","BO","PSO","PVO","TSO","TVO"):
                name=stem+chir if not prefix else prefix+stem[1:]+chir
                # These names are checked against generated declaration text.
                if not re.search(rf"(?im)^\s*{name}\s*=",s):
                    raise ValueError(f"operator not initialized: {name}")
                lines.append(f"Write(*,*) 'ZEERG_AUDIT {name}2111 ',{name}(2,1,1,1)")
    anchor="Call Calculate_LLpGamma(K2L,K2R,muEgamma,tauEgamma,tauMuGamma)"
    s=once(s,anchor,"\n".join(lines)+"\n"+anchor)
    return s

def higgs(s):
    s=once(s,"hLoc = MaxLoc(Abs(ZH(2,:)),1)",
           "hLoc = MaxLoc(Abs(ZH(:,1)),1)")
    s=once(s,"(1-(mf_l(gt1)+mf_l(gt2)/mh)**2)*&",
           "(1-((mf_l(gt1)+mf_l(gt2))/mh)**2)*&")
    s=once(s,"(1-(mf_l(gt1)-mf_l(gt2)/mh)**2)",
           "(1-((mf_l(gt1)-mf_l(gt2))/mh)**2)")
    s=once(s,"width = oo16pi/mh * sqrt(kinfactor) * (width1+width2)",
           "width = oo16pi/mh * sqrt(kinfactor) * (width1+width2)\n"
           "Write(*,*) 'ZEERG_AUDIT HIGGS ',hLoc,mh,gt1,gt2,width,gamh")
    return s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--basis",choices=("identity","rotated"),default="identity")
    p.add_argument("--keep-qfv-veto",action="store_true")
    p.add_argument("--apply",action="store_true",help="otherwise dry run only")
    a=p.parse_args()
    root=a.model_dir.resolve()
    data={name:(root/name).read_bytes() for name in HASHES}
    for name,b in data.items():
        if sha(b)!=HASHES[name]:
            raise ValueError(f"source hash mismatch: {name}; use untouched audited copy")
    changed={}
    for name,b in data.items():
        s=b.decode()
        if name.startswith("Tree"): s=tree(s,a.basis)
        elif "LowEnergy" in name: s=low(s,a.keep_qfv_veto)
        else: s=higgs(s)
        changed[name]=s.encode()
    report={"status":"DIAGNOSTIC_PATCH_APPLIED" if a.apply else "DRY_RUN_ONLY",
            "basis":a.basis,"keep_qfv_veto":a.keep_qfv_veto,
            "source_sha256":HASHES,"patched_sha256":{k:sha(v) for k,v in changed.items()}}
    if a.apply:
        for name,b in changed.items():
            (root/name).write_bytes(b)
        (root/"zeerg_diagnostic_patch.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
