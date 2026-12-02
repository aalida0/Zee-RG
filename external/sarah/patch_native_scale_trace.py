#!/usr/bin/env python3
"""Diagnostic fixed-input loop-log scale response. Not a UV-pole or RG certificate."""
import argparse
import hashlib
import json
import re
from pathlib import Path

def sha(b):
    return hashlib.sha256(b).hexdigest()

def once(s,old,new):
    if s.count(old)!=1:
        raise ValueError(f"unexpected anchor count: {old}")
    return s.replace(old,new)

PAT=r"(?m)^Call Calculate(\w+)\(([^\n]*\.False\.[^\n]*)\n(?:^&[^\n]*\n)*"
OUT=r"\b(\w+)\((gt1,gt2(?:,gt3)?(?:,gt4)?)\)"

def instrument(s):
    first=" ! **** TreeS2L2d ****"
    last=" ! ***** Combine operators for 2L2d"
    if s.count(first)!=1 or s.count(last)!=1:
        raise ValueError("unexpected LFV block boundaries")
    start=s.index(first)
    end=s.index(last)
    b=s[start:end]
    hits=list(re.finditer(PAT,b))
    if len(hits)!=24 or len({m[1] for m in hits})!=24:
        raise ValueError("unexpected operator-call coverage")
    couplings=sorted(set(re.findall(r"\bcpl\w+\b",b)))
    setup=[
      "zeeScaleBase=GetRenormalizationScale()",
      "Call Get_Environment_Variable('ZEERG_SCALE_FACTOR',zeeScaleText,Status=zeeScaleStatus)",
      "If (zeeScaleStatus.ne.0) Error Stop 'Set ZEERG_SCALE_FACTOR'",
      "Read(zeeScaleText,*,iostat=zeeScaleStatus) zeeScaleFactor",
      "If (zeeScaleStatus.ne.0) Error Stop 'Invalid ZEERG_SCALE_FACTOR'",
      "If (zeeScaleFactor.ne.0.5_dp.and.zeeScaleFactor.ne.1._dp.and.zeeScaleFactor.ne.2._dp) &",
      "  Error Stop 'Use scale factors 0.5, 1, 2'",
      "zeeScaleDiscard=SetRenormalizationScale(zeeScaleBase*zeeScaleFactor**2)",
      "Write(*,*) 'ZEERG_SCALE_BEGIN ',zeeScaleBase,GetRenormalizationScale()",
    ]
    for name in ["v1","v2","g1","g2","g3","Ye","Ye2W","Fzee","Yu","Yu2","Yd","Yd2",
                 "MFe","MFv","MFu","MFd","Mhh","MAh","MHm","MVZ","MVWm","mf_l","mf_l2",
                 "ZH","ZA","ZP","UV","Alpha_MZ"]+couplings:
        setup.append(f"Write(*,*) 'ZEERG_SCALE_INPUT {name} ',{name}")
    def logs(m):
        outputs=re.findall(OUT,m.group())
        expected={"Gamma2l":4,"H2l":2,"LeptonEDMgminus2":2,"Z2l":4}.get(m[1],12)
        if len(outputs)!=expected:
            raise ValueError(f"unexpected outputs {m[1]}")
        return m.group()+"".join(
            f"Write(*,*) 'ZEERG_SCALE_COEF {op} ',{idx},{op}({idx})\n"
            for op,idx in outputs)
    modified=re.sub(PAT,logs,b)
    # Additional raw heavy-quark penguins only; never populate the original
    # operator arrays or pass these diagnostic outputs to the rate wrappers.
    extra=[]
    for routine,q,idx in (("PengS2L2u","c",2),("PengS2L2d","b",3),("PengS2L2u","t",3)):
        m=next(x for x in hits if x[1]==routine)
        call=m.group()
        outputs=re.findall(OUT,call)
        call=call.replace("(gt1,gt2,gt3,gt4,.False.,",f"(2,1,{idx},{idx},.False.,",1)
        n=0
        def redirect(x):
            nonlocal n
            n+=1
            return f"zeeScaleExtra({n})"
        call=re.sub(OUT,redirect,call)
        if n!=12:
            raise ValueError("heavy output count")
        extra.append(call.rstrip())
        for j,(op,_) in enumerate(outputs,1):
            extra.append(f"Write(*,*) 'ZEERG_SCALE_COEF HEAVY_{q}_{op} ',2,1,{idx},{idx},zeeScaleExtra({j})")
    finish=["Write(*,*) 'ZEERG_SCALE_END ',GetRenormalizationScale()",
            "zeeScaleDiscard=SetRenormalizationScale(zeeScaleBase)"]
    s=s[:start]+"\n".join(setup)+"\n"+modified+"\n".join(extra+finish)+"\n"+s[end:]
    anchor="Real(dp) ::Qin,vev2,sinw2, mzsave, scalein, scale_save, gSM(11),Qinsave, maxdiff =0._dp"
    return once(s,anchor,anchor+"\nReal(dp) :: zeeScaleBase,zeeScaleFactor,zeeScaleDiscard\n"
        "Integer :: zeeScaleStatus\nCharacter(len=64) :: zeeScaleText\nComplex(dp) :: zeeScaleExtra(12)\n")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    root=a.model_dir.resolve()
    name="Observables/LowEnergy_ZeeRG.f90"
    receipt=json.loads((root/"zeerg_diagnostic_patch.json").read_text())
    if receipt["status"]!="DIAGNOSTIC_PATCH_APPLIED" or receipt["basis"]!="identity" or receipt["keep_qfv_veto"]:
        raise ValueError("use the identity-basis QFV-fixed copy")
    path=root/name
    raw=path.read_bytes()
    if sha(raw)!=receipt["patched_sha256"][name]:
        raise ValueError("unexpected LowEnergy source hash")
    # Require the known corrected integral implementation and weighted-C0 patches.
    expected={"src/LoopFunctions.f90":"8142a813fcc00283d1de2865266be04ff1de25c09422b24b04d57523a6595a24",
     "ZeeRG/Observables/FlavorKit_LFV_ZeeRG.f90":"b14d09073d6647cffdbed48fd0bb2b004d6d53ceb79b1cb6dcdcccf24d8b80d0",
     "ZeeRG/Observables/FlavorKit_QFV_ZeeRG.f90":"5cf9ea3b368724b1884875516a86c18dc9af33a57fadc6bce9b1090ac4303bb5"}
    for k,v in expected.items():
        if sha((root.parent/k).read_bytes())!=v:
            raise ValueError(f"unexpected source hash {k}")
    new=instrument(raw.decode()).encode()
    report={"status":"SCALE_TRACE_APPLIED" if a.apply else "DRY_RUN_ONLY","source_sha256":sha(raw),"patched_sha256":sha(new),
            "verified_sources":expected,"full_model_calls":24,"extra_heavy_scalar_calls":3}
    if a.apply:
        path.write_bytes(new)
        (root/"zeerg_scale_trace.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
