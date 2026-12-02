#!/usr/bin/env python3
"""Compare native Majorana matrix with HG finite kernel, without refitting.
Only diagnostics until generated Fortran Takagi convention/source inputs are verified."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from native_input_gate import NAMES, REF, sections, read_matrix, sha
from native_spectrum_gate import scalar
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from zee.neutrino import loop_kernel, oscillation_observables

def realblock(s,key):
    return scalar("\n".join(s[key]))

def cmat(s,key):
    return np.asarray(read_matrix(s,key))

def ser(a):
    return np.stack((a.real,a.imag),axis=-1).tolist()

def obs(m):
    o=oscillation_observables(m)
    return {k: (v.tolist() if isinstance(v,np.ndarray) else float(v)) for k,v in o.items() if k!="U"}

def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-100))

def analytic(s):
    v=realblock(s,"HMIX")[11]
    l=realblock(s,"ZEERG")
    F=cmat(s,"FZEE")
    D=cmat(s,"YE2W")
    y=cmat(s,"YE")
    ml=np.diag(y).real*v/np.sqrt(2)
    if np.max(np.abs(y-np.diag(np.diag(y))))>1e-10 or np.max(np.abs(np.diag(y).imag))>1e-10 or np.min(ml)<=0:
        raise ValueError("non-diagonal or non-real positive charged-lepton input; need explicit basis rotations")
    if np.max(np.abs(F+F.T))>1e-12:
        raise ValueError("F is not antisymmetric")
    # Use tree internal masses at the output running parameters, not scalar pole masses.
    cp=np.array([[l[22]+.5*l[3]*v*v,-l[25]*v/np.sqrt(2)],
        [-l[25]*v/np.sqrt(2),l[24]+.5*l[8]*v*v]])
    m1,m2=np.sqrt(np.linalg.eigvalsh(cp))
    s2=np.sqrt(2)*v*l[25]/(m2*m2-m1*m1)
    w=np.array([s2/(32*np.pi**2)*m*loop_kernel(m1,m2,m) for m in ml])
    a=(F*w[None,:])@D
    return a+a.T,{"v":v,"internal_lepton_masses_GeV":ml.tolist(),"internal_charged_scalar_masses_GeV":[float(m1),float(m2)],"sin2phi":float(s2),"F":ser(F),"D_HG":ser(D)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-gate",type=Path,required=True)
    p.add_argument("--spectrum-gate",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    ti=json.loads((a.input_gate/"report.json").read_text())
    lo=json.loads((a.spectrum_gate/"report.json").read_text())
    if ti["status"]!="NATIVE_INPUT_GATE_PASS" or lo["input_gate_sha256"]!=sha(a.input_gate/"report.json"):
        raise ValueError("input provenance mismatch")
    if a.output.exists():
        raise FileExistsError(a.output)
    result={"status":"NEUTRINO_MATRIX_DIAGNOSTIC_SOURCE_CONVENTION_PENDING","cases":{}}
    for name in NAMES:
        tp=a.input_gate/(name+"_baseline")/"output.spc"
        lp=a.spectrum_gate/name/"output.spc"
        if sha(tp)!=ti["cases"][name+"_baseline"]["spectrum_sha256"] or sha(lp)!=lo["loop"][name]["spectrum_sha256"]:
            raise ValueError("spectrum provenance mismatch")
        t=sections(tp.read_text()); s=sections(lp.read_text())
        m=realblock(s,"MASS")
        masses=np.array([m[k] for k in (12,14,16)])
        U=cmat(s,"UVMIX")
        if np.max(np.abs(U@U.conj().T-np.eye(3)))>1e-6:
            raise ValueError("native UV not unitary")
        # Convention to be checked against generated Fortran:
        # VL = UV vL, M = UV^T diag(m_signed) UV.
        native=U.T@np.diag(masses)@U
        rec={"native_signed_masses_eV":(masses*1e9).tolist(),
             "native_matrix_eV":ser(native*1e9),
             "native_oscillation_diagnostic":obs(native),"comparisons":{}}
        for label,blocks in (("tree_run_inputs",t),("loop_run_inputs",s)):
            pred,meta=analytic(blocks)
            # Do not silently optimize a phase or pick the best convention.
            # Report both global signs and conjugation as distinct diagnostics.
            rec["comparisons"][label]={"inputs":meta,"analytic_matrix_eV":ser(pred*1e9),
                "analytic_observables":obs(pred),
                "relative_residual_direct":rel(native,pred),
                "relative_residual_global_minus":rel(native,-pred),
                "relative_residual_conjugate":rel(native,pred.conj()),
                "relative_residual_minus_conjugate":rel(native,-pred.conj()),
                "relative_mass_residual":rel(np.sort(abs(masses)),np.linalg.svd(pred,compute_uv=False)[::-1])}
        for key in ("UELMIX","UERMIX"):
            if key in s:
                R=cmat(s,key)
                rec[key]={"matrix":ser(R),"unitarity":float(np.max(np.abs(R@R.conj().T-np.eye(3)))),
                    "offdiagonal":float(np.max(np.abs(R-np.diag(np.diag(R)))))}
        result["cases"][name]=rec
        print(name,json.dumps({k:{kk:vv for kk,vv in v.items() if kk.startswith("relative_")} for k,v in rec["comparisons"].items()}),flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result["status"])

if __name__=="__main__":
    main()
