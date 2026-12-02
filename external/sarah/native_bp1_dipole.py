#!/usr/bin/env python3
"""Run BP1 using the existing BP2/BP5 dipole-trace executable; no new model build."""
import argparse
import json
import re
import subprocess
from pathlib import Path
import numpy as np
from native_input_gate import REF, sections, numeric, replace_entries, matrix_lines, matrices, read_matrix, sha
from native_spectrum_gate import scalar

NAME="BP1_max_mueg"
CONTROL="BP2_max_htaumu"
LIMIT=1.5e-13
ARCHIVE_EXACT_1L=1.4874644805e-13
ARCHIVE_PRODUCTION=1.4871253e-13
def values(b):
    return b["quartics"]+[b["m22"],b["ms2"],b["mu"],b["tb"]]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control",type=Path,required=True,help="successful BP2 dipoletrace directory")
    p.add_argument("--exe",type=Path,required=True,help="existing identity IR-fixed dipoletrace binary")
    p.add_argument("--output",type=Path,required=True,help="new parent directory")
    a=p.parse_args()
    control=a.control.resolve()
    exe=a.exe.resolve()
    if not exe.is_file():
        raise FileNotFoundError(exe)
    inp0=control/"input.in"
    if "Finished!" not in (control/"run.log").read_text() or "ZEERG_DIPOLE_TOTAL" not in (control/"run.log").read_text():
        raise ValueError("control does not contain successful dipole trace")
    sec=sections(inp0.read_text())
    b0=REF["benchmarks"][CONTROL]
    b=REF["benchmarks"][NAME]
    if str(b["cand"])!="801":
        raise ValueError("wrong archived BP1")
    original=numeric(sec["MINPAR"],1)
    if set(original)!={(i,) for i in range(1,16)} or any(original[i,]!=v for i,v in enumerate(values(b0),1)):
        raise ValueError("control MINPAR is not exact BP2")
    for k,m in matrices(b0).items():
        if not np.array_equal(np.asarray(read_matrix(sec,k+"IN")),np.asarray(m)):
            raise ValueError(f"control {k} differs from exact BP2")
    flags=numeric(sec["SPHENOINPUT"],1)
    for k,v in {11:0,13:0,19:0,55:1,57:1,66:0,510:1,520:0}.items():
        if flags.get((k,))!=v:
            raise ValueError(f"unexpected control switch {k}")
    if numeric(sec["MODSEL"],1).get((5,))!=2:
        raise ValueError("complex input mode is not enabled")
    changed=dict(sec)
    changed["MINPAR"]=replace_entries(sec["MINPAR"],dict(enumerate(values(b),1)))
    mats=matrices(b)
    for k,m in mats.items():
        changed[k+"IN"]=matrix_lines(k+"IN",m)
        changed["IM"+k+"IN"]=matrix_lines("IM"+k+"IN",m,True)
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    case=out/NAME;case.mkdir()
    inp=case/"input.in";spc=case/"output.spc"
    inp.write_text("\n".join(l for lines in changed.values() for l in lines)+"\n")
    rec={"status":"DIAGNOSTIC_PENDING","benchmark":NAME,"candidate":str(b["cand"]),
         "reference_source_commit":REF["source_commit"],"reference_source_blob":REF["source_blob"],
         "binary_sha256":sha(exe),"control_card_sha256":sha(inp0),"input_sha256":sha(inp),
         "changed_blocks":[k for k in changed if changed[k]!=sec[k]],
         "archived_exact_1loop_BR_muegamma":ARCHIVE_EXACT_1L,
         "archived_production_BR_muegamma":ARCHIVE_PRODUCTION,"adopted_limit":LIMIT,
         "archived_worst_phase_fractional_amplitude_headroom":float(np.sqrt(LIMIT/ARCHIVE_EXACT_1L)-1)}
    try:
        run=subprocess.run([str(exe),str(inp),str(spc)],cwd=case,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=300)
        (case/"run.log").write_text(run.stdout)
        rec["exit_code"]=run.returncode
        if run.returncode or not spc.is_file() or "Finished!" not in run.stdout:
            raise RuntimeError("native run failed")
        s=sections(spc.read_text())
        rec["spectrum_sha256"]=sha(spc)
        if any(re.match(r"\s*4\s",l) for l in s.get("SPINFO",[])+s.get("SPHENOINFO",[])):
            raise RuntimeError("SPINFO error")
        rec["relative_input_errors"]={}
        for k,m in mats.items():
            ref=np.asarray(m);actual=np.asarray(read_matrix(s,k))
            err=float(np.max(abs(actual-ref))/max(np.max(abs(ref)),1e-30))
            rec["relative_input_errors"][k]=err
            if err>1e-6 or np.max(abs(actual.imag-ref.imag))>1e-10:
                raise RuntimeError(f"input propagation mismatch {k}")
        mass=scalar("\n".join(s["MASS"]))
        rec["native_masses_GeV"]={str(k):mass[k] for k in (25,35,36,37,9000037)}
        U=np.asarray(read_matrix(s,"UVMIX"))
        rec["loop_UV_unitarity_residual"]=float(np.max(abs(U@U.conj().T-np.eye(3))))
        if rec["loop_UV_unitarity_residual"]>1e-6:
            raise RuntimeError("nonunitary pole neutrino rotation")
        messages=(case/"Messages.out").read_text()
        rec["messages"]=messages.splitlines()
        rec["IR_warnings"]=messages.count("Infrared singularity")
        rec["C0check_warnings"]=messages.count("Numerical problem in C0check")
        if rec["IR_warnings"] or rec["C0check_warnings"]:
            raise RuntimeError("IR warnings reappeared")
        total=re.findall(r"ZEERG_DIPOLE_TOTAL\s+(\d+)\s+(\d+)",run.stdout)
        if sorted(total)!=[("2","1"),("3","1"),("3","2")]:
            raise RuntimeError("missing or duplicate dipole trace")
        for i,j in total:
            for field in ("MFe","MFv","Mhh","MAh","MHm","cplcFeFehhR","cplcFeFeAhR","cplFvFecHmL","cplFvFecHmR"):
                if not re.search(rf"ZEERG_DIPOLE_ARG\s+{field}\s+{i}\s+{j}\s",run.stdout):
                    raise RuntimeError(f"missing trace {field} {i} {j}")
        rec["native_BR_muegamma"]=numeric(s["FLAVORKITLFV"],1)[(701,)]
        rec["native_BR_over_limit_diagnostic"]=rec["native_BR_muegamma"]/LIMIT
        rec["status"]="BP1_TRACE_READY_NOT_PHYSICS_ACCEPTED"
    except Exception as e:
        rec.update(status="BP1_TRACE_FAILED",error=str(e))
    (out/"report.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(json.dumps(rec,indent=2))
    return 0 if rec["status"]=="BP1_TRACE_READY_NOT_PHYSICS_ACCEPTED" else 1

if __name__=="__main__":
    raise SystemExit(main())
