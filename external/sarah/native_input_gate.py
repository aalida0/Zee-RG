#!/usr/bin/env python3
"""Fixed-input ZeeRG native I/O gate. No oscillation fit or LFV acceptance."""
import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = json.loads((ROOT / "benchmark_tree_reference.json").read_text())
NAMES = ("BP2_max_htaumu", "BP5_baseline_median")
STEMS = ("FZEE", "YE2W")
KEYS = {(i,j) for i in range(1,4) for j in range(1,4)}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def sections(s):
    out = {}
    current = None
    for line in s.splitlines():
        m = re.match(r"\s*BLOCK\s+(\w+)", line, re.I)
        if m:
            current = m[1].upper()
            if current in out:
                raise ValueError(f"duplicate block {current}")
            out[current] = [line]
        elif re.match(r"\s*DECAY\b", line, re.I):
            current = None
        elif current is not None:
            out[current].append(line)
    return out

def format_value(value):
    # Fortran list-directed INTEGER reads reject decimal/exponent tokens.
    return str(value) if type(value) is int else f"{value:.17e}"

def replace_entries(lines, entries):
    found = set()
    out = [lines[0]]
    for line in lines[1:]:
        data = line.split("#",1)[0].split()
        if data and data[0].isdigit() and int(data[0]) in entries:
            k = int(data[0])
            if k in found:
                raise ValueError(f"duplicate entry {k}")
            found.add(k)
            out.append(f" {k} {format_value(entries[k])} # ZeeRG diagnostic")
        else:
            out.append(line)
    for k in sorted(entries.keys()-found):
        out.append(f" {k} {format_value(entries[k])} # ZeeRG diagnostic")
    return out

def matrix_lines(stem, a, imaginary=False):
    return [f"Block {stem} # exact complex input"] + [
        f" {i+1} {j+1} {(a[i][j].imag if imaginary else a[i][j].real):.17e} # input"
        for i in range(3) for j in range(3)]

def matrices(b):
    return {"FZEE": [[complex(z) for z in row] for row in b["Fzee_2f"]],
            "YE2W": [[complex(*z) for z in row] for row in b["Ye2W_candidate_re_im"]]}

def card(template, b, mats):
    sec = sections(template)
    sec["MODSEL"] = replace_entries(sec["MODSEL"], {1:0,5:2})
    vals = b["quartics"] + [b["m22"], b["ms2"], b["mu"], b["tb"]]
    sec["MINPAR"] = replace_entries(sec["MINPAR"], dict(enumerate(vals,1)))
    # Initial tree/matching and propagation diagnostic, no phenomenology.
    sec["SPHENOINPUT"] = replace_entries(sec["SPHENOINPUT"],
        {11:0,13:0,19:0,55:0,57:0,66:0,510:1,520:0})
    for name,a in mats.items():
        sec[name+"IN"] = matrix_lines(name+"IN", a)
        sec["IM"+name+"IN"] = matrix_lines("IM"+name+"IN", a, True)
    # Keep real and imaginary inputs adjacent; MODSEL precedes both.
    for stem in STEMS:
        real, imag = sec.pop(stem+"IN"), sec.pop("IM"+stem+"IN")
        sec[stem+"IN"], sec["IM"+stem+"IN"] = real, imag
    return "\n".join(line for lines in sec.values() for line in lines)+"\n"

def numeric(lines, n):
    out = {}
    for line in lines[1:]:
        fields = line.split("#",1)[0].split()
        if len(fields) != n+1:
            continue
        key = tuple(map(int,fields[:-1]))
        value = float(fields[-1].replace("D","E").replace("d","e"))
        if key in out or not math.isfinite(value):
            raise ValueError(f"invalid or duplicate numeric row {line}")
        out[key] = value
    return out

def read_matrix(sec, stem):
    r = numeric(sec[stem],2)
    if set(r)!=KEYS:
        raise ValueError(f"incomplete {stem}")
    im = numeric(sec["IM"+stem],2) if "IM"+stem in sec else {}
    if set(im)-KEYS:
        raise ValueError(f"invalid IM{stem} indices")
    # SLHA may suppress zero imaginary entries; nonzero expected entries
    # are still checked, and the independent imaginary probes must pass.
    return [[complex(r[i,j],im.get((i,j),0.0)) for j in range(1,4)] for i in range(1,4)]

def distance(a,b):
    return max(abs(a[i][j]-b[i][j]) for i in range(3) for j in range(3))

def norm(a):
    return max(abs(z) for row in a for z in row)

def serial(a):
    return [[[z.real,z.imag] for z in row] for row in a]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template",type=Path,required=True)
    ap.add_argument("--exe",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    exe=args.exe.resolve()
    template=args.template.read_text()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report={"status":"NATIVE_INPUT_GATE_PENDING","binary_sha256":sha(exe),
        "template_sha256":sha(args.template),"cases":{}}
    for name in NAMES:
        b=REF["benchmarks"][name]
        variants={"baseline":matrices(b)}
        if name==NAMES[0]:
            f=matrices(b)
            f["FZEE"][0][2]+=1e-6j
            f["FZEE"][2][0]-=1e-6j
            variants["imag_f_probe"]=f
            y=matrices(b)
            y["YE2W"][1][1]+=1e-5j
            variants["imag_ye2_probe"]=y
        for tag,mats in variants.items():
            case=out/(name+"_"+tag)
            case.mkdir()
            inp=case/"input.in"
            spc=case/"output.spc"
            inp.write_text(card(template,b,mats))
            rec={"input_sha256":sha(inp)}
            report["cases"][case.name]=rec
            try:
                run=subprocess.run([str(exe),str(inp),str(spc)],cwd=case,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=240)
                (case/"run.log").write_text(run.stdout)
                rec["exit_code"]=run.returncode
                if run.returncode or not spc.is_file():
                    raise RuntimeError("native run failed or no spectrum")
                rec["spectrum_sha256"]=sha(spc)
                sec=sections(spc.read_text())
                info=sec.get("SPINFO",[])+sec.get("SPHENOINFO",[])
                rec["info"]=info
                if any(re.match(r"\s*4\s",line) for line in info):
                    raise RuntimeError("native SPINFO/SPHENOINFO error")
                actual={k:read_matrix(sec,k) for k in STEMS}
                rec["matrices"]={k:serial(a) for k,a in actual.items()}
                rec["relative_errors"]={k:distance(actual[k],mats[k])/max(norm(mats[k]),1e-15) for k in STEMS}
                rec["antisymmetry"]=max(abs(actual["FZEE"][i][j]+actual["FZEE"][j][i]) for i in range(3) for j in range(3))
                rec["pass"]=max(rec["relative_errors"].values())<=5e-4 and rec["antisymmetry"]<=5e-9
                # Check the actual imaginary input at each entry, not just
                # the global matrix norm (small phases can otherwise be lost).
                rec["imaginary_max_errors"]={k:max(abs(actual[k][i][j].imag-mats[k][i][j].imag) for i in range(3) for j in range(3)) for k in STEMS}
                rec["pass"] = rec["pass"] and all(
                    rec["imaginary_max_errors"][k] <= max(1e-12,5e-4*max(abs(z.imag) for row in mats[k] for z in row))
                    for k in STEMS)
                if tag != "baseline":
                    baseline = report["cases"][name+"_baseline"]
                    if not baseline.get("pass",False):
                        rec["pass"]=False
                        rec["probe_status"]="BASELINE_FAILED"
                    else:
                        k,i,j,delta = ("FZEE",0,2,1e-6) if tag=="imag_f_probe" else ("YE2W",1,1,1e-5)
                        observed=actual[k][i][j].imag-baseline["matrices"][k][i][j][1]
                        rec["probe_delta_expected"]=delta
                        rec["probe_delta_observed"]=observed
                        rec["pass"]=rec["pass"] and abs(observed-delta)<=0.01*delta
                # Preserve native scales, masses, rotations and scalar couplings for next gate.
                for k in ("MASS","HMIX","ZEERG","YE","IMYE","YU","YD","YU2","YD2","SCALARMIX","PSEUDOSCALARMIX","CHARGEMIX","UVMIX"):
                    if k in sec:
                        rec[k]="\n".join(sec[k])
            except Exception as e:
                rec.update({"pass":False,"error":str(e)})
                log=case/"run.log"
                if log.exists():
                    rec["log_tail"]=log.read_text(errors="replace").splitlines()[-25:]
            print(case.name,rec.get("relative_errors"),"PASS" if rec["pass"] else "FAIL",rec.get("error",""),flush=True)
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    report["status"]="NATIVE_INPUT_GATE_PASS" if all(c["pass"] for c in report["cases"].values()) else "NATIVE_INPUT_GATE_FAIL"
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["status"])
    return 0 if report["status"].endswith("_PASS") else 1

if __name__=="__main__":
    raise SystemExit(main())
