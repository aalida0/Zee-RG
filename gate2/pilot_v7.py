"""Bounded V7 pilot; outputs are diagnostic until numerical controls are frozen.

Commands: prepare, submit, select, validate, summarize. Run in an immutable checkout
with the modern2026 NuFIT/HiggsTools inputs. No historical reference is silently used.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "gate1"), str(ROOT / "gate2")]
os.environ.setdefault("ZEE_INPUTS", "modern2026")
from scan_order import ordering as scan_ordering, check_order
from v7_policy import CENTRAL, NOMINAL, STRESS, TIERS, matching_assessment, screen_counts

CONFIG = dict(nprop=2000, store=60, chain_wall=7200, reference_nfev=250,
              max_starts=4, max_reference_polishes=9, baseline_bin_quota=15,
              supplementary_quota=30, candidate_cap=120, seed=2701,
              reference_vacuum_starts=80, validation_vacuum_starts=200,
              minimum_completion_fraction=.8, minimum_baseline_chains=3,
              minimum_target_chains=2, minimum_candidates=100,
              trilinear_probe_thresholds=[.01,.03,.1],
              gf_probe_threshold=1e-5,
              screen_offset=1.5, trilinear_threshold=dict(eps_loop=.03, eps_scatt=.1, dlam=.15),
              production_authorized=False)


if os.environ.get("BATCH") == "2":       # second batch: larger sample, new run directory
    CONFIG.update(candidate_cap=1000, baseline_bin_quota=150, supplementary_quota=400, minimum_candidates=800, seed=2702)
if os.environ.get("BATCH") == "3":       # third batch: more chains per start and tier (more stored points), larger validation sample
    CONFIG.update(candidate_cap=3000, baseline_bin_quota=500, supplementary_quota=2000, minimum_candidates=2000, seed=2703, chains_per_start=8)
if os.environ.get("BATCH") == "4":       # fourth batch: same chains as batch 3, much larger validated sample (use VAL_PER_JOB>=3)
    CONFIG.update(candidate_cap=9000, baseline_bin_quota=1500, supplementary_quota=6000, minimum_candidates=2000, seed=2703, chains_per_start=8)
if os.environ.get("BATCH") == "5":       # production design: long chains (ESS target), sparse storage, partial strata (weights matter)
    CONFIG.update(candidate_cap=5000, baseline_bin_quota=800, supplementary_quota=3000, minimum_candidates=2000, seed=2705,
                  chains_per_start=16, nprop=40000, wall=72000, store=200)
CONFIG.setdefault("chains_per_start", 1)
CONFIG.setdefault("nprop", 2000); CONFIG.setdefault("wall", 7200); CONFIG.setdefault("store", 60)


def dump(path, obj):
    import numpy as np
    def clean(x):
        if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)): return [clean(v) for v in x]
        if isinstance(x, (complex, np.complexfloating)): return [clean(x.real), clean(x.imag)]
        if isinstance(x, (float, np.floating)): return float(x) if math.isfinite(x) else None
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, np.bool_): return bool(x)
        return x
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(obj), indent=2, allow_nan=False))
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def commit():
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def require_inputs():
    from zee import hgmodel as H
    if not H.STAT_V2 or os.environ.get("ZEE_INPUTS") != "modern2026":
        raise RuntimeError("V7 requires modern2026 and the acceptance statistic")
    if os.environ.get("ZEE_NO_CONV") == "1" or os.environ.get("ZEE_HB_RATIO_MAX"):
        raise RuntimeError("Unexpected diagnostic acceptance override")
    H.LFV_FULL = True
    import hcoll
    hcoll._tools()  # Preserve the input preflight after prediction construction became dataset-independent.
    # Fail before the expensive reference search if this ordering's data are missing.
    if 'osc' not in H.ING: raise RuntimeError('NuFIT inputs required')
    order = scan_ordering()
    if order not in H._NF: H._NF[order] = H._nf.NuFit(order)
    return H


def prepare(run, workers):
    import numpy as np
    import accept as AC
    import ref_witness as RW
    from multiprocessing import Pool
    H = require_inputs()
    config_path = run / "pilot_config.json"
    if (run/"reference.json").exists():
        raise RuntimeError("Reference already exists: use a new run directory to change it")
    order = scan_ordering()
    dump(config_path, dict(CONFIG, commit=commit(), ordering=order))
    if order == "NO":
        old = load(ROOT/"results/v2/ref_polish.json")["all"]
        seeds = [load(ROOT/"results/v2/witness_gate_record.json")] + load(ROOT/"results/v2/pilot_starts.json")
    else:
        # Archived IO fits are seeds ONLY, not current feasible witnesses.
        old = []
        for source in ("refit_hw_cT_primary_IO.json","refit_hw_IO.json","refit_hw_ref_IO.json"):
            old.extend(load(ROOT/"results"/source)["all"][:3])
        seeds = []
        if os.environ.get("IO_SEEDS_FILE"):             # starts built by inversion (gate2/inverse_starts.py); replaces the archived IO seeds
            seeds = load(Path(os.environ["IO_SEEDS_FILE"]))
            print(f"IO: {len(seeds)} inversion seeds from {os.environ['IO_SEEDS_FILE']}", flush=True)
    seeds += [p for p in old if "x" in p and "eta" in p]
    # Historical IO fits used zero spectator quartics; try positive interior starts.
    if order == "IO":
        seeds = [dict(p,eta=[.3,p["eta"][1],p["eta"][2],.3,p["eta"][4],.5]) for p in seeds]
    RH = RW.RH
    if order == "IO" and os.environ.get("IO_MFLOOR"):
        # The archived IO seeds sit at M_33 ~ 170 GeV, inside the Drell-Yan exclusion; the polish fits chi2 only and does not see DY.
        # Floor both charged-scalar mass parameters (log10 GeV, default 525 GeV) so the polish cannot return to the excluded window. Applied only when IO_MFLOOR is set (off by default).
        floor = float(os.environ["IO_MFLOOR"])
        RH.LO[12] = RH.LO[13] = floor
        print(f"IO: charged-scalar mass parameters floored at 10^{floor:.2f} GeV", flush=True)
    os.environ["NFEV"] = str(CONFIG["reference_nfev"])
    jobs = []
    for i, p in enumerate((seeds if order == "IO" else old)[:CONFIG["max_reference_polishes"]]):
        if "x" not in p or "eta" not in p: continue
        eta = np.array(p["eta"])
        w = np.r_[eta[[1,2,4,0,3]], max(.02, eta[5])]
        jobs.append((i, np.clip(RH.tz(p["x"]), RH.LO, RH.HI), np.clip(w,-RH.EB,RH.EB)))
    t0 = time.time(); polished = []
    with Pool(workers) as pool:
        for n, res in enumerate(pool.imap_unordered(RW.run, jobs), 1):
            polished.append(res)
            print(f"[polish {n}/{len(jobs)}] {'#'*(20*n//len(jobs)):<20} {time.time()-t0:.0f}s", flush=True)
    tested = []
    seen = set()
    for p in seeds + polished:
        if "x" not in p or "eta" not in p: continue
        key = tuple(p["x"])+tuple(p["eta"])
        if key in seen: continue
        seen.add(key)
        try:
            # The reference search must not apply a delta-chi2 cut based on a stale reference.
            a = AC.accept(p["x"], p["eta"], float("inf"), collider=True,
                          n_vac=CONFIG["reference_vacuum_starts"], stop_early=True, ordering=order)
            r = dict(ordering=order, x=p["x"], eta=p["eta"], chi2=a["chi2"], status=a["status"],
                     cuts=a["cuts"], Lf=a.get("Lf"), obs=a.get("obs"),
                     vacuum=a.get("vacuum"), unresolved=a.get("unresolved"))
            if not math.isfinite(r["chi2"]): r["status"] = "UNRESOLVED"
        except Exception as exc:
            r = dict(ordering=order, x=p["x"], eta=p["eta"], status="UNRESOLVED", error=repr(exc))
        tested.append(r)
        ntot = len(seeds) + len(polished)
        print(f"[test {len(tested)}/{ntot}] {'#'*(20*len(tested)//max(ntot,1)):<20} {time.time()-t0:.0f}s", r.get("status"), r.get("chi2"), flush=True)
    feasible = sorted([p for p in tested if p["status"]=="PASS"], key=lambda p:p["chi2"])
    dump(run/"reference_candidates.json", dict(tested=tested, polishes=polished))
    if not feasible:
        raise RuntimeError("No feasible reference found; inspect reference_candidates.json")
    best = feasible[0]
    starts = [p for p in feasible if p["chi2"] <= best["chi2"]+10]
    # Spread scalar sectors by selecting farthest in log masses and mixing.
    selected = [starts.pop(0)]
    while starts and len(selected)<CONFIG["max_starts"]:
        def distance(p):
            return min(float(np.linalg.norm(np.asarray(p["x"])[11:19]-np.asarray(q["x"])[11:19]))
                       for q in selected)
        p = max(starts, key=distance)
        selected.append(p)
        starts = [q for q in starts if q is not p]
    dump(run/"reference.json", dict(status="FEASIBLE_REFERENCE", ordering=order, best=best,
         note="Upper bound on baseline minimum for included amplitudes; bounded multistart, not global certificate",
         commit=commit(), config_sha256=sha(config_path), inputs=H.provenance()))
    dump(run/"starts.json", selected)
    print("Feasible reference:", best["chi2"], "starts:", len(selected), flush=True)


def check_reference(run):
    ref = load(run/"reference.json")
    check_order(ref, scan_ordering())
    check_order(load(run/"pilot_config.json"), scan_ordering())
    if ref["status"]!="FEASIBLE_REFERENCE" or ref["commit"]!=commit():
        raise RuntimeError("Reference missing or from another checkout")
    if ref["config_sha256"]!=sha(run/"pilot_config.json"):
        raise RuntimeError("Pilot config changed")
    return ref


def write_submit(run, stage):
    # All working outputs go outside the read-only checkout.
    script = ROOT/"condor/pilot_v7_job.sh"
    if stage=="prepare":
        args = ["prepare"]; cpus = 9
    elif stage=="explore":
        check_reference(run)
        starts = load(run/"starts.json")
        args = []
        for i in range(len(starts)):
            for j,t in enumerate((-1.,)+TIERS):
                for r in range(CONFIG["chains_per_start"]):
                    args.append(f"chain {t} {CONFIG['seed']+100*i+j+10000*r} {i}")
        cpus = 1
    elif stage=="validate":
        check_reference(run)
        names = [p.name for p in sorted((run/"candidates").glob("cand_*.json"))]
        k = int(os.environ.get("VAL_PER_JOB", "1"))   # candidates per condor job (job count limit)
        args = ["validate "+",".join(names[i:i+k]) for i in range(0, len(names), k)]
        cpus = 1
    else: raise ValueError(stage)
    if not args: raise RuntimeError("No jobs")
    logdir = run/"logs"; logdir.mkdir(parents=True,exist_ok=True)
    path = run/(stage+".sub")
    lines = ["universe = vanilla", f"executable = {script}",
             f'environment = "V7_RUN={run} ORD={scan_ordering()} BATCH={os.environ.get("BATCH", "")} NPROP={CONFIG["nprop"]} WALL={CONFIG["wall"]} STORE={CONFIG["store"]}"',
             f"output = {logdir}/{stage}.$(Cluster).$(Process).out",
             f"error = {logdir}/{stage}.$(Cluster).$(Process).err",
             f"log = {logdir}/{stage}.log", "should_transfer_files = YES",
             "when_to_transfer_output = ON_EXIT", '+queue = "long"',
             f"request_cpus = {cpus}", "request_memory = 4GB", "request_disk = 2GB"]
    for a in args: lines += ["arguments = "+a, "queue"]
    path.write_text("\n".join(lines)+"\n")
    dump(run/(stage+"_jobs.json"), args)
    print(path, len(args), "jobs", flush=True)


def select(run):
    import numpy as np
    ref = check_reference(run)
    rng = np.random.default_rng(CONFIG["seed"])
    outdir = run/"candidates"
    if outdir.exists(): raise RuntimeError("Candidates already selected; preserve original sampling frame")
    frame, extra = {}, {}
    for p in sorted((run/"out").glob("camp_*.json")):
        d=load(p)
        check_order(d, scan_ordering())
        if d["manifest"].get("reference_sha256") != sha(run/"reference.json"): raise RuntimeError("Mixed reference hash")
        if d["cmin"] != ref["best"]["chi2"] or d["manifest"].get("commit") != commit():
            raise RuntimeError("Mixed pilot reference or checkout: "+str(p))
        for r in d["points"]:
            if r.get("status")!="PASS" or r.get("Lf_status") in ("integration","nonfinite"):
                continue
            key = tuple(r["x"])+tuple(r["eta"])
            if not math.isfinite(r["Lf"]): continue
            c = dict(ordering=scan_ordering(), x=r["x"], eta=r["eta"], screen=r["Lf"], src=p.name,
                     obs=r["obs"], dwell=r.get("dwell"), delta_mu_e=r.get("delta_mu_e"))
            (frame if d["logL"]<0 else extra).setdefault(key,c)
    chosen = []
    seen=set()
    counts = {}
    bins = {i:[] for i in range(len(TIERS)+1)}
    for k,c in frame.items():
        bins[int(np.searchsorted(TIERS,c["screen"],side="right"))].append((k,c))
    for i,points in bins.items():
        rng.shuffle(points)
        subset=points[:CONFIG["baseline_bin_quota"]]
        counts[str(i)]=dict(population=len(points),sample=len(subset))
        for k,c in subset:
            chosen.append(dict(c, frame_bin=str(i), sampling="baseline_archive", weight=len(points)/len(subset)))
            seen.add(k)
    # Supplement the baseline frame with tier probes, prioritising high LFV and distinct spectra.
    probes = [(k,c) for k,c in extra.items() if k not in seen]
    rng.shuffle(probes)
    probes.sort(key=lambda t: max(t[1]["obs"].get("mu_e_g",0)/1.5e-13,
                                  t[1]["obs"].get("tau_mu_g",0)/4.2e-8),reverse=True)
    for k,c in probes[:min(CONFIG["supplementary_quota"],CONFIG["candidate_cap"]-len(chosen))]:
        chosen.append(dict(c, frame_bin="supplement", sampling="targeted_probe"))
    if not chosen: raise RuntimeError("No candidates; inspect chain outputs")
    for i,c in enumerate(chosen): dump(outdir/f"cand_{i:03d}.json",c)
    dump(run/"candidate_frame.json",dict(bins=counts,baseline_distinct=len(frame),
          supplemental_distinct=len(extra),selected=len(chosen),
          baseline_scope="finite deduplicated baseline archive, not all proposals or parameter-space density"))
    print("Selected",len(chosen),"candidates",counts,flush=True)


def validate(run, name):
    import numpy as np
    import accept as AC, yukawa_run as YR, hw_envelope as HE
    from zee import rgstatus as RS, lfv_full as LF
    H = require_inputs()
    ref=check_reference(run); c=load(run/"candidates"/name)
    check_order(c, scan_ordering())
    x,eta=c["x"],c["eta"]
    path=run/"validation"/name
    if path.exists(): raise RuntimeError("Validation already exists: "+str(path))
    a=AC.accept(x,eta,ref["best"]["chi2"],collider=True,
                n_vac=CONFIG["validation_vacuum_starts"],stop_early=True,ordering=scan_ordering())
    if 'obs' in a:
        if 'obs' in c: c.setdefault('source_obs', c['obs'])
        c['obs'] = dict(a['obs'])
    result=dict(ordering=scan_ordering(), candidate=c, baseline_status=a["status"], baseline=a,
                reference_sha256=sha(run/"reference.json"), commit=commit(),
                headline_status="UNRESOLVED", omitted_lfv_status="UNRESOLVED",
                freeze_status="FROZEN_V1", tiers={})
    if a["status"]=="PASS":
        sc=a["sc"]
        result["trilinear"]=RS.trilinear_indicators(sc)
        f,Y=H.unpack(x); D=H.lepton_couplings(Y,sc)[1]
        result["max_couplings"]=dict(f=float(np.abs(f).max()), D=float(np.abs(D).max()),
                                     D_singular=float(np.linalg.norm(D,2)))
        result["delta_mu_e"]=a["obs"]["delta_mu_e"]
        result["gf_probe_ok"]=abs(result["delta_mu_e"]) <= CONFIG["gf_probe_threshold"]
        result["oblique_validated_domain_probe"]=(abs(sc["cba"])<=.1 and
            min(sc["m1"],sc["m2"],sc["mH"],sc["mA"])>=100 and
            max(sc["m1"],sc["m2"],sc["mH"],sc["mA"])<=5000)
        result["hw_envelope"]=HE.envelope(x,eta)
        lfv=LF.lfv_observables(x,eta,with_parts=True)
        result["lfv_included"]=lfv
        # This is the AVAILABLE amplitude headroom, not a bound on omitted terms.
        result["omitted_amplitude_budget"]={k:max(0.,math.sqrt(limit)-math.sqrt(max(0.,lfv[key])))
            for k,key,limit in (("mu_3e","mu_3e",H.hard_limits()["mu_3e"]),
                               ("Cr_Au","CR_Au",H.hard_limits()["Cr_Au"]))}
        result["tau_tree"]={k:a["obs"][k] for k in ("tau_3mu","tau_mumue")}
        flows={}
        for mode in (CENTRAL,"ep"):
            _,v=YR.cert_full(x,eta,"all",variants=NOMINAL+STRESS,match=mode,complex_flow=True)
            flows[mode]=v
            result["flows"]=flows
            print(name,mode,"complete",flush=True)
        # Compare the real projection at the identical default boundary; not an uncertainty band.
        _,projection=YR.cert_full(x,eta,"all",variants=("default",),match=CENTRAL,complex_flow=False)
        result["projected_default"]=projection
        result["tiers"]={str(t):matching_assessment(flows[CENTRAL],flows["ep"],t) for t in TIERS}
    dump(path,result)
    print("validated pilot diagnostic",name,flush=True)


def summarize(run):
    ref=check_reference(run)
    rr=[load(p) for p in sorted((run/"validation").glob("cand_*.json"))]
    for r in rr:
        check_order(r, scan_ordering())
        if r["reference_sha256"]!=sha(run/"reference.json") or r["commit"]!=commit():
            raise RuntimeError("Mixed validation versions")
    chains=[load(p) for p in sorted((run/"out").glob("camp_*.json"))]
    for c in chains:
        check_order(c, scan_ordering())
        if c["manifest"].get("reference_sha256") != sha(run/"reference.json"): raise RuntimeError("Mixed reference hash")
    jobs=load(run/"explore_jobs.json")
    chain_stats={}
    for t in (-1.,)+TIERS:
        selected=[c for c in chains if c["logL"]==t]
        chain_stats[str(t)]=dict(expected=sum(float(j.split()[1])==t for j in jobs),
             complete=sum(c["complete"] for c in selected),
             reached=sum(c["complete"] and c["n_post"]>0 and not c["climb_at_end"] for c in selected),
             post_acceptance=[c["acc_post"]/c["n_post"] for c in selected if c["n_post"]])
    strata=load(run/"candidate_frame.json")["bins"]
    calibration={}
    for t in TIERS:
        calibration[str(t)]={k:dict(v, **screen_counts(
            [r for r in rr if r["candidate"]["frame_bin"]==k],t,CONFIG["screen_offset"])) for k,v in strata.items()}
        calibration[str(t)]["archive_all_strata"]=screen_counts(
            [r for r in rr if r["candidate"]["frame_bin"]!="supplement"],t,CONFIG["screen_offset"])
        calibration[str(t)]["supplement"]=screen_counts(
            [r for r in rr if r["candidate"]["frame_bin"]=="supplement"],t,CONFIG["screen_offset"])
    # Stratified estimate of the confirmed-pass fraction of the deduplicated baseline archive (no probes), with finite-population correction.
    for t in TIERS:
        N=n_pass=0; var=0.; est=0.
        for k,v in strata.items():
            sub=[r for r in rr if r["candidate"]["frame_bin"]==k]
            if not sub: continue
            n=len(sub); Nh=v["population"]; ph=sum(r["tiers"].get(str(t),{}).get("cross_checked_tier")=="PASS" for r in sub)/n
            est+=Nh*ph; N+=Nh
            if n>1: var+=Nh**2*(1-n/Nh)*ph*(1-ph)/(n-1)
        calibration[str(t)]["archive_pass_fraction"]=dict(estimate=est/N if N else None, se=math.sqrt(var)/N if N else None, N=N)
    feasible=[r["baseline"]["chi2"] for r in rr if r["baseline_status"]=="PASS"]
    best=min(feasible+[ref["best"]["chi2"]])
    dump(run/"pilot_summary.json",dict(ordering=scan_ordering(), commit=commit(), chains=chain_stats, calibration=calibration,
         n_validated=len(rr), n_baseline_pass=len(feasible), reference_chi2=ref["best"]["chi2"],
         lower_reference_found=best<ref["best"]["chi2"]-1e-6,
         new_candidate_min=best, status="PILOT_REVIEW_REQUIRED",
         production_authorized=False, note="No automatic GO: freeze screen and trilinear thresholds, review complex flow, vacuum, G_F/STU and omitted LFV bounds; unresolved is not excluded. If lower feasible reference found, re-anchor every delta chi2 and repeat affected pilot selections."))
    print(run/"pilot_summary.json",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["prepare","submit","select","validate","summarize"])
    p.add_argument("run",type=Path)
    p.add_argument("arg",nargs="?")
    p.add_argument("--workers",type=int,default=9)
    p.add_argument("--ordering",choices=["NO","IO"],default=scan_ordering())
    a=p.parse_args(); os.environ["ORD"]=a.ordering
    run=a.run.resolve(); run.mkdir(parents=True,exist_ok=True)
    if a.command=="prepare": prepare(run,a.workers)
    elif a.command=="submit": write_submit(run,a.arg)
    elif a.command=="select": select(run)
    elif a.command=="validate":
        bad = 0
        for n in a.arg.split(","):
            try: validate(run,n)
            except Exception:
                import traceback; traceback.print_exc(); bad += 1
        sys.exit(1 if bad else 0)
    else: summarize(run)
