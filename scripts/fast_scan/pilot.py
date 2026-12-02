"""Bounded pilot: stages A and B for a deterministic index range of one (ordering, channel) stream. No scan is launched; output is gzip-JSON lines.
Usage:  python -I scripts/fast_scan/pilot.py ORDERING CHANNEL START N OUT.jsonl.gz
Environment: ZEE_INPUTS=modern2026 ZEE_STAT_V2=1 ZEE_DATA ZEE_NUFIT_DIR (and ORD unset or equal to ORDERING)."""
import os, sys, gzip, json, time, collections, resource
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [ROOT]
import gate2.fast_scan.env  # frozen inputs first
from gate2.fast_scan import reconstruct as R

def main(order, channel, start, n, out):
    if os.environ.get("ORD", order) != order: sys.exit("ORD=%s conflicts with %s" % (os.environ["ORD"], order))
    if os.path.exists(out): sys.exit("refusing to overwrite " + out)
    t0 = time.process_time(); recs = R.stage_a(order, channel, start, n, R.sampling_box(order), osc_max=float(os.environ.get("OSC_MAX", "30"))); tA = time.process_time() - t0
    ok = [r for r in recs if r["status"] == "ok"]; t1 = time.process_time(); outb = [R.stage_b(r) for r in ok]; tB = time.process_time() - t1
    rest = [r for r in recs if r["status"] != "ok"]
    tmp = out + ".tmp"
    with gzip.open(tmp, "wt") as f:
        for r in rest + outb: f.write(json.dumps(r) + "\n")
    os.replace(tmp, out)
    sa = collections.Counter(r["status"] for r in recs); sb = collections.Counter(r["screen"].split(":")[0] for r in outb)
    fails = collections.Counter(c for r in outb if r["screen"].startswith("fail:") for c in r["screen"][5:].split(","))
    print(json.dumps(dict(ordering=order, channel=channel, start=start, n=n, stageA=dict(sa), stageB=dict(sb), failing_cuts=dict(fails),
                          cpu_s=dict(A=round(tA, 2), B=round(tB, 2), B_per_card=round(tB / max(1, len(ok)), 4)), maxrss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                          best_chi2_acc=min([r["chi2_acc"] for r in outb if r["screen"] == "pass"] or [None]) ), indent=1))

if __name__ == "__main__":
    a = sys.argv[1:]; main(a[0], a[1], int(a[2]), int(a[3]), a[4])
