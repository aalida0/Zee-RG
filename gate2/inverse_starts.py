"""Starting points for the reference search built by inversion (zee.inverse): a spectrum is drawn first, an oscillation target (angles in the
3 sigma boxes, Majorana phases free) is turned into f and the lepton Yukawas exactly, and points that pass the cheap screens are kept.
Usage:  ZEE_INPUTS=modern2026 ZEE_STAT_V2=1 python3 -I gate2/inverse_starts.py ORDERING NDRAWS OUT.json [--workers W] [--keep K] [--seed S]
The output is a list of dicts {x (19), eta (6), chi2_acc, DY, root, ...}, usable as reference seeds (save as RUN/seeds.json for pilot_v7.py).
These are starting points and not witnesses: the full gate (accept.accept) is applied by the reference search that follows."""
import sys, os, json, argparse, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gate2")]
import numpy as np
from multiprocessing import Pool
from zee import hgmodel as H, inverse as I, chargedbr as CB, dy as DY, flavour as FL

ETA0 = [0.3, 0.0, 0.0, 0.3, 0.0, 0.5]          # l2, l7, l8, l9, l10, lh (positive l2, lh as the reference search requires)
BOX = dict(s12=(.275, .345), s23=(.43, .61), s13=(.0201, .0243))
DM21, DM31_NO, DM32_IO = 7.49e-5, 2.513e-3, 2.484e-3
FMAX = 0.1


def pmns(s12, s23, s13, d):
    c12, c23, c13 = [np.sqrt(1 - t) for t in (s12, s23, s13)]; s12, s23, s13 = [np.sqrt(t) for t in (s12, s23, s13)]
    e = np.exp(1j*d)
    return np.array([[c12*c13, s12*c13, s13/e], [-s12*c23 - c12*s23*s13*e, c12*c23 - s12*s23*s13*e, s23*c13], [s12*s23 - c12*c23*s13*e, -c12*s23 - s12*c23*s13*e, c23*c13]])


def masses(order, ml):
    """Neutrino masses in eV for a given lightest mass and ordering."""
    if order == "NO":
        return np.array([ml, np.sqrt(ml**2 + DM21), np.sqrt(ml**2 + DM31_NO)])
    m2 = np.sqrt(ml**2 + DM32_IO)
    return np.array([np.sqrt(m2**2 - DM21), m2, ml])      # |Dm32| = m2^2 - m3^2 (IO), m1^2 = m2^2 - Dm21


def one(args):
    order, seed, n = args
    rng = np.random.default_rng(seed); out = []; st = dict(draws=n, spectrum_ok=0, size_ok=0, cheap_ok=0, eval_error=0, first_error=None)
    for _ in range(n):
        x0 = np.zeros(19)
        x0[11] = np.log(rng.uniform(0.3, 1.0)); x0[12] = rng.uniform(2.2, 3.4); x0[13] = rng.uniform(2.2, 3.4); x0[14] = rng.uniform(0.05, 0.6)
        x0[15] = rng.uniform(-1, 1); x0[16] = rng.uniform(-.5, .5); x0[17] = rng.uniform(-.3, .3)
        sc = H.scalar_sector(x0)
        if sc is None or sc["pen"] > 0: continue
        st["spectrum_ok"] += 1
        U = pmns(rng.uniform(*BOX["s12"]), rng.uniform(*BOX["s23"]), rng.uniform(*BOX["s13"]), rng.uniform(0, 2*np.pi))
        m = masses(order, rng.uniform(0, 0.02))*1e-9*np.exp(1j*np.array([0, rng.uniform(0, 2*np.pi), rng.uniform(0, 2*np.pi)]))
        M = U@np.diag(m)@U.T
        for root in (0, 1):
            xr, ok, _ = I.reconstruct(M, sc["tb"], sc["m1"], sc["m2"], sc["mu"], root=root, y_et=1e-6)
            if not ok or np.max(np.abs(xr)) > FMAX: continue
            st["size_ok"] += 1
            x = x0.copy(); x[:11] = xr
            try:
                e = H.evaluate(list(x), order, eta=np.array(ETA0)); o = e["obs"]
                cheap = all(o[k] <= lim for k, lim in H.hard_limits().items()) and all(H.flavour_cuts(o).values()) and abs(FL.bsg_pull(e["sc"])) <= FL.BSG_NSIGMA
                st["cheap_ok"] += int(cheap)
                if not cheap: continue
                cb = CB.widths_and_brs(x, np.array(ETA0)); br = cb["BR"]
                dy = DY.decide(cb["m"], cb["d"], [b["enu"] for b in br], [b["munu"] for b in br], [b["taunu"] for b in br])["status"]
            except Exception as ex:
                st["eval_error"] += 1; st["first_error"] = st["first_error"] or repr(ex)[:300]; continue
            out.append(dict(ordering=order, x=x.tolist(), eta=ETA0, chi2_acc=float(e["chi2_acc"]), DY=dy, root=root, m1=float(sc["m1"]), m2=float(sc["m2"])))
    return out, st


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ordering", choices=["NO", "IO"]); ap.add_argument("ndraws", type=int); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--keep", type=int, default=9); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if min(a.workers, a.keep, a.ndraws) < 1:
        ap.error("draws, workers and keep must be positive")
    H._NF[a.ordering] = H._nf.NuFit(a.ordering)
    workers = min(a.workers, a.ndraws)
    per, extra = divmod(a.ndraws, workers)
    with Pool(workers) as pool:
        res = pool.map(one, [(a.ordering, a.seed + 1000*i, per + int(i < extra)) for i in range(workers)])
    R = sum([r[0] for r in res], [])
    tot = {k: sum(r[1][k] for r in res) for k in ("draws", "spectrum_ok", "size_ok", "cheap_ok", "eval_error")}
    print("stages:", tot, "| first error:", next((r[1]["first_error"] for r in res if r[1]["first_error"]), None), flush=True)
    import collections; print("DY status counts:", dict(collections.Counter(r["DY"] for r in R)), flush=True)
    R = [r for r in R if r["DY"] in ("PASS", "NOT_TESTED")]
    seen, keep = set(), []
    for r in sorted(R, key=lambda r: r["chi2_acc"]):
        k = (round(r["m1"]), round(r["m2"]))
        if k in seen: continue
        seen.add(k); keep.append(r)
        if len(keep) >= a.keep: break
    if tot["eval_error"]:
        raise RuntimeError("Seed evaluation failed; inspect the first error above")
    with open(a.out, "x") as output:
        json.dump(keep, output, indent=1)
    print(a.ordering, "kept", len(keep), "of", len(R), "DY-compatible;  best chi2_acc", [round(r["chi2_acc"], 1) for r in keep[:5]])
