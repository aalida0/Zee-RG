"""Fixed-spectrum study: take benchmark points of a validated run and vary the quartics that do not set the tree-level spectrum.
Usage (login node, new run dir made by make_run.sh, ORD=NO):
  python3 -I gate2/fixed_spectrum.py RUN_DIR SRC_RUN_DIR BENCHMARKS.json N [BP1 BP2 ...]
Creates RUN_DIR/{reference,pilot_config}.json (reference chi2 ADOPTED from SRC_RUN_DIR, recorded) and RUN_DIR/candidates/cand_*.json:
 set A: lambda_2, lambda_9, lambda_h varied (the entries of eta that never enter the one-loop LFV amplitudes; spectrum, mixing, Yukawas fixed);
 set B: all six free quartics varied (lambda_7, lambda_8, lambda_10 enter the charged trilinears, hence the LFV amplitudes).
Then:  python3 -I gate2/pilot_v7.py submit RUN_DIR validate; condor_submit RUN_DIR/validate.sub. Existing pilot_v7 validate is used unchanged."""
import json, sys, shutil
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_v7 as P

run, src, bpf, n = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3], int(sys.argv[4])
want = sys.argv[5:] or ["BP2", "BP5"]
ref = P.load(src/"reference.json"); shutil.copy(src/"pilot_config.json", run/"pilot_config.json")
ref.update(commit=P.commit(), config_sha256=P.sha(run/"pilot_config.json"), adopted_from=str(src), adopted_reference_sha256=P.sha(src/"reference.json"))
P.dump(run/"reference.json", ref)
rng = np.random.default_rng(2719); out = run/"candidates"; assert not out.exists(); out.mkdir()
B = json.load(open(bpf))["benchmarks"]; k = 0
for key, b in B.items():
    name = key.split("_")[0]
    if name not in want: continue
    base = P.load(src/"candidates"/f"cand_{int(b['cand']):03d}.json")
    # Parent predictions are provenance, not predictions of the modified point.
    if "obs" in base: base["source_obs"] = base.pop("obs")
    for s, free in (("A", [0, 3, 5]), ("B", [0, 1, 2, 3, 4, 5])):
        for i in range(n):
            e = np.array(base["eta"], float)
            e[free] = rng.uniform(-3, 3, len(free))
            e[5] = abs(e[5]) if 5 in free else e[5]          # lambda_h > 0 (singlet direction bounded)
            P.dump(out/f"cand_{k:04d}.json", dict(base, eta=e.tolist(), frame_bin="fixed_spectrum", sampling="fixed_spectrum", bp=name, set=s, base_cand=b["cand"], base_eta=base["eta"]))
            k += 1
print(k, "candidates for", want)
