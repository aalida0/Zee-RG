"""Run the 20-chain pilot locally on 2 cores in resumable, deadline-bounded batches (no condor).
Usage: python3 gate2/pilot_local.py OUTDIR [DEADLINE_S=540]   -- starts a chain only if it can finish before the deadline; completed chains are skipped (campaign.py refuses to redo them).
Env: CAMP_NPROP (default 1500 here), CAMP_STORE, CAMP_STARTS (default results/v2/pilot_starts.json), RUN_ID (default v5pilot_local)"""
import sys, os, json, glob, time, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1]; dl = float(sys.argv[2]) if len(sys.argv) > 2 else 540.0; t0 = time.time()
env = dict(os.environ, CAMP_NPROP=os.environ.get('CAMP_NPROP', '1500'), CAMP_STORE=os.environ.get('CAMP_STORE', '60'), RUN_ID=os.environ.get('RUN_ID', 'v5pilot_local'),
           CAMP_STARTS=os.environ.get('CAMP_STARTS', os.path.join(ROOT, 'results/v2/pilot_starts.json')), ZEE_REQUIRE_HIGGS='1', ZEE_INPUTS='modern2026')
jobs = json.load(open(os.path.join(ROOT, 'condor/expected_jobs_pilot_v5pilot.json')))


def done(j):
    for fn in glob.glob(os.path.join(out, 'camp_*_%s_%g_%d.json' % (j['mode'].replace(':', '-'), j['logL'], j['seed']))):
        try:
            if json.load(open(fn)).get('complete'): return True
        except Exception: pass
    return False


todo = [j for j in jobs if not done(j)]; running = []; MAXRUN = 2; EST = float(os.environ.get('PILOT_EST', 300.0))     # a chain of 1500 proposals takes ~4-5 min
print('todo', len(todo), 'of', len(jobs), flush=True)
while todo or running:
    running = [(p, j) for p, j in running if p.poll() is None]
    while todo and len(running) < MAXRUN and time.time() - t0 + EST < dl:
        j = todo.pop(0)
        p = subprocess.Popen([sys.executable, '-I', '-W', 'ignore', os.path.join(ROOT, 'gate2/campaign.py'), j['mode'], str(j['logL']), str(j['seed']), os.environ.get('CAMP_WALL', '480'), out, str(j['start']), str(j['margin'])],
                             env=env, stdout=open(os.path.join(out, 'log_%s_%g_%d.txt' % (j['mode'].replace(':', '-'), j['logL'], j['seed'])), 'w'), stderr=subprocess.STDOUT, cwd=ROOT)
        running.append((p, j)); print('start', j, flush=True)
    if not running and (not todo or time.time() - t0 + EST >= dl): break
    time.sleep(2)
print('batch end; remaining', len([j for j in jobs if not done(j)]), flush=True)
