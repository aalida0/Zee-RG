"""Verify the HiggsTools package version and the hbdataset/hsdataset trees against results/release_pins.json (V16).
tree_sha256 = sha256 of the sorted list of per-file sha256 hex digests (one per line) of all files outside .git (definition stored in the pins file).
Usage: python3 -I scripts/verify_pins.py [DATA_DIR=/tmp]   (exit status 1 on any mismatch)"""
import sys, os, json, hashlib
from importlib import metadata
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('ZEE_DATA', '/tmp')
pins = json.load(open(os.path.join(ROOT, 'results', 'release_pins.json')))
def tree(path):
    L = []
    for r, ds, fs in os.walk(path):
        ds[:] = [d for d in ds if d != '.git']
        L += [hashlib.sha256(open(os.path.join(r, f), 'rb').read()).hexdigest() for f in fs]
    return hashlib.sha256('\n'.join(sorted(L)).encode()).hexdigest(), len(L)
import subprocess
ok = True
try: v = metadata.version('HiggsTools')
except Exception: v = None
pv = pins.get('higgstools_version'); print('HiggsTools package', v, '(pinned %s)' % pv); ok &= (v is not None and (pv is None or v == pv))
for k in ('hbdataset', 'hsdataset'):
    try: head = subprocess.check_output(['git', '-C', os.path.join(D, k), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: head = None
    dirty = subprocess.run(['git', '-C', os.path.join(D, k), 'status', '--porcelain'], capture_output=True, text=True).stdout.strip() != ''
    print(k, 'git HEAD', head, 'OK' if head == pins[k]['commit'] and not dirty else 'MISMATCH or dirty (pinned %s)' % pins[k]['commit']); ok &= (head == pins[k]['commit'] and not dirty)
    h, n = tree(os.path.join(D, k)); good = (h == pins[k]['tree_sha256'] and n == pins[k]['n_files']); ok &= good
    print(k, 'files', n, 'tree', h[:16], 'OK' if good else 'MISMATCH (pinned %s, %d files)' % (pins[k]['tree_sha256'][:16], pins[k]['n_files']))
sys.exit(0 if ok else 1)
