"""Install the two NuFIT 6.1 TByes source tables used by the scan."""
from pathlib import Path
import hashlib
import json
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from shutil import copyfileobj

directory = Path(__file__).resolve().parent
pins = json.loads((directory.parent / "datasets.json").read_text())
for order in ("NO", "IO"):
    entry = pins["nufit_6_1_sources"]["files"]["TByes-" + order]
    target = directory / entry["file"]
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Existing file has the wrong SHA-256: {target}")
        continue
    url = "http://www.nu-fit.org/sites/default/files/" + target.name
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with urlopen(url, timeout=90) as response, path.open("wb") as stream:
            copyfileobj(response, stream)
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Download failed SHA-256 verification: {target.name}")
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)
