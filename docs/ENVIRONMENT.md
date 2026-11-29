# Environment and data pins (V16)

- Python 3.13; packages and versions of the release run are in `results/release_environment.json` (numpy 2.5.3, scipy 1.18.1, mpmath 1.4.1, sympy 1.12, matplotlib 3.11.2, pytest 9.1.1).
- HiggsTools **1.3.0**: `pip install HiggsTools==1.3.0` (provides `Higgs.predictions`, `Higgs.bounds`, `Higgs.signals`).
- Datasets (checked out outside the repository, default `/tmp`, or set `ZEE_DATA`):
  `git clone https://gitlab.com/higgsbounds/hbdataset.git /tmp/hbdataset && git -C /tmp/hbdataset checkout 3539f9adf3724f8752701208bf059d1658824cd2`
  `git clone https://gitlab.com/higgsbounds/hsdataset.git /tmp/hsdataset && git -C /tmp/hsdataset checkout 3c6c2538d9ba0549ea0559cf9b38c18eb80c3af1` (tag v1.1)
- `python3 -I scripts/verify_pins.py /tmp` checks the package version, the commits (clean checkout) and the tree hashes in `results/release_pins.json`; `reproduce.sh full` runs it first.
- Quick run from a clean clone: `ZEE_NUFIT_DIR=<dir with the NuFIT tables> ZEE_CACHE=/tmp/zcache scripts/reproduce.sh quick` (about 4 minutes on 2 cores).
- **NuFIT 6.1** (external input, not redistributed): download the four `v61.release-{TByes,TBoff}-{NO,IO}.txt.xz` tables from nu-fit.org, put them in one directory and set `ZEE_NUFIT_DIR` to it. The first run builds `zee/_nufit_cache/*.npz` (git-ignored). Source hashes are in `results/release_pins.json`; `verify_pins.py` checks them when `ZEE_NUFIT_DIR` is set. Without the cache or the sources every fit-statistic test fails with an explicit message.
