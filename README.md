# Zee model LFV and scalar running

Physics and scan implementation for *Lepton flavour violation and high-scale consistency of the scalar sector in the Zee model*. The model uses 19 lepton-Yukawa and scalar coordinates and six additional quartics. Each run selects normal ordering (NO) or inverted ordering (IO) and derives its starting points by inverting the one-loop neutrino mass matrix.

The implementation comes from `aalida0/Zee-RG` at `f68dde7b933b864b0a67365f801248e8f1e7c963`. The IO seed generator uses the NuFIT convention Δm²₃₂ = m₃² − m₂². All reference searches in this checkout start with the current run's seeds.

## Install the inputs

From the repository root, use Python 3.11 or 3.12 and a C++ compiler, CMake and Git for the HiggsTools build. An existing environment with HiggsTools 1.3.0 can be reused.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python input/nufit/fetch.py
git clone https://gitlab.com/higgsbounds/hbdataset.git input/hbdataset
git -C input/hbdataset checkout 3539f9adf3724f8752701208bf059d1658824cd2
git clone https://gitlab.com/higgsbounds/hsdataset.git input/hsdataset
git -C input/hsdataset checkout 3c6c2538d9ba0549ea0559cf9b38c18eb80c3af1
```

| Input | Scan use |
|---|---|
| `input/experimental.json` | Upper limits, confidence-level factors, mass-sum classes, lepton universality, oblique fit, flavour inputs and muon magnetic moment |
| `input/nufit/` | Official NuFIT 6.1 TByes NO and IO projections. The downloader and likelihood check the source SHA-256. The interpolator builds a local cache on first use. |
| `input/datasets.json` | NuFIT hashes, HiggsTools version and the two Higgs dataset revisions |
| `input/hbdataset/`, `input/hsdataset/` | Heavy-scalar searches and Higgs signal strengths. Set `ZEE_DATA` to an existing directory containing both to reuse those checkouts. |

In `experimental.json`, each `bounds` entry contains a limit and the Gaussian factor used by the optimiser. The acceptance statistic handles upper limits as cuts. Neutrino masses use eV, EDMs use e cm and branching ratios are dimensionless. The Drell–Yan recast is implemented in `zee/dy.py`.

## Start a fresh scan

Use a distinct run directory for each ordering. The draw count and random seed below are examples. If the inversion yields zero seeds, use a larger draw count in a new directory. A seed becomes a reference only after it passes the full gate.

```bash
export ORD=NO                         # repeat separately with ORD=IO
export V7_RUN="$PWD/runs/${ORD}-01"
export SCAN_PYTHON="$(command -v python)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$V7_RUN"
python -I gate2/inverse_starts.py "$ORD" 10000 "$V7_RUN/seeds.json" --workers 4 --seed 7
WORKERS=4 ./scan-job.sh prepare
```

On an HTCondor pool with a shared checkout, environment and run directory, generate the chain jobs after preparation succeeds.

```bash
python gate2/pilot_v7.py submit "$V7_RUN" explore
condor_submit "$V7_RUN/explore.sub"
# After the chains finish
python gate2/pilot_v7.py select "$V7_RUN"
python gate2/pilot_v7.py submit "$V7_RUN" validate
condor_submit "$V7_RUN/validate.sub"
# After candidate validation finishes
python gate2/pilot_v7.py summarize "$V7_RUN"
```

The submit commands also write job argument lists. To execute a single baseline chain locally after preparing the reference, use `./scan-job.sh chain -1 2701 0`. Keep the code, inputs and ordering fixed for the duration of a run.

## Inspect the implementation

| Calculation | Entry point |
|---|---|
| Spectrum, neutrino masses, acceptance statistic and upper limits | `zee/hgmodel.py`, `zee/neutrino.py` |
| Dipoles, LFV amplitudes, flavour and universality | `zee/dipfull.py`, `zee/lfv_full.py`, `zee/flavour.py`, `zee/bmixing.py`, `zee/univ_full.py` |
| Collider predictions and combined low-energy gate | `gate2/hcoll.py`, `gate2/accept.py` |
| Reference search, chains and candidate selection | `gate2/pilot_v7.py`, `gate2/campaign.py` |
| Threshold matching, RG evolution and consistency checks | `zee/matching_full.py`, `zee/rgfull.py`, `zee/bfb2.py`, `zee/vac.py`, `gate2/yukawa_run.py` |

For the included implementation tests, run `python -m pip install pytest` and `python -m pytest -q`. Expensive scan stages write their results under the run directory.
