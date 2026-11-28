# hbdataset `develop`: ATLAS 138 fb^-1 h -> mu tau / e tau limits stored a factor 10 below the published values (draft issue, not yet filed)

Repository: https://gitlab.com/higgsbounds/hbdataset (branch `develop`, commit d709915, March 2026; the release head used in this work is `master`, 3539f9a).

The entries added for the ATLAS search arXiv:2302.05225 (JHEP 07 (2023) 166, 138 fb^-1, 13 TeV) store the observed 95% CL limits on B(h -> mu tau) and B(h -> e tau) as 1.8e-4 and 2.0e-4.
The abstract of the paper gives 0.18% and 0.20%, i.e. 1.8e-3 and 2.0e-3. As stored, a model point with B(h -> mu tau) = 2.3e-4 (BP1 of arXiv:XXXX.XXXXX) is excluded with an observed-to-limit ratio of 1.27; with the published value the ratio is 0.13.

We did not patch the dataset and did not use `develop` for any result (pins: `results/release_pins.json`).
