# Executed BP1 matched-input dipole follow-up

User archive zeerg-bp1-dipoletrace.tar.gz, candidate 801, native report
BP1_TRACE_READY_NOT_PHYSICS_ACCEPTED, binary SHA256
a42c9aad674ab1bab48ee180c517bca319b1483e6038901d18dffe03ceca020e.
Input SHA256 79734917be6df9c63004134b6c5ce56de77cccbc321d5e33865b3dd305c69d05
and spectrum SHA256 636972069c0ade382d2b80aa3d6060841dd3468a7a72d988b2aca7a08ce92984
independently verified. Native exit 0. FZEE relative error 1.34127e-9,
YE2W 1.41302e-9, loop UV residual 7.00900e-10. No IR/C0check warnings.

Executed same standalone independent quadrature supplied in earlier
conversation (native_dipole_comparison.py), using actual logged masses
and vertices, with and without --zero-momentum. Fixed convention
K2_FK=-conj(A_independent), no fitted phase. Euclidean complex chiral
amplitude residual normalized to native total norm:

| channel | on shell | zero external momentum denominators |
|---|---:|---:|
| mu e gamma | 4.731076856505473e-8 | 4.818673180878673e-10 |
| tau e gamma | 9.350965342048196e-5 | 2.77986999483539e-7 |
| tau mu gamma | 9.034495438191656e-5 | 3.1945436761732397e-10 |

Maximum native trace closure 6.0275e-15, K2 normalization closure
5.8689e-15; logged gauge and mixed topology sums zero. All three
individual scalar topology comparisons also agree (on-shell max
6.61e-5, zero-momentum max 3.26e-7). Matched-input one-loop scalar
dipole comparison PASS for BP1, complementing BP2/BP5. This is not
validation at exact archived inputs, nor a two-loop uncertainty bound.

Native BR(mu e gamma)=1.29983518e-13, archived exact one-loop
1.4874644805e-13, relative shift -12.6140%. Native h mass 129.227036
GeV vs archived 125.13 GeV. Matching and spectrum differ; do not
substitute native BR for archived result. For mu e gamma, native
sum of norms of the seven traced topology vectors divided by norm
of the coherent sum = 40.5643260972. Archived worst-phase amplitude
headroom 0.0042048801 for adopted 1.5e-13 limit. No claim that
uncomputed contributions fit this budget.

Next priority remains scalar-penguin finite renormalisation and
relative sign, followed by missing non-dipole and independent
Barr-Zee validation. Do not start a native RG or QFV project.
No production physics code modified, no refit, no new scan.
Raw comparison JSON supplied in conversation.
