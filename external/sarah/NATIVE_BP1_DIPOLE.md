# BP1: narrow dipole follow-up (no further native model development)

After Claude's review, retain the original Python RG/scanning solver.
The purpose of this branch is low-energy independent amplitude validation
and, only after certification, supplying missing LFV operators.
Do not start a native RGE project or further QFV debugging here.

BP1/candidate 801 is the restrictive MEG II witness. Existing exact
one-loop calculation BR(mu->e gamma)=1.4874644805e-13 versus adopted
1.5e-13 limit, worst-phase fractional amplitude budget ~0.0042.
No new physics parameters or benchmark refit permitted.

native_bp1_dipole.py uses the exact archived benchmark_tree_reference.json
and the already successful BP2 dipoletrace input card. Only MINPAR and
four real/imaginary Yukawa blocks are replaced; SMINPUTS, scale, switches
and matching choices remain fixed. Reuse the existing identity-basis
IR-fixed dipoletrace executable; no recompilation. Check complex input
propagation, loop UV, SPINFO, warnings and presence of three transition
traces; retain native spectra/logs and hashes. The native executable is
not available here; the runner is not a physics acceptance gate.
Compare the actual complex traced scalar amplitudes using the existing
independent numerical method and fixed convention K2=-conj(A).
The archived and native inputs differ; a native BR above or below the
limit alone does not determine BP1 eligibility. Quantify genuine missing
higher-order contributions separately, not by interpreting matched-input
numerical agreement as a theory uncertainty. No large scan.

Following this, focus on the scalar-penguin sign and finite scheme,
missing singlet/mixed non-dipole contributions and Barr-Zee validation.
Native all-zero model beta functions reflect a low-energy-only build,
not evidence against the existing RG solver. Do not claim native
RG validation. No change to production code.
