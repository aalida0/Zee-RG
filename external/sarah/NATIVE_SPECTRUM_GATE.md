# Native spectrum and neutrino diagnostics (step 7)

User-reported input-gate-02: all four native runs PASS, binary SHA256
1747b08d8f31fbd15cc16847f4ad1caa131e25429a976d7481f41c202b6dda61.
BP2 F/Ye2W relative errors 3.58456e-10 / 3.43091e-10; BP5
5.74010e-10 / 1.25536e-9; both imaginary probes exactly reproduce
their injected deltas; all F antisymmetry residuals zero.

Native tree output has Q=172.89 GeV, v1=244.988556 (BP2) and
245.011648 (BP5), different from reference 246.21965. The real
scalar mixing rows can change overall signs without changing physics.
Tree UVMIX is the zero matrix, which is not an admissible unitary
basis even for degenerate massless neutrinos. Do not enable LFV until
the internal neutrino rotation is established. The zero output alone
does not prove the internal coupling routines used a zero matrix.

native_spectrum_gate.py audits scalar matrices using actual output
parameters and compares signed rotations via reconstructed diagonal
matrices, allowing row-sign conventions. It records nonunitary tree UV.
With --exe it also runs two new diagnostic cards changing only
SPhenoInput 55 from 0 to 1 (loop masses); low-energy/decay flags remain
disabled. Check exact local generated reader semantics and loop
self-energy code. Nonzero masses and unitary UV are necessary, not
sufficient; comparison to analytic Majorana matrix at actual native
inputs is the next gate. No benchmark refit or LFV promotion.
Common SPheno library array-bound warnings remain open. No native
execution of this new script by assistant.
