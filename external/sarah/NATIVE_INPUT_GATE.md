# Native input gate

User reported successful gfortran compilation at commit 7d20831812c87f942dc46eb8dc50af57bc905010.
Binary SHA256: 1747b08d8f31fbd15cc16847f4ad1caa131e25429a976d7481f41c202b6dda61.
FlavorKit LFV/QFV/Observables files are present. This is compilation evidence, not physical validation.

Use the actual generated low-scale SLHA template. prepare/run native_input_gate.py
with the executable and a fresh output directory. Cards use full-precision benchmark
tree reference JSON, including F=2f and candidate Ye2W=D_LR^dagger; all matrix rows
include comments. Explicit imaginary blocks and two independent imaginary probes
on BP2 test the native input reader. BP5 is an additional baseline.
The template's scalar input indices 1--15 were checked against the user output.

Chosen initial diagnostic switches: MODSEL 1=0, SPhenoInput 19=0 (tree matching),
55=0 (template loop-mass switch), 66=0 (disable two-scale matching),
11=13=57=520=0 (disable decay/low-energy/effective-Higgs outputs), 510=1 (tree tadpole output).
Confirm actual generated reader semantics and scale before interpreting output;
these flags do not guarantee that the native pole/running inputs match the draft.
No LFV prediction or neutrino validation is inferred. A missing matrix, error
status, or mismatch fails the input gate. Native loop-enabled gate is separate.
The script has not been run with the user's native executable here.

## First native execution failure and card correction

All four cases terminated at read_modsel line 387 with bad integer for item 2. Card writer had formatted integer control switches as floating-point exponent tokens. Preserve integer type in serializer; keep MINPAR full precision. Generated reader gates imaginary matrix blocks on i_cpv>=2. Set MODSEL 5=2 (SARAH CPV switch), before complex blocks. Keep real/imag blocks adjacent. Add explicit imaginary-entry residual and independent probe-response gates (1% of injected change), plus failure log tail. This strengthens the gate; it does not change benchmark parameters. Regression test added; native rerun required. The baseline run did not reach any physics calculation.
