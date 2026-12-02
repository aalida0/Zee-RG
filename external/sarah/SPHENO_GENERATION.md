# Step 3 user-reported native tree gate and step 4 generation

Native SARAH 4.15.4 reported TREE_MATRIX_GATE=PASS, FAILED_CHECKS={}.
All symbolic matrices pass. Largest signed-rotation/mass squared residuals
in GeV^2: BP1 1.9709394256905327e-10, BP2 3.9539285998417184e-10,
BP5 1.1641532182693481e-10. Quark vertices have the expected two-doublet
structure; charged singlet has no quark Yukawa. Photon becomes proportional
to the identity by orthogonality and g1 cos(thetaW)=g2 sin(thetaW)=e;
Z has the expected distinct singlet charge. The user grep matched only
the CHECKMODEL_RETURNED marker, not actual warning/error lines. This is
not an exhaustive semantic audit of all possible-term messages.

SPheno.m follows the public SARAH THDM-III/SM low-energy input pattern
with the Zee-RG potential and two Higgs-basis tadpole variables m11,m12.
The previous Zee-Pheno implementation provides the input-handling precedent:
matrix entries must have trailing comments for the generated Fortran reader;
complex Fzee/Ye2W blocks must be independently tested for propagation.

Build 1 requests FlavorKit and one-loop self energies, without generic
two-loop masses or one-loop decays. This is a staged generation test, not
a renormalized Higgs-penguin result or a Barr-Zee calculation. Loop decays
and complex scalar counterterms may be needed later. SM matching sets
v1=vSM and v2=0, Ye/Yu/Yd to matched SM running values, and independently
sets the aligned second-doublet quark matrices. Inspect generated assignment
ordering and the actual scale, v1, fermion matrices and input propagation.
Do not identify automatically matched running SM inputs with the original
fixed pole-mass tree inputs. No benchmark Yukawa may be silently refitted.

Run from repository root:
    wolframscript -file external/sarah/generate_spheno.wls /path/to/SARAH.m

Inspect generated SPheno.m-derived input template and source before compiling.
No benchmark SLHA card or executable is claimed yet. This step does not
change any production LFV or scan gate. Native generation not executed here.
