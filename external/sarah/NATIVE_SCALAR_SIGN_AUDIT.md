# Independent scalar vertex relative-sign audit (restricted mu-e texture)

2026-12-02. Based on actual supplied FlavorKit_LFV_ZeeRG.f90,
Couplings_ZeeRG.f90, common LoopFunctions.f90 and fixed-input scale
archive. No modification of native library or production Zee-RG.

## Conventions and direct diagram sign

Let the stripped physical scalar vertex be c_X, so its Feynman rule
is i(c_L P_L+c_R P_R). For a real scalar with Lagrangian
-phi (ebar_L Y e_R+h.c.), c_R=-Y. The generated tree H2l is -c
(the code contains -157.91367041742973*c before dividing by 16pi^2),
and TreeS2L2d is +c_lepton*c_quark/M_phi^2, agreeing with the
zero-momentum exchange of a scalar with propagator i/(q^2-M^2).
Thus the relative tree sign is fixed; changing all amplitude signs
is not an explanation.

For the neutral scalar-fermion-fermion open-line triangle the product
of three i*c vertices and three i propagators is -1 times the product
of stripped vertices. With loop measure i/(16pi^2), the correction
to the stripped vertex is minus that product times the scalar
integral. There is no closed fermion loop. In g=-c convention the
triangle contribution is PLUS that product. For chirality X its
two terms are c1_X*c2_X*[c3_oppositeX*I_k + c3_X*m1*m2*C0]/(16pi^2),
where I_k=B0+Mscalar^2*C0 in the zero-momentum limit. In the actual
H2l SFF block the sign is MINUS; in PengS2L2d the scalar exchange
coefficient is PLUS the product with the quark vertex, whereas direct
exchange of the independently corrected vertex gives MINUS.

The isolated test was executed locally using gfortran, extracting the
unmodified generated CP-even SFF blocks from H2l and PengS2L2d, compiling
them with the user's exact Control.F90, Mathematics.f90 and
LoopFunctions.f90. No full spectrum executable rebuilt. Independent
Feynman parameter quadrature computes I_k and C0 directly using
D=x*m1^2+y*m2^2+(1-x-y)*Ms^2,
I_k=int_simplex 2[-log(D/Q^2)-1/2], C0=-int_simplex 1/D.
Equal-mass test agrees with -log(m^2/Q^2)-1/2 and -1/(2m^2).
At Q=MZ/2,MZ,2MZ, maximum opposite-sign norm residual for the
two CP-even external vertices and associated down-quark penguin
is <4.5e-16 (BP2) and <1.6e-15 (BP5); same-sign residual = 2.
Native vertex-to-penguin closure <2.3e-16. The exact executed
harness and JSON are supplied as conversation artifacts.

## Independently reconstructed scalar-only mu-e amplitude

Independently evaluated neutral CP-even/odd SFF and trilinear FSS
triangles and charged/neutral scalar external-lepton self-energy
insertions. The FSS charged-neutrino mass numerator vanishes in
this zero-external-momentum approximation. The two-point function
finite parts are direct Feynman parameter integrals, not the native
B0/B1 routine. For an incoming on-shell lepton i write the self
energy acting on u_i as r_L P_L+r_R P_R. Then the contribution to
g=-c from a virtual lepton j != i is
c_ext,X*(m_j*r_X+m_i*r_oppositeX)/(m_i^2-m_j^2).
The outgoing leg follows from Hermiticity and interchanging external
flavours. Diagonal leg factors and corrections to the scalar
propagator or the second fermion vertex multiply zero tree mu-e
scalar couplings in this texture. Uses native vertices and masses
including Goldstones; no new model fit. At zero momentum the
external-leg chirality-flip masses remain nonzero.

The finite independent coefficient is -sum_a delta_g_a,X*c_a,Y/M_a^2.
This expression was evaluated for all four chiral structures of
each of u,d,s,c,b,t,e final fermions and compared with native
PSOlluu, PSOlldd, extra heavy coefficients and direct PSO4l.
Across all three scales maximum norm residual of C_ind+C_native
over max norms was 5.96e-14 (BP2), 8.98e-14 (BP5); same-sign residual
2. All six-quark chiral coefficient log slopes also cancel the
previously reconstructed reduced mass-basis tree slopes, with max
relative cancellation residual 1.40e-11 and 6.37e-11 respectively.
These are independently derived scalar contributions, not a sign
fit, and provide strong evidence of the tree/loop relative sign
problem for the tested texture-zero channels. They do NOT justify
reversing all native scalar, vector, box or tau amplitudes.

A standalone reference implementation is provided as
scalar_vertex_reference.py (self-contained version of the executed
Python reference; no production import). The separately executed
script zeerg_scalar_vertex_reference.py and raw JSON are provided as
conversation artifacts. The earlier finite-native-only numerical
ceilings on scalar contributions retain the same magnitude for the
independently reconstructed coefficients, but still are not bounds
on omitted finite matching terms.

## Remaining scope before physics promotion

This is a fixed-input, zero-momentum, scalar-only calculation with
MS-like integral subtraction, massless internal neutrinos and the
mu-e tree texture zeros. It is not a full renormalised vertex
certificate. Independent explicit finite scheme matching to the
archive's input masses/Yukawas, tadpoles/VEV convention and external
mass-basis rotations must be specified. Demonstrate gauge/Goldstone
cancellation analytically or in a general gauge, not by reading
off the small residual at one gauge. Check crossed four-lepton
operator orientation, exact external momentum where relevant,
complex F and nonzero tree entries, and all missing LFV sectors.
Do not promote BP1/BP2/BP5, launch a scan or change production sign
conventions on the basis of this isolated check. Native RGEs remain
unnecessary for this targeted task. Grimus and Loeschner,
arXiv:1807.00725, is useful for the multi-doublet field, Yukawa and
VEV renormalisation framework (different neutrino sector; not a
ready-made Zee counterterm result). Porod, Staub, Vicente,
arXiv:1405.1434, describes the generic FlavorKit conventions.
