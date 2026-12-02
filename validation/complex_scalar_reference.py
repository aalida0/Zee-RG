"""Independent coefficient-based quartic tensor and direct ten-field minimization.
Run: PYTHONPATH=. python validation/complex_scalar_reference.py --repo
Without --repo, run standalone numerical cross-checks.
"""
import itertools as it
import math,sys
import numpy as np
import sympy as sp
from scipy.optimize import minimize
p=sp.symbols('p:10', real=True)
I=sp.I
x=sum(q*q for q in p[:4])/2; y=sum(q*q for q in p[4:8])/2; s=(p[8]**2+p[9]**2)/2
z=sum((p[k]-I*p[k+1])*(p[k+4]+I*p[k+5]) for k in (0,2))/2
pol=[x*x/2,y*y/2,x*y,z*sp.conjugate(z),sp.re(z*z),2*x*sp.re(z),2*y*sp.re(z),s*x,s*y,2*s*sp.re(z),s*s,-sp.im(z*z),-2*x*sp.im(z),-2*y*sp.im(z),-2*s*sp.im(z)]
B=np.zeros((15,10,10,10,10))
for j,f in enumerate(pol):
    for exp,coef in sp.Poly(sp.expand(f),*p).terms():
        idx=tuple(k for k,n in enumerate(exp) for _ in range(n)); val=float(coef)*math.prod(math.factorial(n) for n in exp)
        for perm in set(it.permutations(idx)): B[(j,)+perm]=val
pairs=list(it.combinations_with_replacement(range(10),2)); ii,jj=np.array(pairs).T
norm=np.where(ii==jj,1/np.sqrt(2),1)

def tensor(c):
    c=np.asarray(c); q=np.r_[c.real,c.imag[[4,5,6,9]]]
    return np.einsum('a,aijkl->ijkl',q,B)

def unit(c):
    T=tensor(c); M=T[ii[:,None],jj[:,None],ii[None,:],jj[None,:]]*np.outer(norm,norm)
    return np.linalg.eigvalsh(M)

def reduced(c,a,r,ph):
    x=a;y=1-a;z=np.sqrt(max(0,x*y))*r*np.exp(1j*ph)
    l1,l2,l3,l4,l5,l6,l7,l8,l9,l10,lh=c
    v=(l1*x*x/2+l2*y*y/2+l3*x*y+l4*abs(z)**2).real+(l5*z*z).real+2*((l6*x+l7*y)*z).real
    b=(l8*x+l9*y).real+2*(l10*z).real
    return v-min(0,b)**2/(4*lh.real)

def direct(c,seed):
    T=tensor(c);rng=np.random.default_rng(seed)
    def fg(p):
        f=np.einsum('ijkl,i,j,k,l',T,p,p,p,p,optimize=True)/24
        g=np.einsum('ijkl,j,k,l->i',T,p,p,p,optimize=True)/6
        return f,g
    con={'type':'eq','fun':lambda p:p[:8]@p[:8]-2,'jac':lambda p:np.r_[2*p[:8],0,0]}
    best=np.inf
    # Include the exact single-doublet stationary directions with singlet minimised.
    # Flat extrema can make SLSQP reject all randomly seeded starts.
    starts=[]
    for i,portal in ((0,c[7]),(4,c[8])):
        q=np.zeros(10);q[i]=np.sqrt(2);q[8]=np.sqrt(2*max(0.,-portal.real/(2*c[10].real)));starts.append(q)
    for _ in range(12):
        q=rng.normal(size=10);q[:8]*=np.sqrt(2)/np.linalg.norm(q[:8]);q[8:]*=.5;starts.append(q)
    for q in starts:
        val,g=fg(q);normal=con['jac'](q);lag=g-normal*(g@normal)/(normal@normal)
        if abs(con['fun'](q))<1e-10 and np.max(np.abs(lag))<1e-10:best=min(best,val)
        o=minimize(fg,q,jac=True,method='SLSQP',constraints=con,options={'ftol':1e-12,'maxiter':250})
        if o.success and abs(con['fun'](o.x))<1e-8:best=min(best,o.fun)
    return best

def run():
    rng=np.random.default_rng(42)
    cases=[]
    for i in range(5):
        c=rng.uniform(-.35,.35,11).astype(complex);c[[0,1,10]]=[.6,.8,.4];c[[4,5,6,9]]+=1j*rng.uniform(-.2,.2,4);cases.append(c)
    for eps in (-1e-5,0,1e-5):
        c=np.zeros(11,complex);c[[0,1,10]]=[.5,.8,.25];c[7]=-.5+eps;cases.append(c)
    for i,c in enumerate(cases):
        rr=min(minimize(lambda q:reduced(c,*q),[a,r,ph],method='L-BFGS-B',bounds=[(0,1),(0,1),(-4*np.pi,4*np.pi)],options={'ftol':1e-14,'gtol':1e-9}).fun for a,r,ph in it.product([.1,.5,.9],[.1,.9],[-2,0,2]))
        dd=direct(c,i); theta=.731;cr=c.copy();cr[4]*=np.exp(-2j*theta);cr[[5,6,9]]*=np.exp(-1j*theta)
        uerr=np.max(np.abs(unit(c)-unit(cr)))
        print(i, 'reduced',rr,'direct',dd,'diff',abs(rr-dd),'rephase_eig_err',uerr)
        assert abs(rr-dd)<2e-6 and uerr<1e-10
        if '--repo' in sys.argv:
            from zee import vac,bfb2,rgeq
            np.testing.assert_allclose(tensor(c),rgeq.tensor_from(c),atol=2e-11)
            assert abs(np.max(np.abs(unit(c)))-vac.unit_max(c))<2e-10
            assert abs(bfb2.min_vred(c)-rr)<2e-6
    c=np.zeros(11);c[10]=1.3; assert np.isclose(np.max(np.abs(unit(c))),5.2)
    c=np.zeros(11);c[0]=1.3; assert np.isclose(np.max(np.abs(unit(c))),3.9)
if __name__=='__main__': run()
