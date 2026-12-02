#!/usr/bin/env python3
"""Audit archived tree normalization and dipole-only transfer; no full LFV rates."""
import argparse,json
from pathlib import Path
import numpy as np
from zeerg_tau3l_tree_audit import tree,integrate,WIDTH,CHANNELS,ALPHA
GF=1.1663788e-5; ML=np.array([.00051099895,.1056583755,1.77686]); LN={0:.1782,1:.1739}; ZERO=np.zeros((2,2),complex); AZ=np.zeros(2,complex)
def limits():
    out={}
    for ch in [(0,0,0),(0,1,1)]:
        for x,y in [(0,0),(0,1)]:
            C=ZERO.copy();C[x,y]=1;CX=C if ch[0]==ch[1] else ZERO
            r=integrate(1.,[.001,.001,1.],ch,C,CX,AZ,AZ)[0,0].real
            e=1/(512*np.pi**3*WIDTH)/(24 if ch[0]==ch[1] and x==y else 12)
            out[f'{ch}_{x}{y}']=float(r/e)
    if max(abs(x-1) for x in out.values())>4e-5:raise ValueError(out)
    return out

def transfer():
    out={}
    for mode,ch in CHANNELS.items():
        i,j,k=ch
        if j!=k:continue
        vals=[]
        for a in (np.array([1.,0.]),np.array([0.,1.]),np.array([1.,1.])/np.sqrt(2),np.array([1.,1j])/np.sqrt(2)):
            r=integrate(ML[2],ML,ch,ZERO,ZERO,a,a if i==j else AZ)[1,1].real
            vals.append(float(r/(LN[i]*48*np.pi**3*ALPHA/GF**2)))
        # Reconstruct Hermitian 2x2 quadratic form on dipole coefficients;
        # eigenvalues give transfer extrema for fixed archived |A|^2.
        z=complex(vals[2]-(vals[0]+vals[1])/2,vals[3]-(vals[0]+vals[1])/2)
        H=np.array([[vals[0],z],[z.conjugate(),vals[1]]]);eig=np.linalg.eigvalsh(H)
        out[mode]={'min_max':eig.tolist(),'samples':vals}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=json.loads(a.archive.read_text())['benchmarks'];t=transfer();out={'status':'ARCHIVED_TREE_AND_DIPOLE_ONLY_DIAGNOSTIC','massless_scalar_normalization_test':limits(),'dipole_transfer':t,'cases':{}}
    for name,b in r.items():
        L=[];ms=[]
        for k in ('h','H','A'):
            z=np.asarray(b['Lambda'][k]);L.append(z[...,0]+1j*z[...,1]);ms.append(b['masses'][k])
        ob=b['observables_included'];res={}
        for mode,(i,j,k) in CHANNELS.items():
            C=tree(L,ms,i,j,k);Cx=tree(L,ms,j,i,k)
            tr=float(integrate(ML[2],ML,(i,j,k),C,Cx,AZ,AZ)[0,0].real)
            rec={'tree_BR_massive':tr}
            if mode=='mumumu':
                n=(.5*(abs(C[0,0])**2+abs(C[1,1])**2)+abs(C[0,1])**2+abs(C[1,0])**2)*LN[1]/(32*GF**2)
                rec.update(production_tree_formula_with_KAPPA3=float(.25*n),archive_tree_BR=ob['tau_3mu'],massless_tree_formula_without_KAPPA3=float(n),massive_over_archive=float(tr/ob['tau_3mu']))
                if abs(.25*n/ob['tau_3mu']-1)>1e-10:raise ValueError('archived tree formula not reproduced')
            if mode in t:
                rad=ob['tau_e_g' if i==0 else 'tau_mu_g'];rec['conditional_archived_dipole_only_BR_range']=[rad*z for z in t[mode]['min_max']]
            res[mode]=rec
        out['cases'][name]=res;print(name,res,flush=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
