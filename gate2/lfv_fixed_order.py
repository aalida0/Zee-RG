"""Explicit checkout-only adapter for the restricted fixed-order evaluator.

The earlier audit modules are standalone scripts; this adapter loads them only
when explicitly requested. It must not be used as an automatic scan gate.
"""
from pathlib import Path
import sys
import numpy as np

def load_evaluator():
    path=str(Path(__file__).resolve().parents[1]/'external'/'sarah')
    sys.path.insert(0,path)
    try:
        import zeerg_headline_fixed_order as evaluator
    finally:
        sys.path.remove(path)
    return evaluator

def model_point(sc,f,Dd,eta,mh):
    """Build the same convention as benchmark_tree_reference.json."""
    if eta is None or len(eta)!=6:
        raise ValueError('explicit six spectator quartics required')
    d=np.asarray(Dd,complex); f=np.asarray(f,complex)
    if d.shape!=(3,3) or f.shape!=(3,3):
        raise ValueError('expected 3x3 Yukawa matrices')
    if np.max(abs(f.imag))>1e-14:
        raise ValueError('real singlet Yukawa validation scope')
    c,s=np.cos(sc['phi']),np.sin(sc['phi'])
    a,b=sc['sba'],sc['cba']
    return {'tb':float(sc['tb']),
            'quartics':[sc['lam1'],eta[0],sc['lam3'],sc['lam4'],sc['lam5'],sc['lam6'],eta[1],eta[2],eta[3],eta[4],eta[5]],
            'masses':dict(h=mh,H=sc['mH'],A=sc['mA'],h1=sc['m1'],h2=sc['m2']),
            'D_LR_re_im':np.stack((d.real,d.imag),axis=-1).tolist(),
            'Fzee_2f':(2*f.real).tolist(),
            'rotation_even':[[a,b],[b,-a]],
            'rotation_charged':[[1.,0.,0.],[0.,c,s],[0.,-s,c]]}
