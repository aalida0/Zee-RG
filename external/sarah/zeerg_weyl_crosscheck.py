#!/usr/bin/env python3
"""Compile ONLY incoming-incoming charged scalar box from Box4Lcross.
Do not add the entire crossed routine to mu3e; order 3 can represent an
external permutation/Fierz rearrangement. Diagnostic for candidate pairing.
"""
import argparse,json,re,tempfile
from pathlib import Path
import numpy as np
import zeerg_singlet_native_audit as h
from zeerg_operator_sign_audit import mixed,ser,normrel

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,required=True);p.add_argument('--common',type=Path,required=True);p.add_argument('--scale',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 path=a.native/'Observables/FlavorKit_LFV_ZeeRG.f90';assert h.sha(path)==h.SRC_HASH
 source=path.read_text();body,*_=h.extract(source,'Box4Lcross');first=body.index('! Box Contributions');last=body.index(' BO4lSLLcross=oo16pi2*BO4lSLLcross');block=re.search(r'(?ms)^ ! Hm,Fv,conj\[Hm\],Fv\s*\nchargefactor = 1\s*\n! Generic diagram: SFFS,  InsertionOrder: 1\s*\n.*?(?=^ ! )',body);assert block
 # Retain exact declarations, initialization, selected block and normalization.
 h.ROUTINES=('Box4Lcross',);driver,inputs,outputs=h.make_driver(body[:first]+block.group()+body[last:]);out={'status':'ISOLATED_CROSS_ORDER1_DIAGNOSTIC','source_sha256':h.sha(path),'cases':{}}
 with tempfile.TemporaryDirectory() as t:
  t=Path(t);(t/'driver.f90').write_text(driver);flags=['-O0','-ffree-line-length-none','-ffunction-sections','-fdata-sections'];h.run(['gfortran','-c',*flags,*[str((a.common/'src'/k).resolve()) for k in ('Control.F90','Mathematics.f90','LoopFunctions.f90')]],t);h.run(['gfortran',*flags,'-Wl,--gc-sections','driver.f90','Control.o','Mathematics.o','LoopFunctions.o','-o','driver'],t)
  for bp in ('BP2_max_htaumu','BP5_baseline_median'):
   data=h.parse_log(a.scale/'lfv-scaletrace'/'nominal'/bp/'run.log');P=data['ZP'].reshape(3,3,order='F');U=P[1:,1];S=P[1:,2];m=data['MHm'][1:];F=data['Fzee'].reshape(3,3,order='F');D=data['Ye2W'].reshape(3,3,order='F').conj().T
   # Remove Goldstone vertices to isolate only the same two physical scalars
   # as the analytic reference. Keep actual complex vertices and masses.
   for k in ('cplFvFecHmL','cplFvFecHmR','cplcFeFvHmL','cplcFeFvHmR'):
    data[k]=data[k].copy();data[k][:9]=0
   # Verify the original physical singlet-vertex mapping before probing.
   orig=data['cplFvFecHmL'].reshape(3,3,3,order='F')
   assert np.max(abs(orig[:,:,1:]+F[:,:,None]*S))<1e-14
   out['cases'][bp]={}
   for tag,FF in [('baseline',F.copy()),('complex_vertex_probe',F.copy())]:
    if tag!='baseline':
     FF[0,2]*=(.6+.8j);FF[2,0]=-FF[0,2]
     FF[1,2]*=(.8-.6j);FF[2,1]=-FF[1,2]
     # This changes the isolated stripped vertices, not a physical SLHA card.
     FF[0,1]=1e-6*(.3+.4j);FF[1,0]=-FF[0,1]
    v=np.zeros((3,3,3),complex);v[:,:,1:]=-FF[:,:,None]*S
    data['cplFvFecHmL']=v.ravel(order='F')
    data['cplcFeFvHmR']=v.conj().transpose(1,0,2).ravel(order='F')
    raw=h.run_one(t/'driver',inputs,data,1.,'full');r=np.array([raw['Box4Lcross:BO4lVRLcross'],raw['Box4Lcross:BO4lVLRcross']]);_,c=mixed(FF,D,U,S,m);res=normrel(c,-r)
    out['cases'][bp][tag]={'raw_RL_LR':[ser(x) for x in r],'candidate_RL_LR':[ser(x) for x in c],'opposite_sign_relative':res,'same_sign_relative':normrel(c,r)};print(bp,tag,out['cases'][bp][tag],flush=True)
    assert res<1e-10
 with a.output.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
