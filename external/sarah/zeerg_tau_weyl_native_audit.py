#!/usr/bin/env python3
"""Check generalized mixed-Weyl vector contractions against isolated native order1."""
import argparse,json,re,tempfile,subprocess
from pathlib import Path
import numpy as np
import zeerg_singlet_native_audit as h
from zeerg_lfv_remaining_audit import extra_weyl
from zeerg_tau3l_tree_audit import CHANNELS

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,required=True);p.add_argument('--common',type=Path,required=True);p.add_argument('--scale',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    path=a.native/'Observables/FlavorKit_LFV_ZeeRG.f90';assert h.sha(path)==h.SRC_HASH
    body,*_=h.extract(path.read_text(),'Box4Lcross');first=body.index('! Box Contributions');last=body.index(' BO4lSLLcross=oo16pi2*BO4lSLLcross');block=re.search(r'(?ms)^ ! Hm,Fv,conj\[Hm\],Fv\s*\nchargefactor = 1\s*\n! Generic diagram: SFFS,  InsertionOrder: 1\s*\n.*?(?=^ ! )',body);assert block
    h.ROUTINES=('Box4Lcross',);driver,inputs,_=h.make_driver(body[:first]+block.group()+body[last:]);driver=driver.replace('real(dp) :: Q2,discard','real(dp) :: Q2,discard\ninteger :: za,zb,zc,zd').replace('read(*,*) Q2','read(*,*) za,zb,zc,zd\nread(*,*) Q2');driver,n=re.subn(r'(Call CalculateBox4Lcross\()2,1,1,1,',r'\g<1>za,zb,zc,zd,',driver);assert n==1
    out={'status':'ISOLATED_VECTOR_CONTRACTION_CHECK','source_sha256':h.sha(path),'cases':{}}
    with tempfile.TemporaryDirectory() as t:
        t=Path(t);(t/'driver.f90').write_text(driver);flags=['-O0','-ffree-line-length-none','-ffunction-sections','-fdata-sections'];h.run(['gfortran','-c',*flags,*[str((a.common/'src'/k).resolve()) for k in ('Control.F90','Mathematics.f90','LoopFunctions.f90')]],t);h.run(['gfortran',*flags,'-Wl,--gc-sections','driver.f90','Control.o','Mathematics.o','LoopFunctions.o','-o','driver'],t)
        for bp in ('BP2_max_htaumu','BP5_baseline_median'):
            data=h.parse_log(a.scale/'lfv-scaletrace'/'nominal'/bp/'run.log');P=data['ZP'].reshape(3,3,order='F');m=dict(zip(('h1','h2'),data['MHm'][1:]));F=data['Fzee'].reshape(3,3,order='F');D=data['Ye2W'].reshape(3,3,order='F').conj().T
            for key in ('cplFvFecHmL','cplFvFecHmR','cplcFeFvHmL','cplcFeFvHmR'):
                data[key]=data[key].copy();data[key][:9]=0
            out['cases'][bp]={}
            for name,(j,b,c) in CHANNELS.items():
                for label,J,B in [('direct',j,b),('exchange',b,j)]:
                    idx=(3,J+1,c+1,B+1);inp='\n'.join([' '.join(map(str,idx)),str(91.1887**2),h.line(data['mf_l2']),*[h.line(data[k]) for k in inputs]])+'\n'
                    r=subprocess.run([str(t/'driver')],cwd=t,input=inp,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
                    warn=t/'fort.10'
                    if warn.exists():
                        s=warn.read_text(errors='replace');warn.unlink();assert 'Infrared singularity' not in s and 'Numerical problem' not in s
                    rows={k:complex(float(x),float(y)) for k,x,y in re.findall(r'RESULT\s+\w+\s+(\w+)\s+\(\s*([^,]+),\s*([^\)]+)\)',r.stdout)}
                    raw=np.array([rows['BO4lVRLcross'],rows['BO4lVLRcross']]);V=extra_weyl(D,F,P,m,2,J,B,c);pred=np.array([V[1,0],V[0,1]]);delta=float(np.linalg.norm(raw+pred));den=max(np.linalg.norm(raw),np.linalg.norm(pred),1e-300);assert delta<1e-10*den+1e-40,(bp,name,label,raw,pred)
                    out['cases'][bp][name+'_'+label]={'relative':float(delta/den),'absolute':delta,'scalar_raw_norm_not_mapped':float(np.linalg.norm([rows['BO4lSRLcross'],rows['BO4lSLRcross']]))}
            print(bp,max(z['relative'] for z in out['cases'][bp].values()),flush=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
