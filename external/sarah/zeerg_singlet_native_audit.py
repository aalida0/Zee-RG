#!/usr/bin/env python3
"""Isolate dependence on the singlet Yukawa in fixed-input generated operators.
Diagnostic only: polynomial extraction is not independent amplitude validation.
Requires original generated LFV file, common SPheno src, scale trace archive.
"""
import argparse, hashlib, json, re, subprocess, tempfile
from pathlib import Path
import numpy as np

ROUTINES=('Gamma2l','PengV2L2d','PengV2L2u','PengV4L','Box2L2d','Box2L2u','Box4L','Box4Lcross')
F_KEYS=('cplFvFecHmL','cplcFeFvHmR')
SRC_HASH='02210346cd157352302ce74c9059280f1ea1794a9c495206330e6c49c5c3dc12'
IR_SITES=(8296,8350,17593,17647,27053,27107,27702,27756,43873,43927,44522,44576,45171,45225,45767,45821)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def split_decl(s):return re.split(r',\s*(?![^()]*\))',s)
def extract(source,name):
    m=re.search(rf'(?ims)^Subroutine Calculate{name}\(.*?^End Subroutine Calculate{name}\b[^\n]*',source)
    if not m:raise ValueError(name)
    s=m.group();flat=re.sub(r'&\s*\n\s*&?',' ',s)
    signature=re.search(r'^Subroutine \w+\((.*?)\)',flat,re.I)[1].split(',')
    args=[x.strip() for x in signature]; ins={};outs=[]
    for d in re.finditer(r'(?im)^(Real\(dp\)|Complex\(dp\)),\s*Intent\(\s*(in|out)\s*\)\s*::\s*([^\n]+)',flat):
        for item in split_decl(d[3].strip()):
            v=re.fullmatch(r'(\w+)(\(.*\))?',item.strip());key=v[1];dims=v[2] or ''
            if d[2].lower()=='out':outs.append(key)
            else:ins[key]=(d[1],dims)
    if set(args)-set(ins)-set(outs)-{'gt1','gt2','gt3','gt4','OnlySM'}:raise ValueError(args)
    return s,args,ins,outs

def run(cmd,cwd):
    r=subprocess.run(cmd,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(r.stdout[-6000:])
    return r.stdout

def make_driver(source):
    bodies=[];blocks=[];declarations={};outputs={}
    for name in ROUTINES:
        body,args,ins,outs=extract(source,name)
        if name=='Gamma2l':
            # Dipoles were independently validated earlier. Strip only OA2
            # updates and their integral temporaries; OA1 uses Monopole* only.
            if re.search(r'(?im)^\s*OA1[LR].*\bint[1-8]\b',body):raise ValueError('monopole depends on removed integrals')
            body=re.sub(r'(?m)^ *OA2lS[LR]=[^\n]*\n(?:^&[^\n]*\n)*','',body)
            body=re.sub(r'(?m)^ *int[1-8]=[^\n]*\n','',body)
            # OA2 outputs must be defined but are explicitly not evaluated.
            body=body.replace('OA1L=0._dp','OA2lSL=0._dp\nOA2lSR=0._dp\nOA1L=0._dp',1)
            outs=[x for x in outs if x.startswith('OA1')]
            for k in ('OA2lSL','OA2lSR'):declarations[k]=('Complex(dp)','')
        bodies.append(body);outputs[name]=outs
        for key,d in ins.items():
            if key in declarations and declarations[key]!=d:raise ValueError(key)
            declarations[key]=d
        for key in outs:declarations[key]=('Complex(dp)','')
        callargs=['2' if x=='gt1' else '1' if x in ('gt2','gt3','gt4') else '.false.' if x=='OnlySM' else x for x in args]
        blocks.extend(['Iname=1',f'Call Calculate{name}('+','.join(callargs)+')'])
        blocks.extend(f"Write(*,*) 'RESULT {name} {x} ',{x}" for x in outs)
    inputs={k:v for k,v in declarations.items() if not k.startswith('OA2l') and not any(k in o for o in outputs.values()) and not (k.endswith('2') and k[:-1] in declarations and k.startswith('M'))}
    fortran='''module audit_routines
use Control
use LoopFunctions
implicit none
real(dp) :: mf_l2(3)
contains
'''+ '\n'.join(bodies)+'\nend module\nprogram audit\nuse audit_routines\nimplicit none\nreal(dp) :: Q2,discard\n'
    fortran+='\n'.join(f'{typ} :: {k}{dims}' for k,(typ,dims) in declarations.items())+'\n'
    fortran+='Iname=1\ncall InitializeLoopFunctions()\nread(*,*) Q2\nread(*,*) mf_l2\n'
    fortran+='\n'.join(f'read(*,*) {k}' for k in inputs)+'\n'
    fortran+='\n'.join(f'{k}={k[:-1]}**2' for k in declarations if k.endswith('2') and k[:-1] in declarations and k.startswith('M'))+'\n'
    fortran+='discard=SetRenormalizationScale(Q2)\n'+'\n'.join(blocks)+'\nend program\n'
    return fortran,inputs,outputs

def parse_log(p):
    rows=dict(re.findall(r'ZEERG_SCALE_INPUT\s+(\w+)\s+([^\n]+)',p.read_text()))
    data={}
    for k,v in rows.items():
        if '(' in v:data[k]=np.array([complex(float(x),float(y)) for x,y in re.findall(r'\(\s*([^,]+),\s*([^\)]+)\)',v)])
        else:data[k]=np.array([float(x) for x in v.split()])
    return data

def ser(z):return [float(z.real),float(z.imag)]
def line(x):
    return ' '.join(f'({z.real:.17e},{z.imag:.17e})' if np.iscomplexobj(x) else f'{z:.17e}' for z in np.ravel(x))

def run_one(exe,inputs,data,scale,mode):
    fields=[]
    for k in inputs:
        if k not in data:raise ValueError(f'missing logged {k}')
        x=data[k].copy()
        if k in F_KEYS:x*=scale
        if mode=='pure_f':
            # Keep all gauge vertices except W-neutrino interactions; remove
            # all lepton neutral-scalar and charged-doublet Yukawas.
            if k.startswith(('cplcFeFehh','cplcFeFeAh','cplcFeFvVWm','cplFvFecVWm')) or k in ('cplFvFecHmR','cplcFeFvHmL'):x*=0
        fields.append(line(x))
    inp='\n'.join([str(91.1887**2),line(data['mf_l2']),*fields])+'\n'
    r=subprocess.run([str(exe)],cwd=exe.parent,input=inp,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
    msg=exe.parent/'fort.10'
    if msg.exists():
        warnings=msg.read_text(errors='replace')
        if 'Infrared singularity' in warnings or 'Numerical problem' in warnings:raise ValueError(warnings[-3000:])
        msg.unlink()
    result={f'{a}:{b}':complex(float(x),float(y)) for a,b,x,y in re.findall(r'RESULT\s+(\w+)\s+(\w+)\s+\(\s*([^,]+),\s*([^\)]+)\)',r.stdout)}
    if not result or not all(np.isfinite(z) for z in result.values()):raise ValueError('bad native output '+r.stdout[-3000:])
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,required=True);p.add_argument('--common',type=Path,required=True);p.add_argument('--scale',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    source=a.native/'Observables/FlavorKit_LFV_ZeeRG.f90'
    if sha(source)!=SRC_HASH:raise ValueError('unexpected generated LFV source')
    lines=source.read_text().splitlines(keepends=True)
    # Exact same previously validated analytic limit, in a temporary harness.
    for n in IR_SITES:
        l=lines[n-1];m=re.fullmatch(r'\s*int3=C0check\((mF12|mF22), (mF12|mF22), (mS12|mV12)\)\s*',l)
        if not m:raise ValueError(n)
        lines[n-1]=f'If (mF1.eq.0._dp.and.mF2.eq.0._dp.and.{m[3]}.gt.0._dp) Then\n int3=0._dp\nElse\n'+l+'End If\n'
    driver,inputs,outputs=make_driver(''.join(lines))
    out={'status':'NATIVE_SINGLET_POLYNOMIAL_DIAGNOSTIC_ONLY','source_sha256':sha(source),'library_sha256':{k:sha(a.common/'src'/k) for k in ('Control.F90','Mathematics.f90','LoopFunctions.f90')},'cross_scope':'Box4Lcross at 2,1,1,1 is diagnostic only; not called for mu3e by LowEnergy','cases':{}}
    with tempfile.TemporaryDirectory() as t:
        t=Path(t);(t/'driver.f90').write_text(driver)
        flags=['-O0','-ffree-line-length-none','-ffunction-sections','-fdata-sections']
        run(['gfortran','-c',*flags,*[str((a.common/'src'/k).resolve()) for k in ('Control.F90','Mathematics.f90','LoopFunctions.f90')]],t)
        run(['gfortran',*flags,'-Wl,--gc-sections','driver.f90','Control.o','Mathematics.o','LoopFunctions.o','-o','driver'],t)
        for bp in ('BP2_max_htaumu','BP5_baseline_median'):
            data=parse_log(a.scale/'lfv-scaletrace'/'nominal'/bp/'run.log')
            # F is rescaled only at vertices, not masses. All one-loop terms
            # are polynomials of degree <=4. Fit at O(10^3) artificial scaling
            # to avoid tiny differences in the physical F~1e-6 limit.
            # Direct physical result and a withheld scale are checked separately.
            s=1000.; xs=np.array([-2.,-1.,0.,1.,2.]);rs=[run_one(t/'driver',inputs,data,x*s,'full') for x in xs]
            exact=run_one(t/'driver',inputs,data,1.,'full');held=run_one(t/'driver',inputs,data,3*s,'full');pure=run_one(t/'driver',inputs,data,1.,'pure_f')
            rows={}
            for k in exact:
                c=np.linalg.solve(np.vander(xs,5,increasing=True),np.array([r[k] for r in rs]))
                physical=np.array([c[i]/s**i for i in range(5)])
                pred=sum(physical);heldpred=sum(c[i]*3**i for i in range(5))
                rows[k]={'F0':ser(physical[0]),'F1':ser(physical[1]),'F2':ser(physical[2]),'F3':ser(physical[3]),'F4':ser(physical[4]),'physical_delta':ser(sum(physical[1:])),'pure_f':ser(pure[k]),'native_full':ser(exact[k]),'physical_closure_abs':float(abs(pred-exact[k])),'withheld_closure_abs':float(abs(heldpred-held[k])),'fit_scale':s}
            out['cases'][bp]=rows
            print(bp,'max physical closure',max(v['physical_closure_abs'] for v in rows.values()),'max withheld closure',max(v['withheld_closure_abs'] for v in rows.values()))
    a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
