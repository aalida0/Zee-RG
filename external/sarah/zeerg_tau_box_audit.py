#!/usr/bin/env python3
"""Tau box topology audit. Keep native raw coefficients distinct from ordered L_eff.
Physical-scalar neutral ordered boxes independently integrated; crossed and
mixed gauge families isolated, not certified. No production import.
"""
import argparse,json,re,tempfile
from pathlib import Path
import numpy as np
import zeerg_singlet_native_audit as h
from zeerg_semileptonic_box_audit import integrals,arr,isolate
from zeerg_operator_sign_audit import g,PL,PR,eta,sigma
from zeerg_tau3l_tree_audit import CHANNELS, kallen, WIDTH
from zeerg_operator_sign_audit import spin,panels
K=1/(16*np.pi**2); CH='LR'; KEYS=[t+x+y for t in 'SVT' for x in CH for y in CH]

def neutral_ordered(data,I,J,B,C):
    """Two connected scalar pairings, first bilinear bar(J) I, second bar(B) C.
    Exchanged external graph not included: antisymmetrize in the amplitude.
    Return order1 (same scalar at both incoming vertices), order2 (opposite).
    """
    ms=[];L=[]
    for name,ids in [('hh',(0,1)),('Ah',(1,))]:
        for a in ids:
            ms.append(data['M'+name][a]);L.append({x:arr(data,'cplcFeFe'+name+x,2)[:,:,a] for x in CH})
    out=[dict.fromkeys(KEYS,0j) for _ in range(2)]
    for a,A in enumerate(ms):
        for b,M in enumerate(ms):
            for k,m in enumerate(data['MFe']):
                for n,mn in enumerate(data['MFe']):
                    Iv,Is=integrals(float(m*m),float(mn*mn),float(A*A),float(M*M))
                    for X,Xb in [('L','R'),('R','L')]:
                        lv=L[b][Xb][J,k]*L[a][X][k,I];ls=L[b][X][J,k]*L[a][X][k,I]
                        for Y,Yb in [('L','R'),('R','L')]:
                            # order1 same scalar at A,C: momenta opposite (positive vector)
                            # order2 opposite scalar at A,C: momenta same (negative vector)
                            out[0]['V'+X+Y]+=K/4*Iv*lv*L[b][Yb][B,n]*L[a][Y][n,C]
                            out[1]['V'+X+Y]-=K/4*Iv*lv*L[a][Yb][B,n]*L[b][Y][n,C]
                            out[0]['S'+X+Y]+=K*Is*ls*L[b][Y][B,n]*L[a][Y][n,C]
                            out[1]['S'+X+Y]+=K*Is*ls*L[a][Y][B,n]*L[b][Y][n,C]
    return out

def tensor(c):
    P={'L':PL,'R':PR}; out=np.zeros((4,4,4,4),complex)
    for X in CH:
        for Y in CH:
            out+=c['S'+X+Y]*np.einsum('ab,cd->abcd',P[X],P[Y])
            for mu in range(4):
                out+=c['V'+X+Y]*eta[mu]*np.einsum('ab,cd->abcd',g[mu]@P[X],g[mu]@P[Y])
                for nu in range(4):
                    out+=c['T'+X+Y]*eta[mu]*eta[nu]*np.einsum('ab,cd->abcd',sigma[mu,nu]@P[X],sigma[mu,nu]@P[Y])
    return out

def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1e-300))
def add(*rows):return {k:sum(r[k] for r in rows) for k in KEYS}
def sub(a,b):return {k:a[k]-b[k] for k in KEYS}
def neg(a):return {k:-v for k,v in a.items()}
def ser(c):return {k:h.ser(v) for k,v in c.items()}
def norm(c):return float(np.linalg.norm(list(c.values())))

def contact_rate(M,ml,channel,T,n=8):
    """Integrate a fully antisymmetrized ordered contact tensor; no further exchange."""
    m=np.asarray(ml)[list(channel)]/M;a,b,c=m
    xs,ws=panels((b+c)**2,(1-a)**2,n);acc=0.
    for x,w in zip(xs,ws):
        E1=(1-a*a-x)/(2*np.sqrt(x)); E3=(x+c*c-b*b)/(2*np.sqrt(x))
        k1=np.sqrt(max(0,kallen(1,a*a,x)))/(2*np.sqrt(x)); k3=np.sqrt(max(0,kallen(x,b*b,c*c)))/(2*np.sqrt(x))
        lo=a*a+c*c+2*(E1*E3-k1*k3);hi=a*a+c*c+2*(E1*E3+k1*k3)
        ys,wy=panels(lo,hi,n);s12=1+sum(m*m)-x-ys
        e1=(1+a*a-x)/2+0*ys;e2=(1+b*b-ys)/2;e3=(1+c*c-s12)/2
        pz=np.sqrt(np.maximum(0,e1*e1-a*a));pn=np.sqrt(np.maximum(0,e2*e2-b*b))
        co=np.clip((2*e1*e2-s12+a*a+b*b)/(2*pz*pn),-1,1);sn=np.sqrt(1-co*co)
        p1=np.stack([e1,0*ys,0*ys,pz],1);p2=np.stack([e2,pn*sn,0*ys,pn*co],1);p3=np.stack([e3,-pn*sn,0*ys,-pz-pn*co],1)
        pm=np.zeros_like(p1);pm[:,0]=1
        ua=spin(p1,a)[0].conj()@g[0];ub=spin(p2,b)[0].conj()@g[0];v=spin(p3,c)[1];ui=spin(pm,1.)[0]
        amp=np.einsum('nsa,nib,ntc,nud,abcd->nistu',ua,ui,ub,v,T,optimize=True)
        acc+=w*np.dot(wy,np.sum(abs(amp)**2,axis=(1,2,3,4)))
    return float(acc*M**5/((2*np.pi)**3*32)/2/(2 if channel[0]==channel[1] else 1)/WIDTH)

def charged_normal(data,I,J,B,C):
    """Direct ordered crossed-flow charged-scalar box, no exchanged Weyl pairing."""
    if np.any(data['MFv']):raise ValueError('massless neutrino limit required')
    li={x:arr(data,'cplFvFecHm'+x,3) for x in CH};lo={x:arr(data,'cplcFeFvHm'+x,3) for x in CH};ms=data['MHm'];out=dict.fromkeys(KEYS,0j)
    for a in (1,2):
        for b in (1,2):
            Iv,_=integrals(0.,0.,float(ms[a]**2),float(ms[b]**2))
            for X,Xb in [('L','R'),('R','L')]:
                lv=lo[Xb][J,:,b]@li[X][:,I,a]
                for Y,Yb in [('L','R'),('R','L')]:
                    out['V'+X+Y]-=K/4*Iv*lv*(lo[Yb][B,:,a]@li[Y][:,C,b])
    return out

def driver(source):
    # Separate physical diagram orders without altering original expressions.
    names=[];bodies=[]
    for original in ('Box4L','Box4Lcross'):
        b,*_=h.extract(source,original)
        starts=list(re.finditer(r'(?m)^ *! [^\n]+\nchargefactor[^\n]*\n! Generic diagram: (\w+),\s*InsertionOrder: (\d+)',b))
        end=b.index(' BO4lSLL'+('cross' if original.endswith('cross') else '')+'=oo16pi2*')
        assert len(starts)==b.count("Generic diagram:")
        for suffix,order in [('All',None),('One',1),('Two',2),('Three',3)]:
            name=original+suffix;names.append(name)
            if order is None:body=b
            else:
                body=b[:starts[0].start()]+''.join(b[m.start():starts[i+1].start() if i+1<len(starts) else end] for i,m in enumerate(starts) if int(m[2])==order)+b[end:]
            bodies.append(re.sub(r'\bCalculate'+original+r'\b','Calculate'+name,body))
    h.ROUTINES=tuple(names);f,inputs,outputs=h.make_driver('\n'.join(bodies))
    f=f.replace('real(dp) :: Q2,discard','real(dp) :: Q2,discard\ninteger :: zrga,zrgb,zrgc,zrgd')
    f=f.replace('read(*,*) Q2','read(*,*) zrga,zrgb,zrgc,zrgd\nread(*,*) Q2')
    f,n=re.subn(r'(Call Calculate\w+\()2,1,1,1,',r'\g<1>zrga,zrgb,zrgc,zrgd,',f);assert n==len(names)
    return f,inputs,outputs

def run_one(exe,inputs,data,idx):
    import subprocess
    inp='\n'.join([' '.join(map(str,idx)),str(91.1887**2),h.line(data['mf_l2']),*[h.line(data[k]) for k in inputs]])+'\n'
    r=subprocess.run([str(exe)],cwd=exe.parent,input=inp,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
    msg=exe.parent/'fort.10'
    if msg.exists():
        s=msg.read_text(errors='replace');msg.unlink()
        if 'Infrared singularity' in s or 'Numerical problem' in s:raise ValueError(s[-3000:])
    res={}
    for a,b,x,y in re.findall(r'RESULT\s+(\w+)\s+(\w+)\s+\(\s*([^,]+),\s*([^\)]+)\)',r.stdout):
        key=re.fullmatch(r'BO4l([SVT][LR][LR])(?:cross)?',b)[1];res.setdefault(a,{})[key]=complex(float(x),float(y))
    if len(res)!=8 or any(set(row)!=set(KEYS) or not np.all(np.isfinite(list(row.values()))) for row in res.values()):raise ValueError('incomplete or nonfinite '+r.stdout[-3000:])
    return res

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,required=True);p.add_argument('--common',type=Path,required=True);p.add_argument('--scale',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    path=a.native/'Observables/FlavorKit_LFV_ZeeRG.f90';assert h.sha(path)==h.SRC_HASH
    f,inputs,outputs=driver(path.read_text());log=json.loads((a.scale/'scale-comparison.json').read_text())['cases'];out={'status':'TAU_BOX_TOPOLOGY_DIAGNOSTIC_NOT_COMPLETE','source_sha256':h.sha(path),'common_sha256':{k:h.sha(a.common/'src'/k) for k in ('Control.F90','Mathematics.f90','LoopFunctions.f90')},'cases':{}}
    with tempfile.TemporaryDirectory() as t:
        t=Path(t);(t/'driver.f90').write_text(f);flags=['-O0','-ffree-line-length-none','-ffunction-sections','-fdata-sections'];h.run(['gfortran','-c',*flags,*[str((a.common/'src'/k).resolve()) for k in ('Control.F90','Mathematics.f90','LoopFunctions.f90')]],t);h.run(['gfortran',*flags,'-Wl,--gc-sections','driver.f90','Control.o','Mathematics.o','LoopFunctions.o','-o','driver'],t)
        for bp,row in log.items():
            data=h.parse_log(a.scale/'lfv-scaletrace'/'nominal'/bp/'run.log');out['cases'][bp]={}
            for mode,(J,B,C) in CHANNELS.items():
                idx=(3,J+1,C+1,B+1);prefix='Box4L' if J==B else 'Box4Lcross';stem='BO4l';tail='' if J==B else 'cross'
                raw=run_one(t/'driver',inputs,data,idx);neu=run_one(t/'driver',inputs,isolate(data,'neutral'),idx);ch=run_one(t/'driver',inputs,isolate(data,'charged'),idx)
                pred=neutral_ordered(data,2,J,B,C);exchange=neutral_ordered(data,2,B,J,C)
                r={}
                for s in ('One','Two'):
                    j=('One','Two').index(s);r[s]=rel(tensor(pred[j]),-tensor(neu['Box4L'+s]))
                # Box4L order3 is an exchanged order1 graph, Fierz-rearranged
                # to the direct bilinear basis. Test before antisymmetrization.
                r['Three_exchanged_order1_tensor']=rel(-tensor(exchange[0]).transpose(2,1,0,3),-tensor(neu['Box4LThree']))
                ref={k:complex(*row['coefficients'][f'{stem}{k}{tail}:'+','.join(map(str,idx))]['nominal']) for k in KEYS}
                rr=raw[prefix+'All'];nn=neu[prefix+'All'];cc=ch[prefix+'All'];rem=sub(sub(rr,nn),cc)
                rec={'index':idx,'native_selected_routine':prefix,'native_log_relative':rel(np.array(list(rr.values())),np.array(list(ref.values()))) if list(rr)==list(ref) else rel(np.array([rr[k] for k in KEYS]),np.array([ref[k] for k in KEYS])),'neutral_ordered_checks':r,'native_order_sum_relative':rel(tensor(rr),tensor(add(*(raw[prefix+s] for s in ('One','Two','Three'))))), 'native_raw_full':ser(rr),'native_raw_physical_neutral':ser(nn),'native_raw_physical_charged':ser(cc),'native_raw_remainder':ser(rem),'native_raw_norms':{'full':norm(rr),'neutral':norm(nn),'charged':norm(cc),'remainder':norm(rem)},'native_raw_orders':{s:ser(raw[prefix+s]) for s in ('One','Two','Three')},'independent_neutral_direct':ser(add(*pred)),'independent_neutral_exchange':ser(add(*exchange))}
                normal=charged_normal(data,2,J,B,C)
                normalx=charged_normal(data,2,B,J,C)
                rec['charged_normal_direct_check']=rel(tensor(normal),-tensor(ch['Box4LTwo']))
                if J==B and C!=J:
                    # No penguin contribution in this diagnostic. Use independent
                    # ordered neutral and ordinary charged-scalar terms only.
                    nt=tensor(add(*pred));xt=tensor(add(*exchange));T=nt-xt.transpose(2,1,0,3)
                    ct=tensor(normal)-tensor(normalx).transpose(2,1,0,3)
                    naive=-tensor(nn);naive=naive-naive.transpose(2,1,0,3)
                    rec['same_sign_contact_diagnostic']={'neutral_only_BR':contact_rate(data['MFe'][2],data['MFe'],(J,B,C),T),'neutral_only_BR_n10':contact_rate(data['MFe'][2],data['MFe'],(J,B,C),T,10),'neutral_plus_normal_charged_BR':contact_rate(data['MFe'][2],data['MFe'],(J,B,C),T+ct),'naive_raw_neutral_BR_NOT_VALIDATED':contact_rate(data['MFe'][2],data['MFe'],(J,B,C),naive),'naive_raw_vs_independent_antisymmetric_tensor_residual':rel(naive,T)}
                out['cases'][bp][mode]=rec;print(bp,mode,'closure',rec['native_log_relative'],r,'norms',rec['native_raw_norms'],flush=True)
    for bp,rows in out['cases'].items():
        for mode,rec in rows.items():
            if rec['native_log_relative']>1e-8 or rec['native_order_sum_relative']>1e-8 or max(rec['neutral_ordered_checks'][k] for k in ('One','Two'))>1e-7:raise ValueError((bp,mode,'ordered check failed'))
    with a.output.open('x') as file:json.dump(out,file,indent=2)
if __name__=='__main__':main()
