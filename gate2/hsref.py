"""HiggsSignals reference: chi2 of the SM-like prediction (all couplings of h at their SM values, no other states) at the model's h mass,
with the same dataset and tool as the gate (gate2/hcoll.py).  The gate accepts a point if chi2_HS - HSREF <= 3.84."""
import os, sys, numpy as np
_R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _R); sys.path.insert(0, _R + '/gate1')
import Higgs.predictions as HP, Higgs.signals as HS
_D = os.environ.get('ZEE_DATA')
_s = HS.Signals(os.environ.get('ZEE_HSDATA', os.path.join(_D, 'hsdataset') if _D else '/tmp/hsdataset'))


def sm_like_chi2(mh):
    p = HP.Predictions(); h = p.addParticle(HP.NeutralScalar('h', 'even')); h.setMass(float(mh))
    cc = HP.NeutralEffectiveCouplings(); cc.tt = cc.bb = cc.cc = cc.ss = cc.ZZ = cc.WW = cc.tautau = cc.mumu = cc.gg = cc.gamgam = cc.Zgam = 1.0
    HP.effectiveCouplingInput(h, cc, reference=HP.ReferenceModel.SMHiggsEW)
    return float(_s(p))


if __name__ == '__main__':
    from zee import M_HIGGS
    for m in (125.5, 125.25, 125.13, 125.09): print(m, round(sm_like_chi2(m), 4))
    print('model h mass', M_HIGGS, '->', round(sm_like_chi2(M_HIGGS), 4))
