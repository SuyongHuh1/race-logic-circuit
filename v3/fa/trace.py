import sys, os, json, math
os.environ.update(EMAB='6', EMAS='2', NUMBA_DISABLE_JIT='1', EVM='2', TLATE='120', GMAX='1', NMAX='127', TOKMODE='2', TOKK='3', TOKA='0.2', TOKMIN=os.environ.get('TOKMIN','2'))
sys.path[:0]=['v3/fa','.','v2']
import numpy as np, fasthw_s2_tr as F
from golden import GoldenNet
from racesim import task
SP=json.load(open('v3/spec_st1v2.json'))
X,Y=task('xor'); X=np.asarray(X); Y=np.asarray(Y)
out={}
for s in map(int, sys.argv[1].split(',')):
    net=GoldenNet(X.shape[1],Y.shape[1],[24,24],fan_in=SP['fan'],theta_choices=tuple(SP['th']),seed=s,n_init=tuple(SP['n_init']),skip=False,disjoint_out=True)
    F.TR.clear()
    r=F.train_s2(net,X,Y,int(os.environ.get('EP',1500)),margin=SP['M'],nseed=s,rmode=1,order=1,Q=2,accw=2)
    out[s]=dict(ok=r['ok'],ep=r['epochs'],tr=[t[:5] for t in F.TR])
    print(s,r['ok'],r['epochs'],flush=True)
json.dump(out,open(sys.argv[2],'w'))
