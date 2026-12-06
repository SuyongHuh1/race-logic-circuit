import sys, os, json, collections
tk,seed,S=sys.argv[1],int(sys.argv[2]),sys.argv[3]
os.environ.update(EMAB='4', EMAS='2', NUMBA_DISABLE_JIT='1', EVM='2', TLATE='120', GMAX='1', NMAX='127', TOKMODE='2', TOKK='3', TOKA='0.2', TOKMIN='2', TSTALL=S)
sys.path[:0]=['v3/fa','.','v2']
import numpy as np, fasthw_s2_tr3 as F
from golden import GoldenNet
from racesim import task
SP=json.load(open('v3/spec_st1v21.json'))
X,Y=task(tk); X=np.asarray(X); Y=np.asarray(Y); L=[24,24] if tk=='xor' else [24,24,24]
net=GoldenNet(X.shape[1],Y.shape[1],L,fan_in=SP['fan'],theta_choices=tuple(SP['th']),seed=seed,n_init=tuple(SP['n_init']),skip=False,disjoint_out=True)
r=F.train_s2(net,X,Y,int(sys.argv[4]),margin=SP['M'],nseed=seed,rmode=1,order=1,Q=2,accw=2)
t=F.TR; print(tk,seed,'S',S,r['ok'],r['epochs'])
print(' first boost ep', next((x[0] for x in t if x[5]),None), 'tmin path', sorted(set((x[6]) for x in t)))
print(' after 1000 (k,etok,boost,tmin):',collections.Counter((x[1],x[3],x[5],x[6]) for x in t[1000:]).most_common(6),'hits',collections.Counter(x[4] for x in t[1000:]).most_common(3))
