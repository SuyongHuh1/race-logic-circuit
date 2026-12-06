import sys, os, json, math, collections
os.environ.update(EMAB='4', EMAS='2', NUMBA_DISABLE_JIT='1', EVM='2', TLATE='120', GMAX='1', NMAX='127', TOKMODE='2', TOKK='3', TOKA='0.2', TOKMIN='2', TSTALL='200')
sys.path[:0]=['v3/fa','.','v2']
import numpy as np, fasthw_s2_tr2 as F
from golden import GoldenNet
from v12test import tables
SP=json.load(open('v3/spec_st1v21.json'))
T=tables(seed=20261203, groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=3000)
for it in T:
    if (it['g'],it['f']) not in (('5x1',25),('5x2',28)): continue
    w=SP['w']; L=[w+(w//2)*(it['nout']-1)]*(math.ceil(math.log2(it['nin']))+1)
    net=GoldenNet(it['nin'],it['nout'],L,fan_in=SP['fan'],theta_choices=tuple(SP['th']),seed=it['seed'],n_init=tuple(SP['n_init']),skip=False,disjoint_out=True)
    F.TR.clear(); r=F.train_s2(net,it['X'],it['Y'],1500,margin=SP['M'],nseed=it['seed'],rmode=1,order=1,Q=2,accw=2)
    t=F.TR; print(it['g'],it['f'],'N',r['N'],r['ok'],r['epochs'])
    print('  last 1000 (k,emai,etok,boost) top:',collections.Counter((x[1],x[2],x[3],x[5]) for x in t[500:]).most_common(5),'hits',collections.Counter(x[4] for x in t[500:]).most_common(2))
