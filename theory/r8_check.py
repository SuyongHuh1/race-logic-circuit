"""R8: k-decision lists via fixed AND hidden cells + Theorem-2 output layer (LTD only). Check mistakes <= 2(S+1)(K+1)."""
import numpy as np, itertools
def run(n,k,K,seed,eta=1.0,steps=6000,jit=0.0,adv=False):
    rng=np.random.default_rng(seed)
    lits=[(i,v) for i in range(n) for v in (0,1)]
    conj=[c for r in range(1,k+1) for c in itertools.combinations(lits,r) if len({i for i,_ in c})==r]
    S=len(conj)
    tests=rng.choice(S,K,replace=False); labels=rng.integers(0,2,K); default=int(rng.integers(0,2))
    T=(K+2)*eta+0.5; d0=1.0; d=np.full((2,S+1),d0); mist=0
    for _ in range(steps):
        x=rng.integers(0,2,n)
        act=np.array([all(x[i]==v for i,v in c) for c in conj]+[True])   # AND cell = theta-th(=all) of literal rails
        y=default
        for tt,lab in zip(tests,labels):
            if act[tt]: y=int(lab); break
        A=np.where(act,0.0,T)
        a=A[None,:]+d+(rng.uniform(-jit,jit,d.shape) if jit else 0)
        # adversarial-ish tie break: random among equal minima
        j=[int(rng.choice(np.flatnonzero(a[r]==a[r].min()))) for r in (0,1)]
        t=[a[r,j[r]] for r in (0,1)]
        pred=1 if t[1]<t[0] else (0 if t[0]<t[1] else int(rng.integers(2)))
        if pred!=y:
            mist+=1; d[pred,j[pred]]+=eta
            if adv: d[y,j[y]]=max(0.0,d[y,j[y]]-eta)   # V3: also advance the correct rail's cause
    return mist,2*(S+1)*(K+1),S
import sys, json
ADV='adv' in sys.argv
worst=0; allok=True; nviol=0; nrun=0; maxm=0; rows=[]
for (n,k,K) in [(4,1,3),(5,2,4),(6,2,6),(5,3,5),(6,3,8)]:
    for seed in range(8):
        for jit in (0.0,0.45):
            m,b,S=run(n,k,K,seed,jit=jit,adv=ADV); allok&= m<=b; worst=max(worst,m/b); nviol+=int(m>b); nrun+=1; maxm=max(maxm,m)
            rows.append(dict(n=n,k=k,K=K,seed=seed,jit=jit,mistakes=int(m),bound=int(b)))
    print(n,k,K,'S',S,'bound',b,'last mistakes',m)
print('adv' if ADV else 'ltd-only','runs',nrun,'violations',nviol,'all within bound',allok,'max ratio',round(worst,3),'max mistakes',maxm)
import os; _D=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(_D,'..','tools')); import prov
fn=os.path.join(_D,'r8_adv.json' if ADV else 'r8_ltd.json')   # ltd-only output saved since the 12-06 audit follow-up
json.dump(rows,open(fn,'w'),indent=1); prov.write(fn)
