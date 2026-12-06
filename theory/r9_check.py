"""R9 check: (a) lower bound for P(path in causal tree) under general theta; (b) zero condition (deterministic interval bound)."""
import numpy as np, itertools, json, sys
from lib import make, forward, causal_path
def bounds(L, x, J):
    """nominal (jitter 0) times t0 and depth D per layer; Lemma: t0 <= t <= t0 + J*D"""
    t0,_=forward(L,x,[np.zeros_like(d) for _,d in L],theta)
    return t0
res=[]; rng=np.random.default_rng(1)
for theta in (1,2,3):
  for trial in range(60):
    widths=[6,5,5,4]; fan=4; J=int(rng.integers(1,6))
    L=make(rng,widths,fan,nmin=2,nmax=12); x=rng.integers(0,8,size=widths[0])
    # pick a random path: start edge at layer 0 (d=0) into cell of layer1 ... to output cell 0
    # build path backwards from output 0 choosing random slots
    path=[]; cell=0
    for l in range(len(L)-1,-1,-1):
        s=int(rng.integers(fan)); path.append((l,cell,s)); cell=L[l][0][cell,s]
    path=path[::-1]
    t0=bounds(L,x,J)
    # ---- MC estimate
    N=20000; hit=0
    for _ in range(N):
        xi=[rng.integers(0,J+1,size=d.shape) for _,d in L]
        t,C=forward(L,x,xi,theta)
        if all(C[l][c]==s for l,c,s in path): hit+=1
    p=hit/N
    # ---- (b) zero condition via interval bounds: t(u) in [t0(u), t0(u)+J*D(u)], D(u)=layer index
    zero=False
    # path-edge interval along the path: arrival interval of path edge at layer l
    for (l,c,s) in path:
        par,dly=L[l]; lo=t0[l][par[c]]+dly[c]; hi=lo+J*l+J        # arrival = t(src)+n+xi, t(src) in [t0, t0+J*l]
        P_lo,P_hi=lo[s],hi[s]
        others=[k for k in range(fan) if k!=s]
        sure_before=sum(1 for k in others if hi[k]<P_lo)         # strictly before for sure
        can_before=sum(1 for k in others if lo[k]<=P_hi)
        if sure_before>theta-1 or can_before<theta-1: zero=True
    # ---- (a) constructive lower bound (path starts at layer 0 => d=0): enumerate path jitters, count robust others choices
    h=len(path); lb=0.0
    for pj in itertools.product(range(J+1),repeat=h):
        prob=(1/(J+1))**h; S=x[L[0][0][path[0][1],path[0][2]]]+0.0
        for k,(l,c,s) in enumerate(path):
            par,dly=L[l]; S=S+dly[c,s]+pj[k]                    # path arrival exact (d=0, path cells forced)
            others=[q for q in range(fan) if q!=s]
            comp=[];rival=[]
            for q in others:
                a0=t0[l][par[c,q]]+dly[c,q]; spread=J*l           # source time in [t0, t0+J*l]
                ncomp=sum(1 for z in range(J+1) if a0+z+spread<S or (a0+z+spread==S and q<s))
                nriv=sum(1 for z in range(J+1) if a0+z>S or (a0+z==S and q>s))
                comp.append(ncomp/(J+1)); rival.append(nriv/(J+1))
            # choose best set of theta-1 companions (max product) -- exact over subsets
            best=0.0
            for A in itertools.combinations(range(len(others)),theta-1):
                v=np.prod([comp[i] for i in A])*np.prod([rival[i] for i in range(len(others)) if i not in A])
                best=max(best,v)
            prob*=best
            if prob==0: break
        lb+=prob
    res.append(dict(theta=theta,J=J,p=p,lb=lb,zero=zero))
ok_lb=all(r['lb']<=r['p']+3*np.sqrt(max(r['p'],1e-4)*(1-r['p'])/20000)+1e-9 for r in res)
ok_zero=all((r['p']==0) for r in res if r['zero'])
print('trials',len(res),'lb<=p (MC tol)',ok_lb,'zero-cond => p==0',ok_zero)
print('zero-cond fired',sum(r['zero'] for r in res),'p>0 count',sum(r['p']>0 for r in res),'lb>0 count',sum(r['lb']>0 for r in res))
print('p>0 but lb==0',sum((r['p']>0) and r['lb']==0 for r in res),'p==0 but zero not fired',sum((r['p']==0) and not r['zero'] for r in res))
json.dump(res,open('r9_check.json','w'))
