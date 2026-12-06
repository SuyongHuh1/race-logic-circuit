"""A3 discrete check: outside the near-tie event N_e, T(n+1_e)-T(n) == 1{e in causal path to output}.
N_e is checked only at e's cell and at the children of every cell whose time moves (forward causal chain from e)."""
import numpy as np
from lib import make, forward, causal_path
def rank_gap(arr, m, theta):
    o=sorted(range(len(arr)),key=lambda q:(arr[q],q)); r=o.index(m)+1
    if r<theta: return arr[o[theta-1]]-arr[m]<=1
    if r==theta: return len(arr)>theta and arr[o[theta]]-arr[m]<=1
    return False
rng=np.random.default_rng(3); rows=[]
for theta in (1,2,3):
  for trial in range(20):
    J=int(rng.integers(1,5)); L=make(rng,[6,5,4,3],4,2,12); x=rng.integers(0,6,6)
    l=int(rng.integers(len(L))); c=int(rng.integers(L[l][1].shape[0])); s=int(rng.integers(4))
    N=5000; ds=0; p=0; near=0
    for _ in range(N):
        xi=[rng.integers(0,J+1,size=d.shape) for _,d in L]
        t,C=forward(L,x,xi,theta); on=(l,c,s) in causal_path(L,C,0); p+=on
        xi2=[a.copy() for a in xi]; xi2[l][c,s]+=1
        t2,_=forward(L,x,xi2,theta); d=t2[-1][0]-t[-1][0]; ds+=d
        par,dly=L[l]; arr=t[l][par[c]]+dly[c]+xi[l][c]
        nt=rank_gap(arr,s,theta)
        moving=[(l+1,c)] if C[l][c]==s else []          # (layer index in t, cell) whose time moves by +1
        while moving and not nt:
            nxt=[]
            for (lt,cell) in moving:
                if lt>=len(t)-1: continue
                parN,dlyN=L[lt]
                for u in range(parN.shape[0]):
                    for q in range(parN.shape[1]):
                        if parN[u,q]!=cell: continue
                        a=t[lt][parN[u]]+dlyN[u]+xi[lt][u]
                        if rank_gap(a,q,theta): nt=True
                        if C[lt][u]==q: nxt.append((lt+1,u))
            moving=nxt
        near+=nt
        if not nt: assert d==on, (d,on)
    rows.append((theta,J,ds/N,p/N,near/N))
import json; json.dump(rows, open("a3_rows.json","w"))
r=np.array([q[2:] for q in rows])
print('max |Delta-P|',np.abs(r[:,0]-r[:,1]).max().round(4),' all <= P(N_e):',bool((np.abs(r[:,0]-r[:,1])<=r[:,2]+1e-12).all()))
print('mean P(N_e)',r[:,2].mean().round(3),'median',np.median(r[:,2]).round(3),' corr(Delta,P)',np.corrcoef(r[:,0],r[:,1])[0,1].round(4))
