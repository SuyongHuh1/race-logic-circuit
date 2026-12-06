import numpy as np, itertools, sys
Z=np.load('r10_diag.npz'); y=Z['yv_d']
def load(c): q=np.load(f'ext_ensd_{c}.npz'); return q['p'],q['s']
G={'old_v1x_[96,60]':(Z['rd_p'],Z['rd_s']),'v15_[80,60]':load('dfin'),'v3_[80,60]':load('dH_base')}
for extra in sys.argv[1:]: G[extra]=load(extra)
def norm(S,how):
    if how=='maxabs': return S/np.maximum(np.abs(S).max(axis=(1,2),keepdims=True),1e-9)
    if how=='std': return (S-S.mean(axis=(1,2),keepdims=True))/S.std(axis=(1,2),keepdims=True)
    if how=='raw': return S
    if how=='clip12': return np.clip(S,-12,12)
    if how=='rank': return np.argsort(np.argsort(S,axis=2),axis=2).astype(float)
    if how=='top1': return (S==S.max(2,keepdims=True)).astype(float)
for k,(P,S) in G.items():
    C=P==y[None]; single=C.mean()
    oracle=C.any(0).mean(); allwrong=(~C).all(0).sum()
    res={h:round(100*((norm(S,h).sum(0).argmax(1))==y).mean(),2) for h in ('raw','maxabs','std','clip12','rank','top1')}
    # margin stats: true-class margin (true - best other) per net
    tr=S[:,np.arange(len(y)),y]; o=S.copy(); o[:,np.arange(len(y)),y]=-1e9; G2=tr-o.max(2)
    mx=np.abs(S).max(axis=(1,2))
    print(k,'single %.2f oracle %.2f (no net right: %d imgs)'%(100*single,100*oracle,allwrong), res)
    print('   per-net max|margin|', mx.round(0), ' median gap correct %.1f wrong %.1f'%(np.median(G2[C]),np.median(G2[~C])), ' p90|S| %.1f'%np.percentile(np.abs(S),90))
