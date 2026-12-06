import numpy as np, itertools
Z=np.load('r10_diag.npz')
def L(f): q=np.load(f); return q['p'],q['s']
def metrics(P,S,y,race=True):
    C=P==y[None]; n=len(P); single=C.mean(); oracle=C.any(0).mean()
    sc=(S.sum(0).argmax(1)==y).mean()
    dis=np.mean([(C[i]!=C[j]).mean() for i,j in itertools.combinations(range(n),2)])       # disagreement
    df=np.mean([((~C[i])&(~C[j])).mean() for i,j in itertools.combinations(range(n),2)])   # double fault
    k=C.sum(0)  # members right per image
    hist=np.bincount(k,minlength=n+1)/len(y)
    # ensemble accuracy split by how many members right
    win={m: (((S.sum(0).argmax(1)==y))[k==m].mean() if (k==m).any() else np.nan) for m in range(n+1)}
    return dict(single=single,oracle=oracle,ens=sc,gain=sc-single,head=oracle-single,realized=(sc-single)/(oracle-single),dis=dis,dfault=df,err=1-single), hist, win
for task,yk,groups in (('digits','yv_d',[('race v3','ext_ensd_dH_base.npz'),('race v1.5','ext_ensd_dfin.npz'),('MLP',('md_p','md_s'))]),
                       ('MNIST','yv_m',[('race v3','ext_ensm_mV3p_nR_201.npz'),('race v1.5','ext_ensm_mX_v15_R_201.npz'),('MLP',('mm_p','mm_s'))])):
    y=Z[yk]
    for name,src in groups:
        P,S=(Z[src[0]],Z[src[1]]) if isinstance(src,tuple) else L(src)
        m,h,w=metrics(P,S,y)
        print(task,'%-9s'%name,' '.join('%s %.3f'%(a,b) for a,b in m.items()))
        print('    frac imgs with k/7 right:',' '.join('%d:%.3f'%(i,v) for i,v in enumerate(h)),' | ens acc by k:',' '.join('%d:%.2f'%(i,v) for i,v in w.items() if not np.isnan(v)))
