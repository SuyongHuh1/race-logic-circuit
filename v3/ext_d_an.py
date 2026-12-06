import json, numpy as np
from scipy.stats import t as T, wilcoxon
R={}
for f in ('ext_d.jsonl','hw3_d.jsonl','s3d21.jsonl'):
    for r in map(json.loads,open(f)): R.setdefault(r['c'],{})[r['seed']]=r
B={'v3':R['dH_base'],'v15':R['dfin']}
def ci(A,Bs):
    s=sorted(set(A)&set(Bs)); dd=np.array([(A[k]['val']-Bs[k]['val'])*100 for k in s]); m=dd.mean(); h=T.ppf(.975,len(s)-1)*dd.std(ddof=1)/np.sqrt(len(s))
    return m,m-h,m+h,(wilcoxon(dd).pvalue if np.any(dd) else 1.0)
for v in ('E500','E2000','g2','g8','L644860','L12860','of8','of16','cr2'):
    for k in ('v3','v15'):
        c=f'x{k}_{v}'
        if c not in R: continue
        A=R[c]; m,lo,hi,p=ci(A,B[k]); line='%-14s %.2f  vs own base %+.2f [%+.2f,%+.2f] p=%.3f'%(c,100*np.mean([a['val'] for a in A.values()]),m,lo,hi,p)
        if k=='v3': m2,lo2,hi2,_=ci(A,B['v15']); line+=' | vs v1.5 base %+.2f [%+.2f,%+.2f]'%(m2,lo2,hi2)
        print(line, 'edges',next(iter(A.values()))['edges'], 'sf %.2fM'%(sum(a.get('sframes',0) for a in A.values())/1e6))
