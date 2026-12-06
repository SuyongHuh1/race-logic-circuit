import json,collections,numpy as np,sys
sys.path.insert(0,'v3'); from rstat import ci
from scipy import stats
from scipy.stats import wilcoxon
def dl(f):
    R=collections.defaultdict(dict)
    for l in open(f):
        if l.startswith('{'): r=json.loads(l); R[r['c']][r['seed']]=r
    return R
D=dl('v3/xgrid_d.jsonl')
Dref={r['seed']:r for r in (json.loads(l) for l in open('v3/s3d21.jsonl') if l.startswith('{')) if r['c']=='dfin'}
def tl(f):
    R=collections.defaultdict(dict)
    for l in open(f):
        if l.startswith('{'): r=json.loads(l); R[r['c']][(r['g'],r['f'])]=r
    return R
Tdev=tl('v3/xgrid_tdev.jsonl'); Tc=tl('v3/xgrid_tc.jsonl')
Rdev=tl('v3/L_dev.jsonl')['v21']; Rc=tl('v3/L_c.jsonl')['v21']
def dig(c):
    if c not in D or len(D[c])<15: return '   (pending)'
    S=sorted(Dref); v0=np.array([Dref[s]['val'] for s in S])*100; v=np.array([D[c][s]['val'] for s in S])*100; t=np.mean([D[c][s]['train'] for s in S])*100
    x=v-v0; m=x.mean(); se=x.std(ddof=1)/np.sqrt(15); q=stats.t.ppf(.975,14)
    ok='PASS' if m-q*se>-1.5 else 'fail'
    return f"{v.mean():6.2f} (tr {t:5.1f}) {m:+.2f} [{m-q*se:+.2f},{m+q*se:+.2f}] {ok}"
def tab(c,T,R):
    if c not in T or len(T[c])<len(R): return '(pending)'
    A=T[c]; K=list(R); n,b10,b01,d,lo,hi,p=ci({k:A[k] for k in K},{k:R[k] for k in K})
    tb=[k for k in K if k[0] not in('xor','par') and A[k]['ok'] and R[k]['ok']]
    ta=np.array([A[k]['epochs'] for k in tb]); tr=np.array([R[k]['epochs'] for k in tb]); w=wilcoxon(ta,tr).pvalue if (ta!=tr).any() else 1
    ratio=ta.sum()/tr.sum(); slow = (w<0.01 and ratio>=1.10)
    ok='PASS' if (lo>-3 and not slow) else 'fail'
    return f"{sum(r['ok'] for r in A.values())}/{len(A)} ({b10}:{b01}) ep x{ratio:.2f} {ok}"
print(f"{'cond':10} | digits val (vs dfin 94.46)                  | tables dev 330          | tables c 1070")
for b in ['v15','v20','v21','v22','E','F1']:
    for v in ['','_S','_R','_SR']:
        c='X_'+b+v
        print(f"{b+v:10} | {dig(c):44} | {tab(c,Tdev,Rdev):23} | {tab(c,Tc,Rc)}")
