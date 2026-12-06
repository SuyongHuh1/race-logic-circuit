import json,sys,numpy as np
from scipy import stats
f=sys.argv[1]; ref=sys.argv[2]; conds=sys.argv[3].split(',')
R={}
for l in open(f):
    if l.startswith('{'): r=json.loads(l); R.setdefault(r['c'],{})[r['seed']]=r
def row(c):
    d=R[c]; v=np.array([d[s]['val'] for s in sorted(d)])*100; t=np.array([d[s]['train'] for s in sorted(d)])*100
    b=np.mean([d[s].get('boost',0) for s in d]); return v,t,b
v0,t0,_=row(ref); print(f"{ref:8} val {v0.mean():.2f}±{v0.std(ddof=1):.2f} train {t0.mean():.2f}")
for c in conds:
    v,t,b=row(c); d=v-v0; m=d.mean(); se=d.std(ddof=1)/np.sqrt(len(d)); q=stats.t.ppf(.975,len(d)-1); p=stats.ttest_rel(v,v0).pvalue
    print(f"{c:8} val {v.mean():.2f}±{v.std(ddof=1):.2f} train {t.mean():.2f} | diff {m:+.2f} [{m-q*se:+.2f},{m+q*se:+.2f}] p={p:.3g} | boost eps mean {b:.0f}")
