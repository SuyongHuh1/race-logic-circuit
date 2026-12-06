import json,sys,collections,numpy as np
from scipy import stats
d=collections.defaultdict(dict)
for l in open(sys.argv[1]):
    if l.startswith('{'): r=json.loads(l); d[r['c']][r['seed']]=r
for p in sys.argv[2:]:
    a,b=p.split(':'); s=sorted(set(d[a])&set(d[b]))
    if len(s)<2: print(p,'n',len(s)); continue
    x=np.array([d[a][i]['tie_low'] for i in s]); y=np.array([d[b][i]['tie_low'] for i in s]); dd=x-y
    ci=stats.t.interval(.95,len(s)-1,loc=dd.mean(),scale=dd.std(ddof=1)/np.sqrt(len(s)))
    ms=lambda c:100*np.mean([d[c][i]['margin_sum'] for i in s])
    print(f"{a:>11} vs {b:<6} n={len(s)} tie_low {100*x.mean():.2f}±{100*x.std(ddof=1):.2f} vs {100*y.mean():.2f}±{100*y.std(ddof=1):.2f} diff {100*dd.mean():+.2f} [{100*ci[0]:+.2f},{100*ci[1]:+.2f}] p={stats.ttest_rel(x,y).pvalue:.3g} | msum {ms(a):.2f}/{ms(b):.2f} edges {d[a][s[0]]['edges']}/{d[b][s[0]]['edges']}")
