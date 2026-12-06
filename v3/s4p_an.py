import json,sys,collections,numpy as np
from scipy.stats import wilcoxon, fisher_exact
d=collections.defaultdict(dict)
for l in open('./v3/s4p.jsonl'):
    if l.startswith('{'): r=json.loads(l); d[(r['c'],r['task'])][r['seed']]=r
for p in sys.argv[1:]:
    a,b=p.split(':')
    for t in ['xor','parity3']:
        A,B=d[(a,t)],d[(b,t)]; s=sorted(set(A)&set(B))
        if not s: continue
        oa=sum(A[i]['ok'] for i in s); ob=sum(B[i]['ok'] for i in s)
        ea=[A[i]['stop'] for i in s]; eb=[B[i]['stop'] for i in s]
        try: wp=wilcoxon(ea,eb).pvalue
        except Exception: wp=1.0
        fp=fisher_exact([[oa,len(s)-oa],[ob,len(s)-ob]])[1]
        print(f"{a:>12} vs {b:<9} {t:7} n={len(s)} ok {oa}/{ob} Fp={fp:.2g} | med stop {np.median(ea):.0f}/{np.median(eb):.0f} Wp={wp:.2g} | edges {A[s[0]]['edges']}/{B[s[0]]['edges']}")
