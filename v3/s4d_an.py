import json, numpy as np, sys
from scipy.stats import ttest_rel
R=[json.loads(l) for l in open(sys.argv[1] if len(sys.argv)>1 else 'v3/s4d.jsonl') if l.startswith('{')]
by={}
for r in R: by.setdefault(r['c'],{})[r['seed']]=r
B=by['base']
for c,a in by.items():
    S=sorted(set(a)&set(B))
    if len(S)<7: print(c,'incomplete',len(S)); continue
    dv=[a[s]['val']-B[s]['val'] for s in S]; dm=[a[s]['marg']-B[s]['marg'] for s in S]
    pv=ttest_rel([a[s]['val'] for s in S],[B[s]['val'] for s in S]).pvalue if c!='base' else float('nan')
    pm=ttest_rel([a[s]['marg'] for s in S],[B[s]['marg'] for s in S]).pvalue if c!='base' else float('nan')
    print(f"{c:9s} val {100*np.mean([a[s]['val'] for s in S]):.2f}±{100*np.std([a[s]['val'] for s in S],ddof=1):.2f} diff {100*np.mean(dv):+.2f} (sd {100*np.std(dv,ddof=1):.2f}) p={pv:.3f} | marg {100*np.mean([a[s]['marg'] for s in S]):.2f} diff {100*np.mean(dm):+.2f} p={pm:.3f} | train {100*np.mean([a[s]['train'] for s in S]):.1f}")
