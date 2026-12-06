import json,collections,numpy as np,sys
from scipy.stats import wilcoxon, binomtest
def load(fs):
    D=collections.defaultdict(dict)
    for f in fs:
        for l in open(f):
            if l.startswith('{'): r=json.loads(l); D[r['c']][(r['g'],r['f'])]=r
    return D
def rep(D,conds,ref):
    tabs=lambda k:k[0] not in('xor','par')
    for c in conds:
        d=D[c]; T=[r for k,r in d.items() if tabs(k)]
        x=[r for k,r in d.items() if k[0]=='xor']; p=[r for k,r in d.items() if k[0]=='par']
        s=f"{c:8} tab {sum(r['ok'] for r in T)}/{len(T)} med {np.median([r['epochs'] for r in T]):.0f} 7x2 {np.median([r['epochs'] for k,r in d.items() if k[0]=='7x2']):.1f} xor {sum(r['ok'] for r in x)}/{len(x)} par {sum(r['ok'] for r in p)}/{len(p)}"
        if c!=ref:
            K=[k for k in d if k in D[ref]]
            a=sum(d[k]['ok'] and not D[ref][k]['ok'] for k in K); b=sum(D[ref][k]['ok'] and not d[k]['ok'] for k in K)
            pm=binomtest(a,a+b).pvalue if a+b else 1
            KK=[k for k in K if tabs(k) and d[k]['ok'] and D[ref][k]['ok']]
            e1=np.array([d[k]['epochs'] for k in KK]); e0=np.array([D[ref][k]['epochs'] for k in KK])
            w=wilcoxon(e1,e0).pvalue if (e1!=e0).any() else 1
            KA=[k for k in K if d[k]['ok'] and D[ref][k]['ok']]
            a1=np.array([d[k]['epochs'] for k in KA]); a0=np.array([D[ref][k]['epochs'] for k in KA])
            wa=wilcoxon(a1,a0).pvalue if (a1!=a0).any() else 1
            s+=f" | vs {ref}: win:lose {a}:{b} p={pm:.3g}; table ep ratio(sum) {e1.sum()/e0.sum():.3f} p={w:.2g}; all-ok ep ratio {a1.sum()/a0.sum():.3f} p={wa:.2g}"
        print(s)
    fails={c:sorted(k for k,r in D[c].items() if not r['ok']) for c in conds}
    print('fails',fails)
print('== seen (cmp20 set)'); rep(load(['v3/cmp20.jsonl','v3/fa/seen.jsonl']),['v15esc','fin','min2','tstall','trup'],'v15esc')
print('== confirm set'); rep(load(['v3/fa/conf.jsonl']),['v15esc','fin','min2','tstall','trup'],'v15esc')
