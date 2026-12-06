import json, sys, numpy as np
sys.argv += ['v3/s1c.jsonl'] if len(sys.argv) < 2 else []
exec(open('v3/s1_an.py').read().split("groups = ")[0].replace("B = by['base']","").replace("R = [json.loads(l) for l in open(f) if l.startswith('{')]", "R = [json.loads(l) for l in open(f) if l.startswith('{')]\n"))
groups = ['3x1','4x1','4x2','5x1','5x2','6x1','6x2']
pairs = [tuple(p.split(':')) for p in sys.argv[2:]]
for a_, b_ in pairs:
    a, b = by[a_], by[b_]; n, b10, b01, d, lo, hi, p = ci(a, b)
    both = [s for s in a if a[s]['ok'] and b[s]['ok']]
    from scipy.stats import wilcoxon
    try: wp = wilcoxon([a[s]['epochs'] for s in both], [b[s]['epochs'] for s in both]).pvalue
    except Exception: wp = float('nan')
    print(f"{a_:>14s} vs {b_:<14s} succ {sum(r['ok'] for r in a.values())}/{len(a)} vs {sum(r['ok'] for r in b.values())}/{len(b)} | by group " +
          ' '.join(f"{g}:{sum(a[k]['ok'] for k in a if k[0]==g)}/{sum(b[k]['ok'] for k in b if k[0]==g)}" for g in groups) +
          f" | a_only {b10} b_only {b01} diff {d:+.1f} [{lo:+.1f},{hi:+.1f}] p={p:.2g} | med ep {np.median([a[s]['epochs'] for s in both]):.0f}/{np.median([b[s]['epochs'] for s in both]):.0f} Wp={wp:.2g} | edges {np.mean([r.get('edges',0) for r in a.values()]):.0f}/{np.mean([r.get('edges',0) for r in b.values()]):.0f}")
