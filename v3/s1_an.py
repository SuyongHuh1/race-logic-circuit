import json, math, numpy as np, sys
from scipy.stats import binomtest, wilcoxon
f = sys.argv[1] if len(sys.argv) > 1 else 'v3/s1.jsonl'
R = [json.loads(l) for l in open(f) if l.startswith('{')]
by = {}
for r in R: by.setdefault(r['c'], {})[(r['g'], r['f'])] = r
B = by['base']
def wil(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
def ci(a, b):
    S = sorted(set(a) & set(b)); n = len(S)
    A = sum(a[s]['ok'] and b[s]['ok'] for s in S); b10 = sum(a[s]['ok'] and not b[s]['ok'] for s in S); b01 = sum(b[s]['ok'] and not a[s]['ok'] for s in S); C = n - A - b10 - b01
    pa, pb = (A + b10) / n, (A + b01) / n; l1, u1 = wil(A + b10, n); l2, u2 = wil(A + b01, n)
    den = math.sqrt((A + b10) * (C + b01) * (A + b01) * (C + b10)); phi = 0 if den == 0 else (A * C - b10 * b01) / den
    d = pa - pb
    lo = d - math.sqrt(max(0, (pa - l1) ** 2 - 2 * phi * (pa - l1) * (u2 - pb) + (u2 - pb) ** 2))
    hi = d + math.sqrt(max(0, (u1 - pa) ** 2 - 2 * phi * (u1 - pa) * (pb - l2) + (pb - l2) ** 2))
    p = binomtest(b10, b10 + b01).pvalue if b10 + b01 else 1.0
    return n, b10, b01, 100 * d, 100 * lo, 100 * hi, p
groups = ['3x1', '4x1', '4x2', '5x1', '5x2']
print(f"{'cond':12s} {'succ':>8s} " + ' '.join(f'{g:>5s}' for g in groups) + "  alt_only base_only  diff%p   95%CI          McNemar_p  med_ep(both)  Wilcoxon_p  edges")
for c in by:
    a = by[c]; S = sorted(set(a) & set(B))
    n, b10, b01, d, lo, hi, p = ci(a, B)
    gs = ' '.join(f"{sum(a[k]['ok'] for k in a if k[0]==g):5d}" for g in groups)
    both = [s for s in S if a[s]['ok'] and B[s]['ok']]
    ea = [a[s]['epochs'] for s in both]; eb = [B[s]['epochs'] for s in both]
    try: wp = wilcoxon(ea, eb).pvalue if c != 'base' else float('nan')
    except Exception: wp = float('nan')
    print(f"{c:12s} {sum(a[s]['ok'] for s in a):4d}/{len(a):3d} {gs}  {b10:8d} {b01:9d} {d:+7.1f}  [{lo:+6.1f},{hi:+6.1f}]  {p:9.2g}  {np.median(ea):6.0f}/{np.median(eb):6.0f}  {wp:9.2g}  {np.mean([a[s]['edges'] for s in a]):7.0f}")
for c in ('base', 'nmax127', 'nmax255'):
    if c in by:
        a = by[c]
        print(c, 'dmax max', max(r['dmax'] for r in a.values()), 'd99 median/max', np.median([r['d99'] for r in a.values()]), max(r['d99'] for r in a.values()),
              'frac at lower bound %.4f' % (sum(r['dlo'] for r in a.values()) / sum(r['nd'] for r in a.values())), 'frac at upper bound %.4f' % (sum(r['dhi'] for r in a.values()) / sum(r['nd'] for r in a.values())))
