import json, math
from collections import defaultdict
from scipy.stats import binomtest
R = json.load(open('p25_results.json'))
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h
by = defaultdict(list)
for r in R: by[(r['variant'], r['group'])].append(r)
print('== frozen v1.1')
for g in ['3x1','3x2','4x1','4x2','5x1','5x2','dev_xor','dev_parity3','dev_adder2']:
    L = by[('frozen', g)]; k = sum(r['ok'] for r in L); lo, hi = wilson(k, len(L))
    ep = sorted(r['epochs'] for r in L if r['ok']); med = ep[len(ep)//2] if ep else None
    pacc = sum(r['hits']/r['N'] for r in L)/len(L)
    print(f'{g:12s} {k:2d}/{len(L)} = {k/len(L):.0%}  CI [{lo:.0%},{hi:.0%}]  median ep {med}  mean pattern acc {pacc:.1%}')
print('== ablations on n_in 3,4 (120 functions), paired vs frozen')
base = {(r['group'], r['f']): r['ok'] for r in R if r['variant']=='frozen' and r['group'][0] in '34'}
kb = sum(base.values())
for v in ['A1_nojitter','A2_const_jitter','A3_cell_rand','A4_seq_order','A5_shallow','A6_margin0','B1_reheat']:
    alt = {(r['group'], r['f']): r['ok'] for r in R if r['variant']==v}
    ka = sum(alt.values()); b = sum(base[x] and not alt[x] for x in base); c = sum(alt[x] and not base[x] for x in base)
    p = binomtest(b, b+c, 0.5).pvalue if b+c else 1.0
    per = ' '.join(f"{g}:{sum(alt[(g,f)] for f in range(30))}" for g in ['3x1','3x2','4x1','4x2'])
    print(f'{v:16s} {ka:3d}/120 vs frozen {kb}/120  lost {b} gained {c}  McNemar p={p:.2g}  [{per}]')
