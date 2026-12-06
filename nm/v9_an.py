"""V9 analysis: N-MNIST v1.5 vs v3.0 (E1, seeds 101-106), paired by seed; validation and official test."""
import json, numpy as np
from scipy import stats
def jl(p): return [json.loads(l) for l in open(p) if l.startswith('{')]
A = {r['seed']: r for r in jl('nm/test.jsonl') if r['enc'] == 'E1'}; B = {r['seed']: r for r in jl('nm/v15_test.jsonl')}
ks = sorted(set(A) & set(B)); out = dict(seeds=ks)
for m in ('tie_low', 'margin_sum', 'test_tie_low', 'test_margin_sum'):
    a = np.array([A[k][m] for k in ks]); b = np.array([B[k][m] for k in ks]); d = a - b
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    out[m] = dict(v3_mean=round(100 * a.mean(), 2), v3_sd=round(100 * a.std(ddof=1), 2), v15_mean=round(100 * b.mean(), 2), v15_sd=round(100 * b.std(ddof=1), 2),
                  v3_minus_v15=round(100 * d.mean(), 2), ci=[round(100 * (d.mean() - h), 2), round(100 * (d.mean() + h), 2)], p_t=float(stats.ttest_1samp(d, 0).pvalue))
print(json.dumps(out, indent=1)); json.dump(out, open('nm/v9_an.json', 'w'), indent=1)
