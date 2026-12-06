"""V7 analysis: paired differences vs v3.0 baseline (digits dV3p_nR = dH_base in s3d21.jsonl; MNIST mV3p_nR in s3m21.jsonl)."""
import json, sys, numpy as np
from scipy import stats
def jl(p): return [json.loads(l) for l in open(p) if l.startswith('{')]
def ci(d):
    d = np.asarray(d); m = d.mean(); h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(n=len(d), mean=round(100 * m, 2), ci=[round(100 * (m - h), 2), round(100 * (m + h), 2)], p=float(stats.ttest_1samp(d, 0).pvalue))
out = {}
B = {r['seed']: r['val'] for r in jl('v3/s3d21.jsonl') if r['c'] == 'dV3p_nR'}
for c in ('dH_LF', 'dH_noS'):
    R = {r['seed']: r['val'] for r in jl(f'v3/v7_{c}.jsonl')}
    ks = sorted(set(B) & set(R)); out[c] = dict(acc=round(100 * np.mean([R[k] for k in ks]), 2), base=round(100 * np.mean([B[k] for k in ks]), 2), diff=ci([R[k] - B[k] for k in ks]))
import os
if os.path.exists('v3/v7_mH_LF.jsonl'):
    MB = {r['seed']: r for r in jl('v3/s3m21.jsonl') if r['c'] == 'mV3p_nR'}
    MR = {r['seed']: r for r in jl('v3/v7_mH_LF.jsonl')}
    ks = sorted(set(MB) & set(MR))
    if ks:
        out['mH_LF'] = {m: dict(acc=round(100 * np.mean([MR[k][m] for k in ks]), 2), base=round(100 * np.mean([MB[k][m] for k in ks]), 2), diff=ci([MR[k][m] - MB[k][m] for k in ks])) for m in ('tie_low', 'margin_sum')}
print(json.dumps(out, indent=1)); json.dump(out, open('v3/v7_an.json', 'w'), indent=1)
