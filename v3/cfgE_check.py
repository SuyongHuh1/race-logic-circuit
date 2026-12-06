"""Audit follow-up (12-06): configuration E (SI S8) from v3/ext_ensm_mV3p_nR_301.npz (30 multi-class v3.0 nets, seeds 301-330; three sets of ten).
Ensemble = argmax of the sum of per-network max-normalised scores (as in v3/s5_r10m.py 'soft'); validation 50000-59999."""
import sys, json, numpy as np
sys.path.insert(0, '.'); import mnist_size as M, mnist_ovr2 as O
X, y = M.load(); yv = y[50000:60000]; out = {}
for c in ('mV3p_nR', 'mX_v15_R'):
    z = np.load(f'v3/ext_ensm_{c}_301.npz'); s = z['s']
    sets = [float(((s[g * 10:(g + 1) * 10] / np.abs(s[g * 10:(g + 1) * 10]).max((1, 2), keepdims=True)).sum(0).argmax(1) == yv).mean()) for g in range(3)]
    raw = [float((s[g * 10:(g + 1) * 10].sum(0).argmax(1) == yv).mean()) for g in range(3)]
    out[c] = dict(seeds=[int(z['seeds'][0]), int(z['seeds'][-1])], sets_maxnorm=sets, mean_maxnorm=float(np.mean(sets)), sets_rawsum=raw, mean_rawsum=float(np.mean(raw)), single_mean=float((z['p'] == yv).mean()))
src = open('v3/s3m21.py').read(); ns = {}; exec(src[:src.index('cond, seed, outp')], ns); cfg = ns['C']['mV3p_nR']
out['edges_per_net'] = int(sum(len(q) for q in O.make(cfg['L'], 10, cfg['ofan'], cfg['oth'], 301, cfg['rf']).src)); out['edges_per_ensemble'] = 10 * out['edges_per_net']
O_ = [json.loads(l) for l in open('v3/s3m21.jsonl') if l.startswith('{')]
out['ovr_mV3p_nR_margin_sum_mean'] = float(np.mean([r['margin_sum'] for r in O_ if r['c'] == 'mV3p_nR']))
print(json.dumps(out, indent=1)); json.dump(out, open('v3/cfgE_check.json', 'w'), indent=1)
