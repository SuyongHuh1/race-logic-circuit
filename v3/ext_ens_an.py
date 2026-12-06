"""E1 analysis: diversity of race v3.0 / v1.5 members vs MLP members (r10_diag.npz), digits and MNIST, bootstrap 2000."""
import json, itertools, numpy as np
Z = np.load('./r10_diag.npz')
def load(task, cond, s0=None):
    f = f'./v3/ext_ensd_{cond}.npz' if task == 'd' else f'./v3/ext_ensm_{cond}_{s0}.npz'
    q = np.load(f); return q['p'], q['s']
def kappa(a, b):
    po = (a == b).mean(); pa, pb = a.mean(), b.mean(); pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 0.0
def stats(P, S, y, idx=None, race=True, fast=False):
    if idx is not None: P = P[:, idx]; S = S[:, idx]; y = y[idx]
    C = P == y[None, :]; n = len(P)
    if fast:
        Sn = S / np.maximum(np.abs(S).max(axis=(1, 2), keepdims=True), 1e-9) if race else S
        single = C.mean(1).mean(); sc = (Sn.sum(0).argmax(1) == y).mean()
        return dict(kappa=np.mean([kappa(C[i], C[j]) for i, j in itertools.combinations(range(n), 2)]), score=sc, gain=sc - single)
    jac = np.mean([((~C[i]) & (~C[j])).sum() / max(((~C[i]) | (~C[j])).sum(), 1) for i, j in itertools.combinations(range(n), 2)])
    kap = np.mean([kappa(C[i], C[j]) for i, j in itertools.combinations(range(n), 2)])
    vote = np.array([np.bincount(col, minlength=10) for col in P.T]).argmax(1)
    if race: Sn = S / np.maximum(np.abs(S).max(axis=(1, 2), keepdims=True), 1e-9)
    else: Sn = S
    sc = Sn.sum(0).argmax(1)
    single = C.mean(1).mean()
    return dict(single=single, jac=jac, kappa=kap, vote=(vote == y).mean(), score=(sc == y).mean(), gain=(sc == y).mean() - single)
out = {}
for task, conds, ml, y in (('d', ('dH_base', 'dfin'), ('md_p', 'md_s'), Z['yv_d']), ('m', ('mV3p_nR', 'mX_v15_R'), ('mm_p', 'mm_s'), Z['yv_m'])):
    G = {c: load(task, c, 201) for c in conds}; G['mlp'] = (Z[ml[0]], Z[ml[1]])
    for k, (P, S) in G.items():
        out[(task, k)] = stats(P, S, y, race=(k != 'mlp'))
        print(task, k, {a: round(float(v), 4) for a, v in out[(task, k)].items()})
    rng = np.random.default_rng(0); N = len(y); B = {}
    for b in range(2000):
        idx = rng.integers(0, N, N); r = {k: stats(*G[k], y, idx, race=(k != 'mlp'), fast=True) for k in G}
        for a, bb in ((conds[0], 'mlp'), (conds[1], 'mlp'), (conds[0], conds[1])):
            for met in ('kappa', 'gain', 'score'):
                B.setdefault((a, bb, met), []).append(r[a][met] - r[bb][met])
    for key, v in B.items():
        lo, hi = np.percentile(v, [2.5, 97.5]); print(task, '%s - %s %s: %+.4f [%+.4f, %+.4f]' % (key[0], key[1], key[2], np.mean(v), lo, hi))
