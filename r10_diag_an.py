import json, itertools, numpy as np
Z = np.load('r10_diag.npz'); rng = np.random.default_rng(0)
def metrics(P, S, yv, idx=None):
    if idx is not None: P = P[:, idx]; S = S[:, idx]; yv = yv[idx]
    W = (P != yv[None]).astype(float); n = W.shape[0]; p = W.mean(1)
    jac, exc, kap = [], [], []
    for i, j in itertools.combinations(range(n), 2):
        both = (W[i] * W[j]).mean(); either = ((W[i] + W[j]) > 0).mean()
        jac.append(both / max(either, 1e-9)); exc.append(both / max(p[i] * p[j], 1e-9))
        po = (W[i] == W[j]).mean(); pe = p[i] * p[j] + (1 - p[i]) * (1 - p[j]); kap.append((po - pe) / max(1 - pe, 1e-9))
    Sn = S / np.abs(S).max(axis=(1, 2), keepdims=True); soft = (Sn.mean(0).argmax(1) == yv).mean()
    return dict(single=1 - p.mean(), jaccard=np.mean(jac), coerr_ratio=np.mean(exc), kappa=np.mean(kap), ens=soft, gain=soft - (1 - p.mean()))
out = {}
for task, a, b, yk in (('digits', 'rd', 'md', 'yv_d'), ('mnist', 'rm', 'mm', 'yv_m')):
    yv = Z[yk]; N = len(yv)
    R = metrics(Z[a + '_p'], Z[a + '_s'], yv); Mm = metrics(Z[b + '_p'], Z[b + '_s'], yv)
    B = {k: [] for k in ('kappa', 'gain', 'coerr_ratio')}
    for _ in range(2000):
        ix = rng.integers(0, N, N); r = metrics(Z[a + '_p'], Z[a + '_s'], yv, ix); m = metrics(Z[b + '_p'], Z[b + '_s'], yv, ix)
        for k in B: B[k].append(r[k] - m[k])
    ci = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in B.items()}
    out[task] = dict(race={k: round(float(v), 4) for k, v in R.items()}, mlp={k: round(float(v), 4) for k, v in Mm.items()}, diff_ci_race_minus_mlp=ci, n_images=N)
print(json.dumps(out, indent=1)); json.dump(out, open('r10_diag.json', 'w'))
