"""R2 (pre-registered, doc section S): MNIST baselines at the race net's budget.
Same data as the race OvR net: 14x14, 4-bit levels, train 4096 (perm seed 7), val = train images 50000-59999.
Hyperparameters chosen on val (mean of 3 seeds); the chosen config is evaluated ONCE on the official test set."""
import json, itertools, warnings, numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import mnist_size as M
warnings.filterwarnings('ignore', category=ConvergenceWarning)
X, y = M.load(); L = (X % 100).astype(np.float64) / 15.0
r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); va = np.arange(50000, 60000)
Xt_raw = M.idx(M.D + 't10k-images-idx3-ubyte', 16).reshape(-1, 28, 28).astype(np.int64)
yt = M.idx(M.D + 't10k-labels-idx1-ubyte', 8).astype(np.int64)
Lt = np.minimum(np.floor(Xt_raw.reshape(-1, 14, 2, 14, 2).mean((2, 4)) / 16), 15).reshape(-1, 196) / 15.0
Xtr, ytr, Xva, yva = L[tr], y[tr], L[va], y[va]

def q8(m):
    """symmetric per-layer 8-bit weight quantisation (biases too), in place on a copy"""
    import copy; m = copy.deepcopy(m)
    for k in range(len(m.coefs_)):
        for arr in (m.coefs_[k], m.intercepts_[k]):
            s = np.abs(arr).max() / 127 or 1.0; arr[...] = np.round(arr / s) * s
    return m

def mlp(h, lr, a, ep, seed):
    return MLPClassifier((h,), learning_rate_init=lr, alpha=a, max_iter=ep, batch_size=64, random_state=seed).fit(Xtr, ytr)
GRID = list(itertools.product([1e-3, 3e-3], [1e-4, 1e-3, 1e-2], [60, 200]))
out = {}
def params(h): return 196 * h + h + 10 * h + 10
for name, h in [('mlp_196_54_10', 54), ('mlp_196_256_10_ref', 256), ('mlp_196_5_10_member', 5)]:
    best = None
    for lr, a, ep in GRID:
        v = np.mean([mlp(h, lr, a, ep, s).score(Xva, yva) for s in range(3)])
        if best is None or v > best[0]: best = (v, lr, a, ep)
    v, lr, a, ep = best
    ms = [mlp(h, lr, a, ep, s) for s in range(3)]
    out[name] = dict(params=params(h), lr=lr, alpha=a, epochs=ep, val=round(float(v), 4),
                     val_q8=round(float(np.mean([q8(m).score(Xva, yva) for m in ms])), 4),
                     test=round(float(np.mean([m.score(Lt, yt) for m in ms])), 4),
                     test_q8=round(float(np.mean([q8(m).score(Lt, yt) for m in ms])), 4))
    print(name, out[name], flush=True)
    if h == 5:   # ensemble of 10 members, prob averaging, 3 ensemble repeats with disjoint seeds
        ev, et = [], []
        for rep in range(3):
            E = [mlp(5, lr, a, ep, 100 + 10 * rep + k) for k in range(10)]
            ev.append((np.mean([m.predict_proba(Xva) for m in E], 0).argmax(1) == yva).mean())
            et.append((np.mean([m.predict_proba(Lt) for m in E], 0).argmax(1) == yt).mean())
        out['mlp_ens10_196_5_10'] = dict(params=10 * params(5), val=round(float(np.mean(ev)), 4), test=round(float(np.mean(et)), 4))
        print('ens10', out['mlp_ens10_196_5_10'], flush=True)
best = None
for C in [0.01, 0.1, 1.0, 10.0]:
    v = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr).score(Xva, yva)
    if best is None or v > best[0]: best = (v, C)
lg = LogisticRegression(C=best[1], max_iter=2000).fit(Xtr, ytr)
out['logistic'] = dict(params=1970, C=best[1], val=round(float(best[0]), 4), test=round(float(lg.score(Lt, yt)), 4))
print('logistic', out['logistic'], flush=True)
json.dump(out, open('r2_results.json', 'w'), indent=1)
