"""R10 (pre-registered, doc T): error diversity of race nets vs equal-edge MLPs on digits (val)."""
import json, itertools, copy, warnings, numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
import dgray as d
from golden import GoldenNet
from digits import onehot, predict
from fasthw import train_fast
warnings.filterwarnings('ignore', category=ConvergenceWarning)
X = d.Xg(4); yv = d.y[d.va]; S = range(101, 108)
RP, RM = [], []
for s in S:
    net = GoldenNet(64, 10, [96, 60], seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    f = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), 1000)['final']
    p, M = predict(net, f, X[d.va]); RP.append(p); RM.append(M.astype(float))
Xs = X[:, :] if X.ndim == 2 else X
L = (np.asarray(d.I) / 15.0)          # same pixels as the race input (4-bit levels)
best = None
for lr, a, ep in itertools.product([1e-3, 3e-3], [1e-4, 1e-3, 1e-2], [100, 300]):
    v = np.mean([MLPClassifier((16,), learning_rate_init=lr, alpha=a, max_iter=ep, random_state=s).fit(L[d.tr], d.y[d.tr]).score(L[d.va], yv) for s in range(3)])
    if best is None or v > best[0]: best = (v, lr, a, ep)
_, lr, a, ep = best
MP, MPr = [], []
for s in S:
    m = MLPClassifier((16,), learning_rate_init=lr, alpha=a, max_iter=ep, random_state=s).fit(L[d.tr], d.y[d.tr])
    MP.append(m.predict(L[d.va])); MPr.append(m.predict_proba(L[d.va]))
def stats(P, Sc):
    W = [p != yv for p in P]; acc = [1 - w.mean() for w in W]
    jac = [(W[i] & W[j]).sum() / max((W[i] | W[j]).sum(), 1) for i, j in itertools.combinations(range(len(W)), 2)]
    vote = np.array([np.bincount(col, minlength=10) for col in np.stack(P, 1)]).argmax(1)
    soft = np.mean([s_ / np.abs(s_).max() for s_ in Sc], 0).argmax(1)
    return dict(single=round(float(np.mean(acc)), 4), single_sd=round(float(np.std(acc)), 4), err_jaccard=round(float(np.mean(jac)), 3),
                vote=round(float((vote == yv).mean()), 4), soft=round(float((soft == yv).mean()), 4))
out = dict(race=stats(RP, RM), mlp=stats(MP, MPr), mlp_cfg=dict(h=16, params=64 * 16 + 16 + 160 + 10, lr=lr, alpha=a, epochs=ep), race_edges=1176)
print(json.dumps(out, indent=1)); json.dump(out, open('r10.json', 'w'))
