"""Z2 baselines: MLP 578-18-10 on (a) same first-event encoding (no event = 61 ticks), (b) event-count image; (c) logistic regression.
Grid on validation (3 seeds mean), then 7 seeds (100-106) test once. Usage: python nm/nm_mlp.py <enc E1|E2|E3|count> <val|test> <out>"""
import sys, json, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.argv += []
ENC, MODE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
def feats(d):
    if ENC == 'count': return np.log1p(d['C'].astype(float))
    import importlib.util
    T = (d['F3'] if ENC == 'E2' else d['F']).astype(np.int64) * 8
    span = 105000 if ENC == 'E2' else 315000
    tk = np.where(T >= 65535 * 8, 61, np.minimum(60, T * 60 // span)).astype(float)
    if ENC == 'E3':
        C = d['C'].astype(np.int64)
        for i in range(len(C)):
            nz = C[i][C[i] > 0]; thr = np.median(nz) if len(nz) else 0
            tk[i][C[i] < thr] = 61
    if ENC == 'E4': return np.concatenate([61.0 - tk, np.where(tk == 61, 61.0, 1.0 + tk)], 1)   # rail B early(=large) when no/late event
    return 61.0 - tk          # earlier event -> larger feature, none -> 0
tr = np.load('./nm/nm_train.npz'); X = feats(tr); y = tr['y'].astype(int)
r = np.random.default_rng(7); perm = r.permutation(50000); itr = np.sort(perm[:4096]); iva = np.arange(50000, 60000)
mu, sd = X[itr].mean(0), X[itr].std(0) + 1e-6; Z = (X - mu) / sd
h = 18 if ENC not in ('E2', 'E4') else max(1, round(10320 / (X.shape[1] + 10)))
grid = [(lr, a, it) for lr in (1e-3, 3e-3) for a in (1e-4, 1e-3, 1e-2) for it in (100, 300)]
def fit(lr, a, it, s):
    return MLPClassifier((h,), learning_rate_init=lr, alpha=a, max_iter=it, random_state=s).fit(Z[itr], y[itr])
if MODE == 'val':
    res = []
    for g in grid:
        acc = np.mean([fit(*g, s).score(Z[iva], y[iva]) for s in (100, 101, 102)]); res.append((acc, g))
    best = max(res)
    lr_res = max((LogisticRegression(C=c, max_iter=2000).fit(Z[itr], y[itr]).score(Z[iva], y[iva]), c) for c in (0.01, 0.1, 1.0))
    open(OUT, 'a').write(json.dumps(dict(enc=ENC, h=h, params=int(X.shape[1] * h + h + h * 10 + 10), best_val=best[0], best=best[1], logreg_val=lr_res[0], logreg_C=lr_res[1])) + '\n')
else:
    sel = [json.loads(l) for l in open(OUT.replace('test', 'val'))]; sel = [q for q in sel if q['enc'] == ENC][-1]
    te = np.load('./nm/nm_test.npz'); Zt = (feats(te) - mu) / sd; yt = te['y'].astype(int)
    accs = [fit(*sel['best'], s).score(Zt, yt) for s in range(100, 107)]
    lrt = LogisticRegression(C=sel['logreg_C'], max_iter=2000).fit(Z[itr], y[itr]).score(Zt, yt)
    open(OUT, 'a').write(json.dumps(dict(enc=ENC, h=sel['h'], test_mean=float(np.mean(accs)), test_sd=float(np.std(accs, ddof=1)), accs=accs, logreg_test=lrt)) + '\n')
