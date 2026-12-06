"""Stage 7 (v3.0): ONE-TIME test-set evaluation, pre-registered in the doc (12-04 12:20).
digits: 500 held-out test images, board-verified nets v3.0 dv3s1-5 and v1.5 dfs1-5. MNIST: official 10k test, nets seeds 1-3 & 101-103 for both versions.
MLP baselines (digits h16, MNIST h6; val-grid hyper-parameters, seeds 100-106)."""
import sys, os, json, itertools, numpy as np
os.environ.update(dict(SIG0='8', SIG1='0.5', THETA='3', NMAX='127', NMIN='2', EVM='2'))
sys.path.insert(0, '.')
import dgray as d, mnist_size as M
from golden import GoldenNet
from digits import predict
from race_judge import out_times
from sklearn.neural_network import MLPClassifier
from scipy import stats
out = {}
def ci(diff):
    diff = np.asarray(diff, float); n = len(diff); m = diff.mean(); se = diff.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    return dict(mean=round(100 * m, 3), lo=round(100 * (m - t * se), 3), hi=round(100 * (m + t * se), 3), p=float(stats.ttest_1samp(diff, 0).pvalue))
# ---- digits
Xg = d.Xg(4); yt = d.y[d.te]; D = {}
for ver, pre in (('v3', 'dv3s'), ('v15', 'dfs')):
    acc, val = [], []
    for s in range(1, 6):
        e = json.load(open(f'fpga_runs/{pre}{s}/expected.json'))
        net = GoldenNet(64, 10, [80, 60], seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
        p, _ = predict(net, np.array(e['final']), Xg[d.te]); acc.append(float((p == yt).mean())); val.append(e['val_acc'])
    D[ver] = dict(test=acc, val=val, test_mean=float(np.mean(acc)), test_std=float(np.std(acc, ddof=1)), val_mean=float(np.mean(val)))
D['v3_minus_v15'] = ci(np.array(D['v3']['test']) - np.array(D['v15']['test']))
out['digits'] = D; print('digits', json.dumps(D), flush=True)
# ---- MNIST test data
def idx(p, off): return np.frombuffer(open(p, 'rb').read(), np.uint8)[off:]
Xt = idx(M.D + 't10k-images-idx3-ubyte', 16).reshape(-1, 28, 28).astype(np.int64); ytm = idx(M.D + 't10k-labels-idx1-ubyte', 8).astype(np.int64)
Lt = np.minimum(np.floor(Xt.reshape(-1, 14, 2, 14, 2).mean((2, 4)) / 16), 15).astype(np.int64).reshape(-1, 196); XT = 100000 + 400 + Lt
XA, yA = M.load(); XV, yV = XA[50000:60000], yA[50000:60000]
def mnet(seed):
    net = GoldenNet(196, 8, [80, 60], fan_in=6, seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
    rr = np.random.default_rng(seed + 5)
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 10, size=2)
        rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(5) for j in range(5) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
def finals(ver, seed):
    if ver == 'v3' and seed >= 101: e = json.load(open(f'fpga_runs/mv3s{seed}/expected.json')); return {k: e['classes'][k]['final'] for k in e['classes']}, 'board'
    if ver == 'v15' and seed <= 3: e = json.load(open(f'fpga_runs/mfs{seed}/expected.json')); return {k: e['classes'][k]['final'] for k in e['classes']}, 'board'
    return json.load(open(f'v3/s7m_{ver}_{seed}.json'))['finals'], 'sim'
def judge(net, F, X, y):
    TY, TN = [], []
    for k in range(10):
        T = out_times(net, np.array(F[str(k)]), X); TY.append(T[:, 0::2]); TN.append(T[:, 1::2])
    TY = np.stack(TY, 1); TN = np.stack(TN, 1); S = (TN - TY).sum(2); score = (TY < TN).sum(2); cand = score == score.max(1, keepdims=True)
    return dict(tie_low=float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == y).mean()), margin_sum=float((S.argmax(1) == y).mean()))
Mres = {}
for ver in ('v3', 'v15'):
    rows = []
    for s in (1, 2, 3, 101, 102, 103):
        F, src = finals(ver, s); net = mnet(s)
        rows.append(dict(seed=s, src=src, test=judge(net, F, XT, ytm), val=judge(net, F, XV, yV))); print(ver, rows[-1], flush=True)
    Mres[ver] = dict(rows=rows, test_tie_low_mean=float(np.mean([r['test']['tie_low'] for r in rows])), test_tie_low_std=float(np.std([r['test']['tie_low'] for r in rows], ddof=1)),
                     test_msum_mean=float(np.mean([r['test']['margin_sum'] for r in rows])), val_tie_low_mean=float(np.mean([r['val']['tie_low'] for r in rows])))
Mres['v3_minus_v15_tie_low'] = ci([a['test']['tie_low'] - b['test']['tie_low'] for a, b in zip(Mres['v3']['rows'], Mres['v15']['rows'])])
Mres['v3_minus_v15_margin_sum'] = ci([a['test']['margin_sum'] - b['test']['margin_sum'] for a, b in zip(Mres['v3']['rows'], Mres['v15']['rows'])])
out['mnist'] = Mres
# ---- MLP baselines
def mlp(Xtr, ytr, Xv, yv, Xte, yte, h):
    best = None
    for lr, a, ep in itertools.product([1e-3, 3e-3], [1e-4, 1e-3, 1e-2], [100, 300]):
        v = np.mean([MLPClassifier((h,), learning_rate_init=lr, alpha=a, max_iter=ep, random_state=s).fit(Xtr, ytr).score(Xv, yv) for s in range(3)])
        if best is None or v > best[0]: best = (v, lr, a, ep)
    _, lr, a, ep = best; te, va = [], []
    for s in range(100, 107):
        m = MLPClassifier((h,), learning_rate_init=lr, alpha=a, max_iter=ep, random_state=s).fit(Xtr, ytr); te.append(m.score(Xte, yte)); va.append(m.score(Xv, yv))
    return dict(h=h, lr=lr, alpha=a, epochs=ep, test=te, val=va, test_mean=float(np.mean(te)), test_std=float(np.std(te, ddof=1)), val_mean=float(np.mean(va)))
import warnings; warnings.filterwarnings('ignore')
Ld = np.asarray(d.I) / 15.0
out['mlp_digits'] = mlp(Ld[d.tr], d.y[d.tr], Ld[d.va], d.y[d.va], Ld[d.te], yt, 16)
rr = np.random.default_rng(7); tr = np.sort(rr.permutation(50000)[:4096]); Lm = (XA % 100) / 15.0
out['mlp_mnist'] = mlp(Lm[tr], yA[tr], Lm[50000:60000], yV, Lt / 15.0, ytm, 6)
json.dump(out, open('v3/test_v3.json', 'w'), indent=1); print('MLP', out['mlp_digits']['test_mean'], out['mlp_mnist']['test_mean'], flush=True)
