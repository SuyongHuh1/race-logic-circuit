"""V7-c (pre-registered 12-06 03:56): s5_r10m.py on the v3.0 board-trained OvR systems (mv3s101-103, board delays = simulator) vs three MLP 196-54-10 (R2 config). Val only."""
import sys; sys.path.insert(0, ".")
import os; os.environ.update(dict(SIG0='8', SIG1='0.5', THETA='3', NMAX='127', NMIN='2', EVM='2'))   # same as v3/test_v3.py
import json, itertools, warnings, numpy as np, mnist_size as M
from golden import GoldenNet
from race_judge import out_times
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
X, y = M.load(); va = np.arange(50000, 60000); yv = y[va]
r = np.random.default_rng(7); tr = np.sort(r.permutation(50000)[:4096])
RP, RS, RV = [], [], []
def mnet(seed):   # identical to v3/test_v3.py mnet (v3.0 MNIST OvR class net)
    net = GoldenNet(196, 8, [80, 60], fan_in=6, seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
    rr = np.random.default_rng(seed + 5)
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 10, size=2)
        rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(5) for j in range(5) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
for s in (101, 102, 103):
    net = mnet(s); e = json.load(open(f'fpga_runs/mv3s{s}/expected.json'))
    T = [out_times(net, np.array(e['classes'][str(k)]['final']), X[va]) for k in range(10)]
    S = np.stack([(t[:, 1::2] - t[:, 0::2]).sum(1) for t in T], 1).astype(float); RS.append(S); RP.append(S.argmax(1))
    TY = np.stack([t[:, 0::2] for t in T], 1); TN = np.stack([t[:, 1::2] for t in T], 1); sc = (TY < TN).sum(2)   # hardware pair vote, ties -> lowest class
    RV.append(np.where(sc == sc.max(1, keepdims=True), np.arange(10)[None, :], 99).argmin(1))
cfg = json.load(open('r2_results.json'))['mlp_196_54_10']; L = (X % 100) / 15.0
MP, MS = [], []
for s in range(3):
    m = MLPClassifier((54,), learning_rate_init=cfg['lr'], alpha=cfg['alpha'], max_iter=cfg['epochs'], batch_size=64, random_state=s).fit(L[tr], y[tr])
    MP.append(m.predict(L[va])); MS.append(m.predict_proba(L[va]))
def st(P, S):
    W = [p != yv for p in P]
    jac = [(W[i] & W[j]).sum() / (W[i] | W[j]).sum() for i, j in itertools.combinations(range(3), 2)]
    soft = np.mean([s_ / np.abs(s_).max() for s_ in S], 0).argmax(1)
    vote = np.array([np.bincount(c, minlength=10) for c in np.stack(P, 1)]).argmax(1)
    return dict(single=[round(float(1 - w.mean()), 4) for w in W], err_jaccard=round(float(np.mean(jac)), 3),
                vote3=round(float((vote == yv).mean()), 4), soft3=round(float((soft == yv).mean()), 4))
# race = margin-sum decision; race_pairvote = hardware pair vote (primary metric)
out = dict(race=st(RP, RS), race_pairvote=st(RV, RS), mlp=st(MP, MS)); print(json.dumps(out)); json.dump(out, open('v3/s5_r10m_v3.json', 'w'))
