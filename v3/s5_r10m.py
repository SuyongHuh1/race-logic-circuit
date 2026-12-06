"""R10 on MNIST: the three board-trained OvR systems (seeds 1-3, board delays = simulator) vs three MLP 196-54-10 (R2 config). Val only."""
import json, itertools, warnings, numpy as np, mn_rtl, mnist_size as M
from race_judge import out_times
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
X, y = M.load(); va = np.arange(50000, 60000); yv = y[va]
r = np.random.default_rng(7); tr = np.sort(r.permutation(50000)[:4096])
RP, RS = [], []
for s, tag in ((1, 'm14s1'), (2, 'm14s2'), (3, 'm14s3')):
    mn_rtl.SEED = s; net = mn_rtl.make_net(); e = json.load(open(f'fpga_runs/{tag}/expected.json'))
    T = [out_times(net, np.array(e['classes'][str(k)]['final']), X[va]) for k in range(10)]
    S = np.stack([(t[:, 1::2] - t[:, 0::2]).sum(1) for t in T], 1).astype(float); RS.append(S); RP.append(S.argmax(1))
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
out = dict(race=st(RP, RS), mlp=st(MP, MS)); print(json.dumps(out)); json.dump(out, open('v3/s5_r10m.json', 'w'))
