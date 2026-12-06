"""R10 diagnosis (pre-registered 23:45): digits design replicated on MNIST + error-rate-corrected diversity with bootstrap CIs."""
import json, sys, itertools, copy, warnings, numpy as np
from multiprocessing import Pool
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
import dgray as d, mnist_size as M, mnist_ovr2 as O
from golden import GoldenNet
from digits import onehot, predict
from fasthw import train_fast
X, y = M.load(); rr = np.random.default_rng(7); tr = np.sort(rr.permutation(50000)[:4096]); va = np.arange(50000, 60000)
def race_mnist(s):
    net = O.make([96, 60], 10, 12, 4, s, 7)
    f = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), 500)['final']
    p, Mg = predict(net, f, X[va]); return p, Mg.astype(float)
def race_digits(s):
    net = GoldenNet(64, 10, [96, 60], seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    Xg = d.Xg(4); f = train_fast(copy.deepcopy(net), Xg[d.tr], onehot(d.y[d.tr]), 1000)['final']
    p, Mg = predict(net, f, Xg[d.va]); return p, Mg.astype(float)
def mlp(Xtr, ytr, Xv, h, seeds, grid_seeds=3):
    best = None
    for lr, a, ep in itertools.product([1e-3, 3e-3], [1e-4, 1e-3, 1e-2], [100, 300]):
        v = np.mean([MLPClassifier((h,), learning_rate_init=lr, alpha=a, max_iter=ep, random_state=s).fit(Xtr, ytr).score(Xv[0], Xv[1]) for s in range(grid_seeds)])
        if best is None or v > best[0]: best = (v, lr, a, ep)
    _, lr, a, ep = best; P, S = [], []
    for s in seeds:
        m = MLPClassifier((h,), learning_rate_init=lr, alpha=a, max_iter=ep, random_state=s).fit(Xtr, ytr); P.append(m.predict(Xv[0])); S.append(m.predict_proba(Xv[0]))
    return P, S, dict(lr=lr, alpha=a, epochs=ep)
if __name__ == '__main__':
    with Pool(2) as pool:
        RM = pool.map(race_mnist, range(201, 208)); RD = pool.map(race_digits, range(101, 108))
    Lm = (X % 100) / 15.0; Ld = np.asarray(d.I) / 15.0
    MM = mlp(Lm[tr], y[tr], (Lm[va], y[va]), 6, range(100, 107))
    MD = mlp(Ld[d.tr], d.y[d.tr], (Ld[d.va], d.y[d.va]), 16, range(100, 107))
    np.savez('r10_diag.npz', rm_p=np.array([r[0] for r in RM]), rm_s=np.array([r[1] for r in RM]), rd_p=np.array([r[0] for r in RD]), rd_s=np.array([r[1] for r in RD]),
             mm_p=np.array(MM[0]), mm_s=np.array(MM[1]), md_p=np.array(MD[0]), md_s=np.array(MD[1]), yv_m=y[va], yv_d=d.y[d.va])
    json.dump(dict(mlp_mnist=MM[2], mlp_digits=MD[2]), open('r10_diag_cfg.json', 'w')); print('saved')
