"""Section U (pre-registered 00:12): MNIST config E = 10 small multi-class race nets per ensemble, 3 ensembles; vs MLP 196-6-10 x10."""
import json, copy, warnings, numpy as np
from multiprocessing import Pool
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
import mnist_size as M, mnist_ovr2 as O
from digits import onehot, predict
from fasthw import train_fast
X, y = M.load(); rr = np.random.default_rng(7); tr = np.sort(rr.permutation(50000)[:4096]); va = np.arange(50000, 60000); yv = y[va]
def race(s):
    net = O.make([96, 60], 10, 12, 4, s, 7)
    f = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), 500)
    _, Mg = predict(net, f['final'], X[va]); return s, Mg.astype(np.int64), sum(len(q) for q in net.src)
if __name__ == '__main__':
    with Pool(2) as p:
        R = sorted(p.map(race, range(301, 331)))
    Ms = np.array([r[1] for r in R]); print("edges per net", set(r[2] for r in R), flush=True)
    cfg = json.load(open('r10_diag_cfg.json'))['mlp_mnist']; L = (X % 100) / 15.0
    MP = np.array([MLPClassifier((6,), learning_rate_init=cfg['lr'], alpha=cfg['alpha'], max_iter=cfg['epochs'], random_state=s)
                   .fit(L[tr], y[tr]).predict_proba(L[va]) for s in range(400, 430)])
    np.savez('u_ens.npz', race=Ms, mlp=MP, yv=yv)
    def ens(S, vote):
        if vote:
            P = S.argmax(2); C = np.array([np.bincount(c, minlength=10) for c in P.T]); return float((C.argmax(1) == yv).mean())
        return float(((S / np.abs(S).max(axis=(1, 2), keepdims=True)).sum(0).argmax(1) == yv).mean())
    out = dict(race_single=float((Ms.argmax(2) == yv[None]).mean()), mlp_single=float((MP.argmax(2) == yv[None]).mean()),
               race_soft=[ens(Ms[10*i:10*i+10], False) for i in range(3)], race_vote=[ens(Ms[10*i:10*i+10], True) for i in range(3)],
               mlp_soft=[ens(MP[10*i:10*i+10], False) for i in range(3)], mlp_vote=[ens(MP[10*i:10*i+10], True) for i in range(3)])
    print(json.dumps(out, indent=1)); json.dump(out, open('u_ens.json', 'w'))
