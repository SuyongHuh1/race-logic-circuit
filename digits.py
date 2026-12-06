"""8x8 digits on the race substrate, keeping the original rules (binary dual-rail inputs, one dual-rail bit per class)."""
import numpy as np, json, math, copy, sys
from sklearn.datasets import load_digits
from numba import njit
from golden import GoldenNet
from fasthw import train_fast, _forward

def split(seed=20261129):
    d = load_digits(); X = (d.data > 7).astype(np.int64); y = d.target
    rng = np.random.default_rng(seed); idx = rng.permutation(len(y))
    test, rest = idx[:500], idx[500:]
    train, val = rest[:1024], rest[1024:]
    return X, y, train, val, test

def onehot(y): 
    Y = np.zeros((len(y), 10), np.int64); Y[np.arange(len(y)), y] = 1; return Y

@njit(cache=True)
def _margins(X, nin, nsrc, ncell, src, fan, theta, dly, outn, nout):
    t = np.zeros(nsrc + ncell, np.int64); cause = np.zeros(ncell, np.int64)
    a = np.zeros(src.shape[1], np.int64); arr = np.zeros((ncell, src.shape[1]), np.int64)
    xs = np.ones(ncell, np.uint64); xs2 = np.ones(ncell, np.uint64); xl = np.zeros((ncell, src.shape[1]), np.int64)
    M = np.zeros((X.shape[0], nout), np.int64)
    for i in range(X.shape[0]):
        _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, 0, 0, t, cause, a, arr, xl, xs2)
        for b in range(nout):
            M[i, b] = t[outn[2 * b + 1]] - t[outn[2 * b]]   # rail0 - rail1: positive = "this class"
    return M

def predict(net, final, X):
    ncell = net.n_cells; F = max(len(s) for s in net.src)
    src = np.zeros((ncell, F), np.int64); dly = np.zeros((ncell, F), np.int64)
    fan = np.array([len(s) for s in net.src], np.int64); off = 0
    for c in range(ncell):
        src[c, :fan[c]] = net.src[c]; dly[c, :fan[c]] = final[off:off + fan[c]]; off += fan[c]
    M = _margins(np.asarray(X, np.int64), net.n_bits_in, net.n_src, ncell, src, fan, np.array(net.theta, np.int64),
                 dly, np.array(net.out_nodes, np.int64), net.n_bits_out)
    return M.argmax(1), M

def build(layers, seed, disjoint=True, **kw):
    return GoldenNet(64, 10, layers, seed=seed, skip=False, disjoint_out=disjoint, **kw)

def run(layers, seed, epochs, use='val', disjoint=True, **kw):
    X, y, tr, va, te = split()
    net = build(layers, seed, disjoint)
    r = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), epochs, **kw)
    ev = va if use == 'val' else te
    ptr, _ = predict(net, r['final'], X[tr]); pev, _ = predict(net, r['final'], X[ev])
    edges = int(sum(len(s) for s in net.src))
    return dict(layers=layers, seed=seed, epochs=epochs, train_acc=float((ptr == y[tr]).mean()),
                eval_acc=float((pev == y[ev]).mean()), use=use, edges=edges, cells=net.n_cells,
                upd_frac=float((r['upd'] > 0).mean()))
