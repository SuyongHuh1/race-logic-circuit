"""V10-A4 (pre-registered 2026-12-06 19:15 KST): same-budget MLP on the truth tables. One tanh hidden layer, sigmoid outputs, inputs +-1,
parameters <= the edges of the race net for the same table (h = floor((edges - nout) / (nin + 1 + nout))), full-batch Adam, <= 6,000 epochs,
stop when every row is right (output > 0.5), Glorot-uniform init seeded by the table seed.
Usage: python3 v3/ttmlp.py <dev|test> <lr|grid> <out.jsonl>   dev = TSEED 20261203 (+ XOR/parity seeds 0-29); test = test30 set."""
import sys, os, json, math
sys.path.insert(0, '.'); sys.path.insert(0, './v2'); sys.path.insert(0, './tools')
import numpy as np
from multiprocessing import Pool
from golden import GoldenNet
from v12test import tables
from racesim import task
SP = json.load(open('./v3/spec_st1v21.json'))
which, lrs, out = sys.argv[1], sys.argv[2], sys.argv[3]
LRS = [0.003, 0.01, 0.03, 0.1] if lrs == 'grid' else [float(lrs)]
TS, TB, S0 = (20261203, 3000, 0) if which == 'dev' else (20261215, 15000, 2000)
def items():
    T = tables(seed=TS, groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=TB)
    for tk, L, g in (('xor', [24, 24], 'xor'), ('parity3', [24, 24, 24], 'par')):
        X, Y = task(tk); X = np.asarray(X); Y = np.asarray(Y)
        T += [dict(g=g, f=s, seed=s, nin=X.shape[1], nout=Y.shape[1], X=X, Y=Y, L=L) for s in range(S0, S0 + 30)]
    return T
def edges(it):
    w = SP['w']; depth = math.ceil(math.log2(it['nin'])) + 1
    L = it.get('L') or [w + (w // 2) * (it['nout'] - 1)] * depth
    net = GoldenNet(it['nin'], it['nout'], L, fan_in=SP['fan'], theta_choices=tuple(SP['th']), seed=it['seed'], n_init=tuple(SP['n_init']), skip=False, disjoint_out=True)
    return int(sum(len(s) for s in net.src))
def mlp(X, Y, h, lr, seed, E=6000):
    rng = np.random.default_rng(seed); nin, nout = X.shape[1], Y.shape[1]
    a1, a2 = math.sqrt(6 / (nin + h)), math.sqrt(6 / (h + nout))
    P = [rng.uniform(-a1, a1, (nin, h)), np.zeros(h), rng.uniform(-a2, a2, (h, nout)), np.zeros(nout)]
    M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]; b1, b2, eps = 0.9, 0.999, 1e-8
    for ep in range(1, E + 1):
        H = np.tanh(X @ P[0] + P[1]); O = 1 / (1 + np.exp(-(H @ P[2] + P[3])))
        if ((O > 0.5) == (Y > 0.5)).all(): return True, ep - 1
        dZ = (O - Y) / len(X); dH = (dZ @ P[2].T) * (1 - H ** 2)
        G = [X.T @ dH, dH.sum(0), H.T @ dZ, dZ.sum(0)]
        for i in range(4):
            M[i] = b1 * M[i] + (1 - b1) * G[i]; V[i] = b2 * V[i] + (1 - b2) * G[i] ** 2
            P[i] -= lr * (M[i] / (1 - b1 ** ep)) / (np.sqrt(V[i] / (1 - b2 ** ep)) + eps)
    H = np.tanh(X @ P[0] + P[1]); O = 1 / (1 + np.exp(-(H @ P[2] + P[3])))
    return bool(((O > 0.5) == (Y > 0.5)).all()), E
def run(a):
    it, lr = a; X = 2.0 * np.asarray(it['X'], float) - 1; Y = np.asarray(it['Y'], float)
    ne = edges(it); h = (ne - it['nout']) // (it['nin'] + 1 + it['nout'])
    ok, ep = mlp(X, Y, h, lr, it['seed'])
    return dict(set=which, lr=lr, g=it['g'], f=it['f'], edges=ne, h=h, params=(it['nin'] + 1) * h + (h + 1) * it['nout'], ok=ok, epochs=ep)
if __name__ == '__main__':
    J = [(it, lr) for lr in LRS for it in items()]
    with Pool(2) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(run, J, chunksize=4): fo.write(json.dumps(r) + '\n'); fo.flush()
    import prov; prov.write(out)
