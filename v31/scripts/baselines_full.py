
"""Full-table (all 65,536 rows) baselines on the 8+8-bit logic tasks, matched to race 5L fan-in 12 (4,224 parameters).
Functions mlp / local2 copied unchanged from v31/scripts/baselines_depth.py; only the split differs (train = evaluate = all rows).
Usage: python3 baselines_full.py <method> <edges> <tasks> <seeds> <hp_json> <out.jsonl>"""
import sys, json, time, numpy as np
A = np.arange(65536) & 255; B = np.arange(65536) >> 8
X01 = np.concatenate([(A[:, None] >> np.arange(8)) & 1, (B[:, None] >> np.arange(8)) & 1], 1).astype(np.int64)
XS = (2.0 * X01 - 1.0); S = A + B
TASKS = {'C8': S >= 256}
for _k in range(8): TASKS[f'S{_k}'] = (S >> _k) & 1
_ord = [i // 2 + 8 * (i % 2) for i in range(16)]
for _n in (2, 3, 4, 6, 8, 12, 16): TASKS[f'P{_n}'] = np.bitwise_xor.reduce(X01[:, _ord[:_n]], axis=1)
NIN = 16
def width2(E): return max(2, int(round((-19 + np.sqrt(19 ** 2 + 4 * (E - 1))) / 2)))
def nparams2(h): return 17 * h + h * h + h + h + 1
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def mlp(E, Xtr, ytr, Xev, rng, hp):
    h = width2(E); lr, ep, bs = hp.get('lr', 3e-3), hp.get('epochs', 200), hp.get('bs', 64)
    Ws = [rng.normal(0, 1 / np.sqrt(NIN), (NIN, h)), rng.normal(0, 1 / np.sqrt(h), (h, h)), rng.normal(0, 1 / np.sqrt(h), (h, 1))]
    bs_ = [np.zeros(h), np.zeros(h), np.zeros(1)]; P = Ws + bs_
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0
    for e in range(ep):
        idx = rng.permutation(len(Xtr))
        for k in range(0, len(idx), bs):
            b = idx[k:k + bs]; x = Xtr[b]; y = ytr[b][:, None]
            a1 = np.tanh(x @ Ws[0] + bs_[0]); a2 = np.tanh(a1 @ Ws[1] + bs_[1]); o = sig(a2 @ Ws[2] + bs_[2])
            d3 = (o - y) / len(b); g2 = a2.T @ d3; d2 = (d3 @ Ws[2].T) * (1 - a2 ** 2); g1 = a1.T @ d2; d1 = (d2 @ Ws[1].T) * (1 - a1 ** 2); g0 = x.T @ d1
            G = [g0, g1, g2, d1.sum(0), d2.sum(0), d3.sum(0)]; t += 1
            for i in range(6):
                m[i] = .9 * m[i] + .1 * G[i]; v[i] = .999 * v[i] + .001 * G[i] ** 2
                P[i] -= lr * (m[i] / (1 - .9 ** t)) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-8)
    f = lambda Z: (sig(np.tanh(np.tanh(Z @ Ws[0] + bs_[0]) @ Ws[1] + bs_[1]) @ Ws[2] + bs_[2])[:, 0] > .5).astype(int)
    return f, nparams2(h), None
Q = 63
def q7(W, scale): return np.clip(np.round(W / scale), -Q, Q).astype(np.int64)
def local2(E, Xtr, ytr, Xev, rng, hp, mode):
    h = width2(E); ep, bs = hp.get('epochs', 200), hp.get('bs', 32); lr = hp.get('lr', 0.01); thr = hp.get('thr', 0.0)
    integer = mode in ('fa7', 'drtp7')
    Wr = [rng.normal(0, 1 / np.sqrt(NIN + 1), (NIN + 1, h)), rng.normal(0, 1 / np.sqrt(h + 1), (h + 1, h)), rng.normal(0, 1 / np.sqrt(h + 1), (h + 1, 1))]
    sc = [np.abs(w).max() / Q for w in Wr]
    W = [q7(w, s) for w, s in zip(Wr, sc)] if integer else Wr
    one = lambda a: np.concatenate([a, np.ones((len(a), 1))], 1)
    Bfb = [rng.normal(0, 1, (1, h)), rng.normal(0, 1, (1, h))]
    Bfa = [rng.normal(0, 1 / np.sqrt(h), (h, h)), rng.normal(0, 1 / np.sqrt(h), (1, h))]
    ht = lambda z: np.clip(z, -1, 1); dht = lambda z: (np.abs(z) < 1).astype(float)
    def fw(x):
        Wf = [w * s for w, s in zip(W, sc)] if integer else W
        z1 = one(x) @ Wf[0]; a1 = ht(z1); z2 = one(a1) @ Wf[1]; a2 = ht(z2); o = sig(one(a2) @ Wf[2]); return z1, a1, z2, a2, o
    for e in range(ep):
        idx = rng.permutation(len(Xtr))
        for k in range(0, len(idx), bs):
            b = idx[k:k + bs]; x = Xtr[b]; y = ytr[b][:, None].astype(float)
            z1, a1, z2, a2, o = fw(x); err = o - y
            d3 = err
            if mode == 'fa7':
                d2 = (d3 @ Bfa[1]) * dht(z2); d1 = (d2 @ Bfa[0]) * dht(z1)
            else:
                tgt = 2 * y - 1
                d2 = -(tgt @ Bfb[1]) * dht(z2); d1 = -(tgt @ Bfb[0]) * dht(z1)
            G = [one(x).T @ d1 / len(b), one(a1).T @ d2 / len(b), one(a2).T @ d3 / len(b)]
            for i in range(3):
                if integer:
                    step = np.where(np.abs(G[i]) > thr * np.abs(G[i]).max(), -np.sign(G[i]), 0).astype(np.int64)
                    W[i] = np.clip(W[i] + step, -Q, Q)
                else:
                    W[i] -= lr * G[i]
    f = lambda Z: (fw(Z)[4][:, 0] > .5).astype(int)
    return f, int(sum(w.size for w in W)), None
if __name__ == '__main__':
    method, E = sys.argv[1], int(sys.argv[2]); tasks = sys.argv[3].split(','); seeds = [int(s) for s in sys.argv[4].split(',')]
    hp = json.loads(sys.argv[5]); out = sys.argv[6]
    for t in tasks:
        for s in seeds:
            t0 = time.time(); rng = np.random.default_rng(s); y = np.asarray(TASKS[t]).astype(np.int64)
            f, npar, _ = (mlp(E, XS, y, None, rng, hp) if method == 'mlp' else local2(E, XS, y, None, rng, hp, method))
            err = int((f(XS) != y).sum())
            r = dict(method=method, edges=E, params=int(npar), task=t, seed=s, hp=hp, split='full', errors=err, sec=round(time.time() - t0, 1))
            open(out, 'a').write(json.dumps(r) + '\n'); print(json.dumps(r), flush=True)
