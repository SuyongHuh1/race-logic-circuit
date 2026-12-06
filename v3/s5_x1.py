"""X-1 (pre-registered 02:05): certified timing robustness. Bound: margins move <= 2(H*delta + eps); decision certified if gap > 4(H*delta+eps)."""
import json, copy, numpy as np
from multiprocessing import Pool
import d1rtl, dgray as d
from golden import GoldenNet
from digits import onehot
from fasthw import train_fast
from fasthw_f import predict_f, _forward
from r6_emerge import mats
import os as _o
CLIPHI = int(_o.environ.get('NMAX', 200))
H = 3; DEL = list(range(0, 9)); XV = d.Xg(4)[d.va]; yv = d.y[d.va]
def gap_of(M, y):
    o = M.astype(float).copy(); tr = o[np.arange(len(y)), y].copy(); o[np.arange(len(y)), y] = -1e9; return tr - o.max(1)
def chains(net, flat, x):
    src, dly, fan, F = mats(net, flat); nc = net.n_cells
    t = np.zeros(net.n_src + nc, np.int64); cause = np.zeros(nc, np.int64); a = np.zeros(F, np.int64); arr = np.zeros((nc, F), np.int64)
    _forward(np.asarray(x[None], np.int64), 0, net.n_bits_in, net.n_src, nc, src, fan, np.array(net.theta, np.int64), dly,
             np.ones(nc, np.uint64), 0, 0, t, cause, a, arr, np.zeros((nc, F), np.int64), np.ones(nc, np.uint64), np.zeros(nc, np.int64))
    off = np.concatenate([[0], np.cumsum(fan)])
    def path(node):
        P = []
        while node >= net.n_src:
            c = node - net.n_src; e = cause[c]; P.append(off[c] + e); node = src[c, e]
        return P
    return path
def evaluate(net, flat):
    _, M = predict_f(net, flat, XV); G = gap_of(M, yv); acc0 = float((M.argmax(1) == yv).mean())
    res = dict(clean=acc0, cert={}, rand_mean={}, rand_min={}, adv={})
    rng = np.random.default_rng(0); ON = net.out_nodes
    for dl in DEL:
        res['cert'][dl] = float((G > 4 * H * dl).mean())
        accs = []
        for _ in range(20):
            f = np.clip(flat + rng.integers(-dl, dl + 1, flat.shape), 2, CLIPHI); p, _ = predict_f(net, f, XV); accs.append(float((p == yv).mean()))
        res['rand_mean'][dl] = float(np.mean(accs)); res['rand_min'][dl] = float(np.min(accs))
        ok = 0
        for i in range(len(yv)):
            y = yv[i]; o = M[i].astype(float).copy(); o[y] = -1e9; k = int(o.argmax()); path = chains(net, flat, XV[i])
            f = flat.copy()
            for node, s in ((ON[2 * y], +1), (ON[2 * y + 1], -1), (ON[2 * k], -1), (ON[2 * k + 1], +1)):
                for e in path(node): f[e] = flat[e] + s * dl
            f = np.clip(f, 2, CLIPHI); p, _ = predict_f(net, f, XV[i:i + 1]); ok += int(p[0] == y)
        res['adv'][dl] = ok / len(yv)
    # input-timing jitter certificate (eps in cycles)
    res['cert_eps'] = {e: float((G > 4 * e).mean()) for e in (0, 2, 4, 8, 12, 16)}
    return res
def board(s):   # S5: sim-trained D14 net, same seeds as the boards (board = simulator bit-exact)
    net = GoldenNet(64, 10, [96, 60], seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    X = d.Xg(4); flat = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), 1000)['final']
    r = evaluate(net, flat); r['seed'] = s; return r
def margin_run(a):
    s, m = a; net = GoldenNet(64, 10, [96, 60], seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    X = d.Xg(4); f = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), 1000, margin=m)['final']
    r = evaluate(net, f); r['seed'] = s; r['margin'] = m; return r
if __name__ == '__main__':
    with Pool(2) as p:
        B = p.map(board, range(1, 6)); MR = p.map(margin_run, [(s, m) for s in range(101, 108) for m in (6, 0)])
    json.dump(dict(board=B, margin=MR), open('v3/s5_x1.json', 'w'), default=str)
