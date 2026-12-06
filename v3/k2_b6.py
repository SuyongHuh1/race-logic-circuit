"""K2 (e) black-box baselines on v3.0 digits net (dH_base): SPSA (MGD-family) and CMA-ES (diagonal), same forward-frame budget, hinge margin 6.
Usage: python v3/k2_b6.py spsa <b> <p> <seeds,> out | python v3/k2_b6.py cma <seeds,> out"""
import sys, os, json, copy
import importlib.util
_argv = sys.argv; sys.argv = [_argv[0], 'dH_base', '/dev/null']
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.argv = _argv
cfg = m.C['dH_base']; d = m.d; np = m.np
from numba import njit
from digits import onehot
from golden import GoldenNet
from fasthw import _forward
from fasthw_f import predict_f
from multiprocessing import Pool
MODE = _argv[1]
def mk(s):
    return GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
@njit(cache=False)
def loss(X, Y, idx, nin, nsrc, ncell, src, fan, theta, dly, outn, mg):
    t = np.zeros(nsrc + ncell, np.int64); cause = np.zeros(ncell, np.int64); a = np.zeros(src.shape[1], np.int64); arr = np.zeros((ncell, src.shape[1]), np.int64)
    xs = np.ones(ncell, np.uint64); xs2 = np.ones(ncell, np.uint64); xl = np.zeros((ncell, src.shape[1]), np.int64)
    L = 0.0
    for q in range(idx.shape[0]):
        i = idx[q]
        _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, 0, 0, t, cause, a, arr, xl, xs2)
        for b in range(Y.shape[1]):
            t1 = t[outn[2 * b]]; t0 = t[outn[2 * b + 1]]
            v = mg + t1 - t0 if Y[i, b] == 1 else mg + t0 - t1
            if v > 0: L += v
    return L / idx.shape[0]
@njit(cache=False)
def spsa(X, Y, nin, nsrc, ncell, src, fan, theta, dly, outn, mg, steps, B, pu, seed, nmin, nmax):
    np.random.seed(seed); N = X.shape[0]
    for st in range(steps):
        idx = np.random.randint(0, N, B)
        D = np.zeros(dly.shape, np.int64)
        for c in range(ncell):
            for e in range(fan[c]): D[c, e] = 1 if np.random.random() < 0.5 else -1
        Lp = loss(X, Y, idx, nin, nsrc, ncell, src, fan, theta, dly + D, outn, mg)
        Lm = loss(X, Y, idx, nin, nsrc, ncell, src, fan, theta, dly - D, outn, mg)
        if Lp == Lm: continue
        sg = 1 if Lp > Lm else -1
        for c in range(ncell):
            for e in range(fan[c]):
                if pu >= 1.0 or np.random.random() < pu:
                    v = dly[c, e] - sg * D[c, e]
                    dly[c, e] = min(max(v, nmin), nmax)
    return dly
def arrays(net):
    nc = net.n_cells; F = max(len(q) for q in net.src); src = np.zeros((nc, F), np.int64); dly = np.zeros((nc, F), np.int64); fan = np.array([len(q) for q in net.src], np.int64)
    for c in range(nc): src[c, :fan[c]] = net.src[c]; dly[c, :fan[c]] = net.dly[c]
    return src, dly, fan
def flat(dly, fan): return np.concatenate([dly[c, :fan[c]] for c in range(len(fan))])
def job(arg):
    s, B, pu = arg
    X = np.asarray(d.Xg(cfg['g']), np.int64); Ytr = onehot(d.y[d.tr]).astype(np.int64); Xtr = X[d.tr]; yv = d.y[d.va]; net = mk(s)
    src, dly, fan = arrays(net); th = np.array(net.theta, np.int64); outn = np.array(net.out_nodes, np.int64); mg = cfg['margin']
    budget = 1000 * len(Xtr)
    if MODE == 'spsa':
        steps = budget // (2 * B)
        dly = spsa(Xtr, Ytr, net.n_bits_in, net.n_src, net.n_cells, src, fan, th, dly, outn, mg, steps, B, pu, s, 2, 127)
        f = flat(dly, fan)
    else:
        import cma
        x0 = flat(dly, fan).astype(float); pos = [(c, e) for c in range(net.n_cells) for e in range(fan[c])]
        es = cma.CMAEvolutionStrategy(x0, 4.0, {'CMA_diagonal': True, 'bounds': [2, 127], 'seed': s, 'verbose': -9})
        rng = np.random.default_rng(s); used = 0; Bc = 128
        while used + es.popsize * Bc <= budget:
            sol = es.ask(); idx = rng.integers(0, len(Xtr), Bc); vals = []
            for x in sol:
                D = dly.copy(); xi = np.clip(np.rint(x), 2, 127).astype(np.int64)
                for k, (c, e) in enumerate(pos): D[c, e] = xi[k]
                vals.append(loss(Xtr, Ytr, idx, net.n_bits_in, net.n_src, net.n_cells, src, fan, th, D, outn, mg))
            es.tell(sol, vals); used += es.popsize * Bc
        f = np.clip(np.rint(es.result.xfavorite), 2, 127).astype(np.int64)
    p, _ = predict_f(net, f, X[d.va])
    return dict(mode=MODE, seed=s, B=B, pu=pu, val=float((p == yv).mean()))
if __name__ == '__main__':
    if MODE == 'spsa': B, pu, seeds, outp = int(_argv[2]), float(_argv[3]), [int(x) for x in _argv[4].split(',')], _argv[5]
    else: B, pu, seeds, outp = 128, 1.0, [int(x) for x in _argv[2].split(',')], _argv[3]
    with Pool(2) as p: R = p.map(job, [(s, B, pu) for s in seeds])
    with open(outp, 'a') as f:
        for r in R: f.write(json.dumps(r) + '\n')
    print(R)
