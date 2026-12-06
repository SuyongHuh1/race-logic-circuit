"""K2 (c) continuous drift tracking, v3.0 digits dH_base, val only. Usage: python v3/k2_drift.py out"""
import sys, os, json, copy
outp = sys.argv[1]
import importlib.util
_argv = sys.argv; sys.argv = [_argv[0], 'dH_base', '/dev/null']
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.argv = _argv
cfg = m.C['dH_base']; d = m.d; np = m.np
from digits import onehot
from golden import GoldenNet
from multiprocessing import Pool
def mk(s):
    return GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
def job(s):
    from fasthw_q15 import train_fast
    from fasthw_f import predict_f
    X = d.Xg(cfg['g']); Ytr = onehot(d.y[d.tr]); yv = d.y[d.va]; net = mk(s)
    kw = dict(rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    base = np.array(train_fast(copy.deepcopy(net), X[d.tr], Ytr, cfg.get('E', 1000), **kw)['final'], np.int64)
    acc = lambda f: float((predict_f(net, f, X[d.va])[0] == yv).mean())
    out = []
    for rate in (0.25, 0.5, 1.0):
        for learn in (1, 0):
            rng = np.random.default_rng(1000 * s + int(rate * 100) + learn); f = base.copy(); curve = []
            for ch in range(20):
                f = np.clip(np.rint(f + rng.normal(0, rate * np.sqrt(10), f.shape)), 2, 127).astype(np.int64)
                if learn: f = np.array(train_fast(copy.deepcopy(net), X[d.tr], Ytr, 10, dly0=f, **kw)['final'], np.int64)
                curve.append(acc(f))
            out.append(dict(seed=s, rate=rate, learn=learn, clean=acc(base), final=curve[-1], mean=float(np.mean(curve)), curve=curve))
    return out
if __name__ == '__main__':
    with Pool(2) as p: R = p.map(job, [101, 102, 103, 104, 105])
    with open(outp, 'a') as f:
        for rr in R:
            for r in rr: f.write(json.dumps(r) + '\n')
