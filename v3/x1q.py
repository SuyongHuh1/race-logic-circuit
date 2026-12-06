"""X-1q (pre-registered 2026-12-03): certified timing robustness, v3.0 (dV3p) vs v1.5 (dfin), digits val, seeds 101-115.
Same bound as s5_x1: decision certified at delay error delta if gap > 4*H*delta (H=3 layers). Plus random delay jitter
(each edge +-delta uniform, clip [2,NMAX], 20 draws) accuracy. Nets retrained with fasthw_q15 exactly as s3d21 (val must match s3d21.jsonl).
Usage: python v3/x1q.py <cond> <out>"""
import sys, os, json, copy
sys.argv += []
cond, out = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], cond, '/dev/null']
sys.path.insert(0, './v3'); sys.path.insert(0, '.')
import importlib.util
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg = m.C[cond]; d = m.d; np = m.np
from digits import onehot, predict
from fasthw_q15 import train_fast
from golden import GoldenNet
from multiprocessing import Pool
H = 3; DEL = list(range(0, 9)); NMAX = int(cfg['env'].get('NMAX', 127))
def job(s):
    net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g'])
    r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    fl = np.asarray(r['final'], np.int64); XV = X[d.va]; yv = d.y[d.va]
    pv, M = predict(net, fl, XV)
    o = M.astype(float).copy(); tr = o[np.arange(len(yv)), yv].copy(); o[np.arange(len(yv)), yv] = -1e9; G = tr - o.max(1)
    res = dict(c=cond, seed=s, val=float((pv == yv).mean()), gap_med=float(np.median(G)), cert={}, rand_mean={}, rand_min={})
    rng = np.random.default_rng(s)
    for dl in DEL:
        res['cert'][dl] = float((G > 4 * H * dl).mean())
        if dl in (1, 2, 3, 4, 6, 8):
            acc = []
            for _ in range(20):
                f = np.clip(fl + rng.integers(-dl, dl + 1, fl.shape), 2, NMAX); p, _ = predict(net, f, XV); acc.append(float((p == yv).mean()))
            res['rand_mean'][dl] = float(np.mean(acc)); res['rand_min'][dl] = float(np.min(acc))
    return res
if __name__ == '__main__':
    with Pool(2) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(job, range(101, 116)): fo.write(json.dumps(r) + '\n'); fo.flush()
