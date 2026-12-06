"""V10-A1 (pre-registered 2026-12-06 19:15 KST): fill the certified-robustness table: random +-5 (20 draws, rng default_rng([seed, 5]))
and path-aligned attack at delta 5, 6, for v3.0 (dH_base) and v1.5 (dfin), digits val, seeds 101-115. Nets retrained as x1v (val must match).
Usage (repo root): python3 v3/x1a.py <cond> <out.jsonl>"""
import sys, os, json, copy
cond, out = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], cond, '/dev/null']
sys.path.insert(0, './v3'); sys.path.insert(0, '.'); sys.path.insert(0, './tools')
import importlib.util
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg = dict(m.C[cond]); d = m.d; np = m.np
from digits import onehot, predict
from fasthw_q15 import train_fast
from golden import GoldenNet
from x1_robust import chains
from multiprocessing import Pool
import prov
NMAX = int(cfg['env'].get('NMAX', 127)); RAND = (5,); ADV = (5, 6)


def job(s):
    net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g'])
    r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    fl = np.asarray(r['final'], np.int64); XV = X[d.va]; yv = d.y[d.va]
    pv, M = predict(net, fl, XV)
    res = dict(c=cond, seed=s, val=float((pv == yv).mean()), rand_mean={}, rand_min={}, adv={})
    for dl in RAND:
        rng = np.random.default_rng([s, dl]); acc = []
        for _ in range(20):
            f = np.clip(fl + rng.integers(-dl, dl + 1, fl.shape), 2, NMAX); p, _ = predict(net, f, XV); acc.append(float((p == yv).mean()))
        res['rand_mean'][dl] = float(np.mean(acc)); res['rand_min'][dl] = float(np.min(acc))
    ON = net.out_nodes
    for dl in ADV:
        ok = 0
        for i in range(len(yv)):
            y = int(yv[i]); oo = M[i].astype(float).copy(); oo[y] = -1e9; k = int(oo.argmax()); path = chains(net, fl, XV[i])
            f = fl.copy()
            for node, sgn in ((ON[2 * y], +1), (ON[2 * y + 1], -1), (ON[2 * k], -1), (ON[2 * k + 1], +1)):
                for e in path(node): f[e] = fl[e] + sgn * dl
            f = np.clip(f, 2, NMAX); p, _ = predict(net, f, XV[i:i + 1]); ok += int(p[0] == y)
        res['adv'][dl] = ok / len(yv)
    return res


if __name__ == '__main__':
    with Pool(2) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(job, range(101, 116)):
            fo.write(json.dumps(r) + '\n'); fo.flush(); print(cond, r['seed'], round(r['val'], 4), flush=True)
    prov.write(out)
