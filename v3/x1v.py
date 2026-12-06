"""V6 (pre-registered 2026-12-06 02:55): certified-robustness add-ons on v3.0 (dH_base) and v1.5 (dfin), digits val.
(a) input-timing certificate gap > 4*eps; (b) path-aligned attack at delta (as x1_robust); (c) margin 6 vs 0 (v3.0, seeds 101-107).
Usage (repo root): python3 v3/x1v.py <cond> <margin|-> <out.jsonl>"""
import sys, os, json, copy
cond, mopt, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], cond, '/dev/null']
sys.path.insert(0, './v3'); sys.path.insert(0, '.'); sys.path.insert(0, './tools')
import importlib.util
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg = dict(m.C[cond]); d = m.d; np = m.np
if mopt != '-': cfg['margin'] = int(mopt)
from digits import onehot, predict
from fasthw_q15 import train_fast
from golden import GoldenNet
from x1_robust import chains
from multiprocessing import Pool
import prov
H = 3; NMAX = int(cfg['env'].get('NMAX', 127)); EPS = (0, 2, 4, 8, 12, 16); ADV = (1, 2, 3, 4, 8); DEL = (0, 1, 2, 3, 4, 8)
SEEDS = range(101, 116) if mopt == '-' else range(101, 108)


def job(s):
    net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g'])
    r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    fl = np.asarray(r['final'], np.int64); XV = X[d.va]; yv = d.y[d.va]
    pv, M = predict(net, fl, XV)
    o = M.astype(float).copy(); tr = o[np.arange(len(yv)), yv].copy(); o[np.arange(len(yv)), yv] = -1e9; G = tr - o.max(1)
    res = dict(c=cond, margin=cfg['margin'], seed=s, val=float((pv == yv).mean()),
               cert={dl: float((G > 4 * H * dl).mean()) for dl in DEL}, cert_eps={e: float((G > 4 * e).mean()) for e in EPS}, adv={})
    if mopt == '-':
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
        for r in p.imap_unordered(job, SEEDS):
            fo.write(json.dumps(r) + '\n'); fo.flush(); print(cond, mopt, r['seed'], round(r['val'], 4), flush=True)
    prov.write(out)
