"""3-5 diag v2.3: per-epoch mean per-cell k (closed loop), global k, token rate, snapshot train/val, for digits conds."""
import sys, os, json, copy
cond, OUTF = sys.argv[1], sys.argv[2]
os.environ['SNAP'] = '50'
sys.argv = ['s3d21.py', cond, '/dev/null']
exec(open('v3/s3d21.py').read().split("if __name__ == '__main__':")[0].replace('def job(s):', 'def _u(s):'))
import numpy as np
def job(s):
    net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g']); Ytr = onehot(d.y[d.tr])
    r = train_fast(copy.deepcopy(net), X[d.tr], Ytr, cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    fan = r['fan']; nc = len(fan); curve = []
    for i, D in enumerate(r['snaps']):
        if i * 50 >= r['epochs']: break
        fin = np.concatenate([D[c, :fan[c]] for c in range(nc)])
        pt, _ = predict(net, fin, X[d.tr]); pv, _ = predict(net, fin, X[d.va])
        curve.append(dict(ep=i * 50, train=float((pt == d.y[d.tr]).mean()), val=float((pv == d.y[d.va]).mean())))
    return dict(c=cond, seed=s, k=r['kh'].tolist(), kc=(r['kcs'] / nc).tolist(), tok=(r['th'] / len(d.tr)).tolist(), curve=curve, resets=int((r['ev8'] // 1000).sum()))
from multiprocessing import Pool
with Pool(2) as p, open(OUTF, 'a') as fo:
    for r in p.imap_unordered(job, range(101, 106)): fo.write(json.dumps(r) + '\n'); fo.flush()
