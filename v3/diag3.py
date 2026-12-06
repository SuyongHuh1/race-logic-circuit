"""3-5 diag: per-epoch k, token rate, and snapshot train/val accuracy + noise-free token rate for digits conditions (s3d21 configs)."""
import sys, os, json, copy
cond, OUTF = sys.argv[1], sys.argv[2]
os.environ['SNAP'] = '50'
sys.argv = ['s3d21.py', cond, '/dev/null']
exec(open('v3/s3d21.py').read().split("if __name__ == '__main__':")[0].replace('def job(s):', 'def _unused(s):'))
import numpy as np
def job(s):
    net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g']); Ytr = onehot(d.y[d.tr]); mg = cfg['margin']
    r = train_fast(copy.deepcopy(net), X[d.tr], Ytr, cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=mg)
    fan = r['fan']; curve = []
    for i, D in enumerate(r['snaps']):
        if i * 50 >= r['epochs']: break
        fin = np.concatenate([D[c, :fan[c]] for c in range(len(fan))])
        pt, Mt = predict(net, fin, X[d.tr]); pv, _ = predict(net, fin, X[d.va])
        sg = np.where(Ytr == 1, Mt, -Mt); nftok = float((sg < mg).any(1).mean())
        curve.append(dict(ep=i * 50, train=float((pt == d.y[d.tr]).mean()), val=float((pv == d.y[d.va]).mean()), nftok=nftok))
    return dict(c=cond, seed=s, k=r['kh'][:r['epochs']].tolist(), tok=(r['th'][:r['epochs']] / len(d.tr)).tolist(), curve=curve)
from multiprocessing import Pool
with Pool(2) as p, open(OUTF, "a") as fo:
    for r in p.imap_unordered(job, range(101, 111)):
        fo.write(json.dumps(r) + '\n'); fo.flush()
