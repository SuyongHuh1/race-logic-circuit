"""3-5 diag MNIST: per-epoch k/token rate per class net + snapshot (every 100 ep) 10-class RTL accuracy on train subset and validation."""
import sys, os, json, copy
cond, seed, OUTF = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.environ['SNAP'] = '100'
sys.argv = ['s3m21.py', cond, str(seed), '/dev/null']
exec(open('v3/s3m21.py').read().split("if __name__ == '__main__':")[0])
import numpy as np
def one(k):
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); va = np.arange(50000, 60000)
    net = make(seed); Y = np.tile((y[tr] == k).astype(np.int64)[:, None], (1, 8))
    f = train_fast(copy.deepcopy(net), X[tr], Y, cfg['E'], rmode=cfg['rmode'], order=1)
    fan = f['fan']; outs = []
    fins = [np.concatenate([D[c, :fan[c]] for c in range(len(fan))]) for i, D in enumerate(f['snaps']) if i * 100 < f['epochs']] + [f['final']]
    for fin in fins:
        Tv = out_times(net, fin, X[va]); Tt = out_times(net, fin, X[tr])
        outs.append((Tv[:, 0::2], Tv[:, 1::2], Tt[:, 0::2], Tt[:, 1::2]))
    return k, outs, f['kh'].tolist(), (f['th'] / len(tr)).tolist()
def judge(TY, TN, yy):
    score = (TY < TN).sum(2); cand = score == score.max(1, keepdims=True)
    return float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == yy).mean())
if __name__ == '__main__':
    from multiprocessing import Pool
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); yv = y[np.arange(50000, 60000)]; yt = y[tr]
    with Pool(2) as p: R = sorted(p.map(one, range(10)), key=lambda q: q[0])
    curve = []
    for i in range(len(R[0][1])):
        TYv = np.stack([q[1][i][0] for q in R], 1); TNv = np.stack([q[1][i][1] for q in R], 1)
        TYt = np.stack([q[1][i][2] for q in R], 1); TNt = np.stack([q[1][i][3] for q in R], 1)
        curve.append(dict(ep=min(i * 100, 500), val=judge(TYv, TNv, yv), train=judge(TYt, TNt, yt)))
    open(OUTF, 'a').write(json.dumps(dict(c=cond, seed=seed, curve=curve, k=[q[2] for q in R], tok=[q[3] for q in R])) + '\n')
