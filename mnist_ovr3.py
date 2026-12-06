"""One-vs-rest, same seed, rf: per-board size sweep for DE1-SoC (32,070 ALM). Reports margin-sum and pair-vote judges."""
import sys, json, copy, numpy as np
from multiprocessing import Pool
import mnist_size as M, mnist_ovr2 as O
from fasthw import train_fast
from race_judge import out_times
def one(a):
    k, layers, P, seed, rf = a; N, ep = 4096, 500
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    net = O.make(layers, P, 12, 4, seed, rf)
    f = train_fast(copy.deepcopy(net), X[tr], np.tile((y[tr] == k).astype(np.int64)[:, None], (1, P)), ep)
    T = out_times(net, f['final'], X[va]); return k, T[:, 0::2], T[:, 1::2], sum(len(s) for s in net.src)
if __name__ == '__main__':
    tag = sys.argv[1]; layers = json.loads(sys.argv[2]); P, seed, rf = map(int, sys.argv[3:6])
    X, y = M.load(); yv = y[np.arange(50000, 60000)]
    with Pool(2) as p: R = sorted(p.map(one, [(k, layers, P, seed, rf) for k in range(10)]), key=lambda q: q[0])
    TY = np.stack([q[1] for q in R], 1); TN = np.stack([q[2] for q in R], 1)
    ms = float(((TN - TY).sum(2).argmax(1) == yv).mean())
    score = (TY < TN).sum(2); best = score.max(1, keepdims=True); cand = score == best
    pv = float((np.where(cand, (TN - TY).sum(2), -(1 << 30)).argmax(1) == yv).mean())
    pl = float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == yv).mean())
    print(json.dumps(dict(tag=tag, layers=layers, P=P, seed=seed, rf=rf, edges=R[0][3], margin_sum=round(ms, 4), pair_vote_tie_margin=round(pv, 4), pair_vote_tie_low=round(pl, 4))), flush=True)
