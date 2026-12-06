"""S4 MNIST: board config (OvR, 14x14 g=4, rf7, [96,60], P8, out fan-in 12, theta_out 4, 500 ep, 4096 train), validation 50000-59999 only.
cond base | v14d (digits-adopted: theta{2,3}, seq order; env SIG1=0.5 GMAX=3 NMAX=127). Usage: python v3/s4m.py <cond> <seed> <out>"""
import sys, json, copy, numpy as np
sys.path.insert(0, '.')
from multiprocessing import Pool
import mnist_size as M, mnist_ovr2 as O
from golden import GoldenNet
from fasthw import train_fast
from race_judge import out_times
def make(cond, seed):
    if cond == 'base': return O.make([96, 60], 8, 12, 4, seed, 7)
    net = GoldenNet(196, 8, [96, 60], seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4, theta_choices=(2, 3))
    rr = np.random.default_rng(seed + 5)
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 14 - 7 + 1, size=2)
        rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(7) for j in range(7) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
def one(a):
    cond, k, seed = a
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); va = np.arange(50000, 60000)
    net = make(cond, seed); tk = {} if cond == 'base' else dict(order=1)
    f = train_fast(copy.deepcopy(net), X[tr], np.tile((y[tr] == k).astype(np.int64)[:, None], (1, 8)), 500, **tk)
    T = out_times(net, f['final'], X[va]); return k, T[:, 0::2], T[:, 1::2]
if __name__ == '__main__':
    cond, seed, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    X, y = M.load(); yv = y[np.arange(50000, 60000)]
    with Pool(2) as p: R = sorted(p.map(one, [(cond, k, seed) for k in range(10)]), key=lambda q: q[0])
    TY = np.stack([q[1] for q in R], 1); TN = np.stack([q[2] for q in R], 1)
    S = (TN - TY).sum(2); ms = float((S.argmax(1) == yv).mean())
    srt = np.sort(S, 1); lead = srt[:, -1] - srt[:, -2]; msm = float(((S.argmax(1) == yv) & (lead >= 2)).mean())
    score = (TY < TN).sum(2); best = score.max(1, keepdims=True); cand = score == best
    pv = float((np.where(cand, S, -(1 << 30)).argmax(1) == yv).mean())
    open(outp, 'a').write(json.dumps(dict(c=cond, seed=seed, margin_sum=ms, margin_sum_lead2=msm, pair_vote=pv)) + '\n')
