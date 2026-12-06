"""Validation accuracy (pair-vote, tie -> lowest class) computed from the BOARD-dumped delays of the v3 MNIST boards."""
import sys, os, json, numpy as np; sys.path.insert(0, '.')
os.environ.update(dict(SIG0='8', SIG1='0.5', GMAX='3', THETA='3', NMAX='127', NMIN='2', EVM='2'))
import mnist_size as M
from golden import GoldenNet
from race_judge import out_times
base = sys.argv[1]
X, y = M.load(); va = np.arange(50000, 60000); yv = y[va]
for tag in sys.argv[2:]:
    seed = int(tag[4:]); e = json.load(open(f'fpga_runs/{tag}/expected.json')); T = e['TOT']
    net = GoldenNet(196, 8, [80, 60], fan_in=6, seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
    rr = np.random.default_rng(seed + 5)
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 10, size=2)
        rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(5) for j in range(5) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    L = open(os.path.join(base, tag, 'dump.txt')).read().split('\n')
    TY, TN = [], []
    for k in range(10):
        D = [int(l.split()[3], 16) & 0xff for l in L if l.startswith(f'D {k} ')]
        f = np.array([D[T - 1 - a] for a in range(T)])
        Tt = out_times(net, f, X[va]); TY.append(Tt[:, 0::2]); TN.append(Tt[:, 1::2])
    TY = np.stack(TY, 1); TN = np.stack(TN, 1)
    score = (TY < TN).sum(2); cand = score == score.max(1, keepdims=True)
    tl = float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == yv).mean())
    print(tag, 'board tie_low val acc', tl, flush=True)
