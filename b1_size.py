"""B1 sizing: smallest nets that learn XOR / parity-3 to 100% on measured tap tables (late rail = 1 clock @50 MHz = 65 ticks)."""
import os, sys, json, copy, numpy as np
from racesim import task
from golden import GoldenNet
from fasthw_lut import train_fast, TS
A = np.load('dl_taps.npy') * 1000.0
def luts(net, s):
    nc = net.n_cells; F = max(len(q) for q in net.src); L = np.zeros((nc, F, 64), np.int64); rs = np.random.default_rng(900 + s)
    for c in range(nc):
        for e in range(len(net.src[c])): L[c, e] = np.round(A[rs.integers(8)])
    return L
name, l1, l2, s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
X, Y = task(name); X = np.asarray(X); Y = np.asarray(Y)
from gen_phys import build
net = build(name, l1, l2, s)[0]
d0 = np.concatenate([(np.asarray(q) - 20) // 2 for q in net.dly]).astype(np.int64)
r = train_fast(copy.deepcopy(net), X, Y, int(os.environ.get('B1E', 1500)), margin=6 * TS, dly0=d0, lut=luts(net, s), **(dict(rmode=1, order=1) if os.environ.get('PHYS_V14') == '1' else {}))
print(json.dumps(dict(task=name, layers=os.environ.get('PHYS_L', f'{l1},{l2}'), v3=os.environ.get('PHYS_V3','0'), seed=s, win=int(os.environ.get('WIN', 0)), edges=int(sum(len(q) for q in net.src)),
                      hits=int(r['hits']), N=len(X), stop=int(r['epochs']))), flush=True)
