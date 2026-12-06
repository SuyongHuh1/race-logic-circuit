"""D: locality-constrained connectivity; Q: coarser time units (fewer bits per edge). digits [96,60], graded, val, 1000 ep.
usage: dlocq.py MODE PARAM seeds   MODE=loc PARAM=window fraction (1=global) | MODE=q PARAM=scale s (1,2,4,8)"""
import os, sys, json, copy, numpy as np
mode, par, seeds = sys.argv[1], float(sys.argv[2]), json.loads(sys.argv[3])
s = int(par) if mode == 'q' else 1
os.environ['Q_NMAX'] = str(int(os.environ.get('NMAX', '200')) // s); os.environ['Q_KSHIFT'] = str(int(np.log2(s)))
import dgray as d
from golden import GoldenNet
from fasthw_q import train_fast
from digits import predict, onehot
def localize(net, frac, seed):
    r = np.random.default_rng(seed + 77)
    prev = list(range(2 * 64))                                    # input rails, pixel-major order
    for L, nodes in enumerate(net.layer_nodes[:-1]):              # hidden layers only; output layer stays global
        Np = len(prev); w = max(6, int(round(frac * Np)))
        for i, nd in enumerate(nodes):
            c = nd - net.n_src; k = len(net.src[c])
            ctr = int((i + 0.5) * Np / len(nodes)); lo = min(max(0, ctr - w // 2), Np - w)
            net.src[c] = np.array(sorted(prev[lo + j] for j in r.choice(w, size=k, replace=False))).astype(int)
        prev = list(nodes)
    return net
out = []
for sd in seeds:
    net = GoldenNet(64, 10, [96, 60], seed=sd, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4,
                    n_init=(max(2, 20 // s), max(3, 60 // s)))
    if mode == 'loc' and par < 1: net = localize(net, par, sd)
    g = max(1, 4 // s); X = d.Xg(g)
    f = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), 1000, margin=max(1, round(6 / s)))
    pv, _ = predict(net, f['final'], X[d.va])
    out.append(float((pv == d.y[d.va]).mean()))
print(json.dumps(dict(mode=mode, par=par, val_mean=float(np.mean(out)), val_std=float(np.std(out)), vals=out)))
