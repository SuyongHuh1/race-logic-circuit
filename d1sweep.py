"""Single-board digits structures (graded g=4), val accuracy, 1000 epochs."""
import json, sys, numpy as np, copy
from multiprocessing import Pool
import dgray as d
from golden import GoldenNet
from fasthw import train_fast
from digits import onehot, predict
def edges(L, ofi): return 6 * sum(L) + 20 * ofi
def job(a):
    L, ofi, oth, s = a
    net = GoldenNet(64, 10, L, seed=s, skip=False, disjoint_out='all', out_fan_in=ofi, out_theta=oth)
    X = d.Xg(4); r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), 1000)
    pv, _ = predict(net, r['final'], X[d.va]); pt, _ = predict(net, r['final'], X[d.tr])
    return str(L), ofi, oth, s, float((pv == d.y[d.va]).mean()), float((pt == d.y[d.tr]).mean())
C = [([64, 48, 60], 12, 4), ([64, 40, 60], 12, 4), ([96, 60], 12, 4), ([80, 60], 12, 4), ([64, 64], 12, 4)]
if __name__ == '__main__':
    seeds = json.loads(sys.argv[1])
    with Pool(2) as p: R = p.map(job, [(L, o, t, s) for L, o, t in C for s in seeds])
    for L, o, t in C:
        v = [r[4] for r in R if r[0] == str(L) and r[1] == o]; tr = [r[5] for r in R if r[0] == str(L) and r[1] == o]
        print(L, 'out', o, t, 'edges', edges(L, o), 'val %.1f±%.1f train %.1f' % (np.mean(v) * 100, np.std(v) * 100, np.mean(tr) * 100), flush=True)
