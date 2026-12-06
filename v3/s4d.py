"""S4 digits: apply S1-changed shared values to the digits board config ([96,60], g=4, out fan-in 12, theta_out 4, parents 'all', 1000 ep).
Seeds 101-107, validation only (test untouched). env SIG1/GMAX/NMAX by caller. Usage: python v3/s4d.py <cond> <out>"""
import sys, json, copy, numpy as np
sys.path.insert(0, '.')
from multiprocessing import Pool
import dgray as d
from golden import GoldenNet
from digits import onehot, predict
from fasthw import train_fast
C = {'base': ({}, {}), 'th23': (dict(theta_choices=(2, 3)), {}), 'rmode1': ({}, dict(rmode=1)), 'order1': ({}, dict(order=1)),
     'sig1_05': ({}, {}), 'gmax3': ({}, {}), 'nmax127': ({}, {}), 'all_v14': (dict(theta_choices=(2, 3)), dict(rmode=1, order=1)),
     'v14_edge_rand': (dict(theta_choices=(2, 3)), dict(order=1)), 'v14_edge_stride': (dict(theta_choices=(2, 3)), {})}
def job(a):
    cond, s = a; nk0, tk = C[cond]
    nk = dict(skip=False, disjoint_out='all', out_fan_in=12, out_theta=4); nk.update(nk0)
    net = GoldenNet(64, 10, [96, 60], seed=s, **nk); X = d.Xg(4)
    r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), 1000, **tk)
    pv, M = predict(net, r['final'], X[d.va]); yv = d.y[d.va]
    o = M.astype(float).copy(); tr = o[np.arange(len(yv)), yv].copy(); o[np.arange(len(yv)), yv] = -1e9; G = tr - o.max(1)
    pt, _ = predict(net, r['final'], X[d.tr])
    return dict(c=cond, seed=s, val=float((pv == yv).mean()), marg=float((G >= 2).mean()), train=float((pt == d.y[d.tr]).mean()))
if __name__ == '__main__':
    cond, out = sys.argv[1], sys.argv[2]
    with Pool(2) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(job, [(cond, s) for s in range(101, 108)]):
            fo.write(json.dumps(r) + '\n'); fo.flush()
