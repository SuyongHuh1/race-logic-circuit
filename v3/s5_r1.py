"""S5 R1 on digits config D14 (env THETA=2,3 ORDER=1 SIG1=0.5 GMAX=3 NMAX=127): same ablation list as 4.7, seeds 101-107, validation.
A4 is now 'stride order' (base is sequential). Records val acc and margin acc (correct and 1st-2nd >= 2 cycles)."""
import sys, json, copy, numpy as np
sys.path.insert(0, '.')
from multiprocessing import Pool
from sklearn.datasets import load_digits
import dgray as d
from golden import GoldenNet
from digits import onehot, predict
from fasthw import train_fast
XB = (load_digits().data > 7).astype(np.int64)
V = {'base': {}, 'A1_nojitter': dict(tk=dict(kmode=1)), 'A2_fixed_k5': dict(tk=dict(kmode=3, kconst=5)),
     'A3_cell_shared_rand': dict(tk=dict(rmode=1)), 'A4_stride_order': dict(tk=dict(order=0)), 'A5_margin0': dict(tk=dict(margin=0)),
     'A6_skip': dict(nk=dict(skip=True)), 'A7_shared_rail_parents': dict(nk=dict(disjoint_out=False)),
     'A8_binary_input': dict(binary=True), 'A9_orig_output': dict(nk=dict(out_fan_in=None, out_theta=None))}
def job(a):
    name, s = a; v = V[name]
    nk = dict(skip=False, disjoint_out='all', out_fan_in=12, out_theta=4); nk.update(v.get('nk', {}))
    net = GoldenNet(64, 10, [96, 60], seed=s, **nk)
    X = XB if v.get('binary') else d.Xg(4)
    r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), 1000, **v.get('tk', {}))
    pv, M = predict(net, r['final'], X[d.va]); yv = d.y[d.va]
    o = M.astype(float).copy(); tr = o[np.arange(len(yv)), yv].copy(); o[np.arange(len(yv)), yv] = -1e9; G = tr - o.max(1)
    pt, _ = predict(net, r['final'], X[d.tr])
    return dict(c=name, seed=s, val=float((pv == yv).mean()), marg=float((G >= 2).mean()), train=float((pt == d.y[d.tr]).mean()))
if __name__ == '__main__':
    out = sys.argv[1]
    with Pool(2) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(job, [(n, s) for n in V for s in range(101, 108)]):
            fo.write(json.dumps(r) + '\n'); fo.flush()
