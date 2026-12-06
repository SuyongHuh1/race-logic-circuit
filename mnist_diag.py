"""MNIST 14x14 underfitting diagnosis: participation + learning-rule knobs. N=4096 train, val=10k held-out train images."""
import sys, json, copy, numpy as np
from multiprocessing import Pool
import mnist_size as M
from golden import GoldenNet
from fasthw import train_fast
from digits import predict
V = {
 'base': {}, 'm3': dict(margin=3), 'm12': dict(margin=12), 'm20': dict(margin=20),
 'kconst7': dict(kmode=3, kconst=3), 'kconst31': dict(kmode=3, kconst=5), 'nojit': dict(kmode=1), 'reheat50': dict(reheat=50),
 'th1': dict(net=dict(theta_choices=(1,))), 'th23': dict(net=dict(theta_choices=(2, 3))), 'th12': dict(net=dict(theta_choices=(1, 2))),
 'out24t8': dict(net=dict(out_fan_in=24, out_theta=8)), 'out12t2': dict(net=dict(out_theta=2)), 'out12t6': dict(net=dict(out_theta=6)),
 'init2_100': dict(net=dict(n_init=(2, 100))), 'init40_80': dict(net=dict(n_init=(40, 80))),
}
def job(a):
    vname, layers, seed, N, ep = a; v = dict(V[vname]); nk = v.pop('net', {})
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    kw = dict(seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4); kw.update(nk)
    net = GoldenNet(196, 10, layers, **kw)
    f = train_fast(copy.deepcopy(net), X[tr], M.onehot(y[tr]), ep, **v)
    pv, _ = predict(net, f['final'], X[va]); pt, _ = predict(net, f['final'], X[tr])
    part = []
    for nodes in net.layer_nodes:
        u = f['upd'][[n - net.n_src for n in nodes]]; part.append(round(float(np.mean(u > 0)), 3))
    return vname, str(layers), seed, round(float((pv == y[va]).mean()), 4), round(float((pt == y[tr]).mean()), 4), part, f['tok_frames']
if __name__ == '__main__':
    names = sys.argv[1].split(','); layers = json.loads(sys.argv[2]); seeds = json.loads(sys.argv[3]); N = int(sys.argv[4]); ep = int(sys.argv[5])
    with Pool(2) as p:
        for r in p.imap_unordered(job, [(n, layers, s, N, ep) for n in names for s in seeds]): print(json.dumps(r), flush=True)
