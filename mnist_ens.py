"""Fair baselines at ~equal total edges (~11k): (a) 10 independent multiclass single-board nets, margins summed;
(b) one unconstrained multiclass net with population readout."""
import sys, json, copy, numpy as np
from multiprocessing import Pool
import mnist_size as M
from golden import GoldenNet
from fasthw import train_fast
from digits import predict
def one(a):
    layers, P, ofi, oth, seed, N, ep = a
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    net = GoldenNet(196, 10 * P, layers, seed=seed, skip=False, disjoint_out='all', out_fan_in=ofi, out_theta=oth)
    f = train_fast(copy.deepcopy(net), X[tr], np.tile(M.onehot(y[tr]), (1, P)), ep)
    _, Mv = predict(net, f['final'], X[va]); _, Mt = predict(net, f['final'], X[tr])
    return Mv.reshape(len(va), P, 10).sum(1).tolist(), Mt.reshape(len(tr), P, 10).sum(1).tolist(), sum(len(s) for s in net.src)
if __name__ == '__main__':
    mode = sys.argv[1]; seed = int(sys.argv[2]); N, ep = 4096, 500
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    if mode == 'ens10':
        with Pool(2) as p: R = p.map(one, [([96, 60], 1, 12, 4, seed * 100 + k, N, ep) for k in range(10)])
        Sv = sum(np.array(r[0]) for r in R); St = sum(np.array(r[1]) for r in R); E = sum(r[2] for r in R)
    else:
        Sv, St, E = one(([1000, 300, 120], 4, 24, 8, seed, N, ep)); Sv, St = np.array(Sv), np.array(St)
    print(json.dumps(dict(mode=mode, seed=seed, edges=E, val=round(float((Sv.argmax(1) == y[va]).mean()), 4), train=round(float((St.argmax(1) == y[tr]).mean()), 4))), flush=True)
