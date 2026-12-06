"""MNIST 14x14, (3) one-vs-rest race across boards: 10 nets (one per class, one board each), P copies of the 'is k' bit.
Decision: class whose net gives the largest summed margin (sum over copies)."""
import sys, json, copy, numpy as np
from multiprocessing import Pool
import mnist_size as M
from golden import GoldenNet
from fasthw import train_fast
from digits import predict
def one(a):
    k, layers, P, ofi, oth, seed, N, ep = a
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    net = GoldenNet(196, P, layers, seed=seed * 100 + k, skip=False, disjoint_out='all', out_fan_in=ofi, out_theta=oth)
    Y = np.tile((y[tr] == k).astype(np.int64)[:, None], (1, P))
    f = train_fast(copy.deepcopy(net), X[tr], Y, ep)
    _, Mv = predict(net, f['final'], X[va]); _, Mt = predict(net, f['final'], X[tr])
    return k, Mv.sum(1).tolist(), Mt.sum(1).tolist(), sum(len(s) for s in net.src)
if __name__ == '__main__':
    layers = json.loads(sys.argv[1]); P = int(sys.argv[2]); ofi = int(sys.argv[3]); oth = int(sys.argv[4]); seed = int(sys.argv[5]); N = int(sys.argv[6]); ep = int(sys.argv[7])
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    with Pool(2) as p: R = sorted(p.map(one, [(k, layers, P, ofi, oth, seed, N, ep) for k in range(10)]))
    Sv = np.array([r[1] for r in R]).T; St = np.array([r[2] for r in R]).T
    print(json.dumps(dict(layers=layers, P=P, ofi=ofi, seed=seed, N=N, edges_per_board=R[0][3], boards=10,
                          val=round(float((Sv.argmax(1) == y[va]).mean()), 4), train=round(float((St.argmax(1) == y[tr]).mean()), 4))), flush=True)
