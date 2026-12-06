"""One-vs-rest race across boards, v2: same net seed for every class (one bitstream), optional local receptive fields."""
import sys, json, copy, numpy as np
from multiprocessing import Pool
import mnist_size as M
from golden import GoldenNet
from fasthw import train_fast
from digits import predict
def make(layers, P, ofi, oth, seed, rf):
    net = GoldenNet(196, P, layers, seed=seed, skip=False, disjoint_out='all', out_fan_in=ofi, out_theta=oth)
    if rf:
        rr = np.random.default_rng(seed + 5)
        for nd in net.layer_nodes[0]:
            c = nd - net.n_src; cy, cx = rr.integers(0, 14 - rf + 1, size=2)
            rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(rf) for j in range(rf) for b in (0, 1)]
            net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
def one(a):
    k, layers, P, ofi, oth, seed, same, rf = a; N, ep = 4096, 500
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    net = make(layers, P, ofi, oth, seed if same else seed * 100 + k, rf)
    f = train_fast(copy.deepcopy(net), X[tr], np.tile((y[tr] == k).astype(np.int64)[:, None], (1, P)), ep)
    _, Mv = predict(net, f['final'], X[va]); _, Mt = predict(net, f['final'], X[tr])
    return k, Mv.sum(1).tolist(), Mt.sum(1).tolist(), sum(len(s) for s in net.src)
if __name__ == '__main__':
    tag = sys.argv[1]; layers = json.loads(sys.argv[2]); P, ofi, oth, seed, same, rf = map(int, sys.argv[3:9])
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); va = np.arange(50000, 60000)
    with Pool(2) as p: R = sorted(p.map(one, [(k, layers, P, ofi, oth, seed, same, rf) for k in range(10)]))
    Sv = np.array([q[1] for q in R]).T; St = np.array([q[2] for q in R]).T
    print(json.dumps(dict(tag=tag, layers=layers, P=P, ofi=ofi, seed=seed, same=same, rf=rf, edges_per_board=R[0][3],
                          val=round(float((Sv.argmax(1) == y[va]).mean()), 4), train=round(float((St.argmax(1) == y[tr]).mean()), 4))), flush=True)
