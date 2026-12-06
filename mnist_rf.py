"""(4) local receptive fields in pixel space for MNIST 14x14: each L1 cell draws its 6 input rails from a k x k patch."""
import sys, json, copy, numpy as np
from multiprocessing import Pool
import mnist_size as M
from golden import GoldenNet
from fasthw import train_fast
from digits import predict
def job(a):
    layers, P, ofi, oth, k, seed = a; N, ep = 4096, 500
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    net = GoldenNet(196, 10 * P, layers, seed=seed, skip=False, disjoint_out='all', out_fan_in=ofi, out_theta=oth)
    if k < 14:
        rr = np.random.default_rng(seed + 5)
        for nd in net.layer_nodes[0]:
            c = nd - net.n_src; cy, cx = rr.integers(0, 14 - k + 1, size=2)
            pix = [(cy + i) * 14 + (cx + j) for i in range(k) for j in range(k)]
            rails = [2 * p_ + b for p_ in pix for b in (0, 1)]
            net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    f = train_fast(copy.deepcopy(net), X[tr], np.tile(M.onehot(y[tr]), (1, P)), ep)
    def acc(idx):
        _, Mg = predict(net, f['final'], X[idx]); return float((Mg.reshape(len(idx), P, 10).sum(1).argmax(1) == y[idx]).mean())
    return str(layers), P, ofi, k, seed, round(acc(va), 4), round(acc(tr), 4)
if __name__ == '__main__':
    jobs = [(L, P, o, t, k, s) for (L, P, o, t) in [([96, 60], 1, 24, 8), ([96, 120], 4, 12, 4)] for k in (14, 7, 5, 3) for s in (1, 2)]
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs): print(json.dumps(r), flush=True)
