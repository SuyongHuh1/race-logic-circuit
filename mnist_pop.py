"""MNIST 14x14: readout capacity. out fan-in/theta and population coding (P output dual-rail bits per class, margins summed)."""
import sys, json, copy, numpy as np
from multiprocessing import Pool
import mnist_size as M
from golden import GoldenNet
from fasthw import train_fast
from digits import predict
C = {
 'b96_60_o12':      ([96, 60], 12, 4, 1),
 'b96_60_o24':      ([96, 60], 24, 8, 1),
 'b96_60_o36':      ([96, 60], 36, 12, 1),
 'b96_60_o48':      ([96, 60], 48, 16, 1),
 'b96_120_o24':     ([96, 120], 24, 8, 1),
 'b96_60_P2':       ([96, 60], 12, 4, 2),
 'b96_60_P4':       ([96, 60], 12, 4, 4),
 'b96_120_P4':      ([96, 120], 12, 4, 4),
 'b96_120_P4o24':   ([96, 120], 24, 8, 4),
 'b200_120_P4o24':  ([200, 120], 24, 8, 4),
}
def job(a):
    name, seed, N, ep = a; layers, ofi, oth, P = C[name]
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    net = GoldenNet(196, 10 * P, layers, seed=seed, skip=False, disjoint_out='all', out_fan_in=ofi, out_theta=oth)
    Y = np.tile(M.onehot(y[tr]), (1, P))
    f = train_fast(copy.deepcopy(net), X[tr], Y, ep)
    def acc(idx):
        _, Mg = predict(net, f['final'], X[idx]); s = Mg.reshape(len(idx), P, 10).sum(1); return float((s.argmax(1) == y[idx]).mean())
    E = sum(len(s) for s in net.src)
    return name, seed, E, round(acc(va), 4), round(acc(tr), 4)
if __name__ == '__main__':
    names = sys.argv[1].split(','); seeds = json.loads(sys.argv[2]); N = int(sys.argv[3]); ep = int(sys.argv[4])
    with Pool(2) as p:
        for r in p.imap_unordered(job, [(n, s, N, ep) for n in names for s in seeds]): print(json.dumps(r), flush=True)
