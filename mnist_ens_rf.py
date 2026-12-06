"""Fair baseline with the same receptive-field trick: 10 multiclass single-board nets ([96,60] o12, rf k), margins summed."""
import sys, json, copy, numpy as np
from multiprocessing import Pool
import mnist_size as M, mnist_ovr2 as O
from fasthw import train_fast
from digits import predict
def one(a):
    seed, rf, P = a; N, ep = 4096, 500
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    net = O.make([96, 60], 10 * P, 12, 4, seed, rf)
    f = train_fast(copy.deepcopy(net), X[tr], np.tile(M.onehot(y[tr]), (1, P)), ep)
    _, Mv = predict(net, f['final'], X[va]); return Mv.reshape(len(va), P, 10).sum(1).tolist(), sum(len(s) for s in net.src)
if __name__ == '__main__':
    seed, rf = int(sys.argv[1]), int(sys.argv[2])
    X, y = M.load(); va = np.arange(50000, 60000)
    with Pool(2) as p: R = p.map(one, [(seed * 100 + k, rf, 1) for k in range(10)])
    S = sum(np.array(q[0]) for q in R); single = [float((np.array(q[0]).argmax(1) == y[va]).mean()) for q in R]
    print(json.dumps(dict(tag='ens10_rf', seed=seed, rf=rf, edges=sum(q[1] for q in R), val=round(float((S.argmax(1) == y[va]).mean()), 4),
                          single_board_mean=round(float(np.mean(single)), 4))), flush=True)
