import json, numpy as np, copy
from multiprocessing import Pool
from digits import split, onehot, predict
from golden import GoldenNet
from fasthw import train_fast
X, y, tr, va, te = split()
CF = {'D': ([128, 64, 120], dict(disjoint_out='all', out_fan_in=12, out_theta=4)),
      'A': ([128, 64, 32], dict(disjoint_out=True))}
def job(a):
    k, s = a; L, nk = CF[k]
    net = GoldenNet(64, 10, L, seed=s, skip=False, **nk)
    r = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), 1000)
    _, Mt = predict(net, r['final'], X[tr]); _, Mv = predict(net, r['final'], X[va])
    return k, s, int(sum(len(q) for q in net.src)), Mt, Mv
if __name__ == '__main__':
    with Pool(2) as p: R = list(p.imap_unordered(job, [(k, s) for k in ('D',) for s in range(1, 8)]))
    R = sorted(R, key=lambda r: r[1]); E = R[0][2]
    acc = [(Mv.argmax(1) == y[va]).mean() for *_, Mv in R]; tra = [(Mt.argmax(1) == y[tr]).mean() for _, _, _, Mt, _ in R]
    print(f'D, hardware randomness, 7 seeds: edges {E}  val {np.mean(acc):.1%} ± {np.std(acc):.1%} (min {min(acc):.1%}, max {max(acc):.1%})  train {np.mean(tra):.1%}')
    for n in (2, 3, 5, 7):
        vals = [(np.argmax(sum(R[(i + j) % 7][4] for j in range(n)), 1) == y[va]).mean() for i in range(7)]
        print(f'  ensemble of {n} D nets: edges {n*E:6d}  val {np.mean(vals):.1%} ± {np.std(vals):.1%}')
    np.save('dD_margins.npy', np.array([r[4] for r in R]))
