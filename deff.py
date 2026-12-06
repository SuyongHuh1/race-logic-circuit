import json, numpy as np, copy
from multiprocessing import Pool
from digits import split, onehot, predict
from golden import GoldenNet
from fasthw import train_fast
X, y, tr, va, te = split()
V = {  # name: (layers, net kwargs, train kwargs)
 'A current [128,64,32] f6':            ([128, 64, 32], dict(disjoint_out=True), {}),
 'G current, hash-rand control':        ([128, 64, 32], dict(disjoint_out=True), dict(rmode=2)),
 'C f12 th4, shared parents [..,32]':   ([128, 64, 32], dict(disjoint_out=True, out_fan_in=12, out_theta=4), dict(rmode=2)),
 'D f12 th4, 2x reuse [..,120]':        ([128, 64, 120], dict(disjoint_out='all', out_fan_in=12, out_theta=4), dict(rmode=2)),
 'B f12 th4, disjoint [..,240]':        ([128, 64, 240], dict(disjoint_out='all', out_fan_in=12, out_theta=4), dict(rmode=2)),
 'E f9 th3, disjoint [..,180]':         ([128, 64, 180], dict(disjoint_out='all', out_fan_in=9, out_theta=3), dict(rmode=2)),
 'H f6, disjoint [..,120]':             ([128, 64, 120], dict(disjoint_out='all'), {}),
}
def one(L, nk, tk, s):
    net = GoldenNet(64, 10, L, seed=s, skip=False, **nk)
    r = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), 1000, **tk)
    _, Mv = predict(net, r['final'], X[va])
    return Mv, int(sum(len(q) for q in net.src))
def job(a):
    name, s = a; L, nk, tk = V[name]; Mv, E = one(L, nk, tk, s)
    return dict(name=name, s=s, val=float((Mv.argmax(1) == y[va]).mean()), edges=E, M=Mv.tolist())
if __name__ == '__main__':
    with Pool(2) as p: R = list(p.imap_unordered(job, [(v, s) for v in V for s in range(1, 6)]))
    json.dump(R, open('deff.json', 'w'))
    for name in V:
        S = [r for r in R if r['name'] == name]; acc = [r['val'] for r in S]
        print(f"{name:36s} edges {S[0]['edges']:5d}  val {np.mean(acc):.1%} ± {np.std(acc):.1%}", flush=True)
    A = sorted([r for r in R if r['name'].startswith('A ')], key=lambda r: r['s'])
    pair = [np.argmax(np.array(A[i]['M']) + np.array(A[(i + 1) % 5]['M']), 1) for i in range(5)]
    print(f"{'F ensemble of 2 current nets':36s} edges {2*A[0]['edges']:5d}  val {np.mean([(p == y[va]).mean() for p in pair]):.1%} ± {np.std([(p == y[va]).mean() for p in pair]):.1%}")
