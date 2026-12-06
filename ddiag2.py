import json, numpy as np, copy
from multiprocessing import Pool
from digits import split, onehot, predict
from golden import GoldenNet
from fasthw import train_fast
X, y, tr, va, te = split()
V = {  # name: (layers, net kwargs, train kwargs)
 'base [128,64,32] m6':        ([128, 64, 32], dict(disjoint_out=True), {}),
 'margin 12':                  ([128, 64, 32], dict(disjoint_out=True), dict(margin=12)),
 'margin 20':                  ([128, 64, 32], dict(disjoint_out=True), dict(margin=20)),
 'out theta=1 (OR of 6)':      ([128, 64, 32], dict(disjoint_out=True, out_theta=1), {}),
 'out theta=3':                ([128, 64, 32], dict(disjoint_out=True, out_theta=3), {}),
 'hash-rand control':          ([128, 64, 32], dict(disjoint_out=True), dict(rmode=2)),
 'out fan-in 12, w240 disj':   ([128, 64, 240], dict(disjoint_out='all', out_fan_in=12), dict(rmode=2)),
 'out fan-in 12, th4, w240':   ([128, 64, 240], dict(disjoint_out='all', out_fan_in=12, out_theta=4), dict(rmode=2)),
}
def job(a):
    name, s = a; L, nk, tk = V[name]
    net = GoldenNet(64, 10, L, seed=s, skip=False, **nk)
    r = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), 1000, **tk)
    pt, _ = predict(net, r['final'], X[tr]); pv, Mv = predict(net, r['final'], X[va])
    srt = np.sort(Mv, 1); gap = srt[:, -1] - srt[:, -2]
    return dict(name=name, s=s, train=(pt == y[tr]).mean(), val=(pv == y[va]).mean(),
                gap_err=float(np.median(gap[pv != y[va]])) if (pv != y[va]).any() else 0, gap_ok=float(np.median(gap[pv == y[va]])),
                edges=int(sum(len(q) for q in net.src)))
if __name__ == '__main__':
    with Pool(2) as p: R = list(p.imap_unordered(job, [(v, s) for v in V for s in range(1, 6)]))
    json.dump(R, open('ddiag2.json', 'w'), default=float)
    for name in V:
        S = [r for r in R if r['name'] == name]
        print(f"{name:26s} edges {S[0]['edges']:5d}  train {np.mean([r['train'] for r in S]):.1%}  val {np.mean([r['val'] for r in S]):.1%} ± {np.std([r['val'] for r in S]):.1%}"
              f"   top1-top2 gap: correct {np.mean([r['gap_ok'] for r in S]):.0f} / wrong {np.mean([r['gap_err'] for r in S]):.0f} cycles", flush=True)
