import json, numpy as np
from multiprocessing import Pool
from digits import run, build
V = [('v1.3 [128,64,32]', [128, 64, 32], True), ('all-disjoint [128,64,32] (reuse)', [128, 64, 32], 'all'),
     ('v1.3 [128,64,120] (width control)', [128, 64, 120], True), ('all-disjoint [128,64,120]', [128, 64, 120], 'all'),
     ('all-disjoint [128,120]', [128, 120], 'all'), ('v1.3 [128,120]', [128, 120], True)]
def share(L, dj, s):
    net = build(L, s, dj); ns = net.n_src
    par = [set(net.src[o - ns]) for o in net.out_nodes]
    return np.mean([len(par[i] & par[j]) for i in range(20) for j in range(i + 1, 20)])
def job(a):
    (name, L, dj), s = a; r = run(L, s, 1000, disjoint=dj); r['name'] = name; return r
if __name__ == '__main__':
    with Pool(2) as p: R = list(p.imap_unordered(job, [(v, s) for v in V for s in range(1, 6)]))
    json.dump(R, open('ddiag.json', 'w'))
    for name, L, dj in V:
        S = [r for r in R if r['name'] == name]
        print(f"{name:34s} edges {S[0]['edges']:5d}  shared parents/pair {share(L, dj, 1):.2f}  "
              f"train {np.mean([r['train_acc'] for r in S]):.1%}  val {np.mean([r['eval_acc'] for r in S]):.1%} ± {np.std([r['eval_acc'] for r in S]):.1%}", flush=True)
