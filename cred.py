import numpy as np, json, math, sys
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from diag25 import tables, depth
V = {'base': {}}
for W in (1, 2, 4): V[f'c1_W{W}'] = dict(credit=1, W=W)
for W in (1, 2, 4, 8): V[f'c2_W{W}'] = dict(credit=2, W=W)
def run(args):
    v, it = args
    L = [32 + 16 * (it['nout'] - 1)] * depth(it['nin'])
    net = GoldenNet(it['nin'], it['nout'], L, seed=it['seed'])
    r = train_fast(net, it['X'], it['Y'], 1500, **V[v])
    nsrc = net.n_src
    cov = [float(np.mean(r['upd'][[n - nsrc for n in nodes]] > 0)) for nodes in net.layer_nodes]
    return dict(v=v, g=it['g'], f=it['f'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'], cov=cov)
if __name__ == '__main__':
    T = tables()
    with Pool(2) as p:
        R = list(p.imap_unordered(run, [(v, it) for v in V for it in T], chunksize=4))
    json.dump(R, open('cred.json', 'w'))
    from collections import defaultdict
    by = defaultdict(list)
    for r in R: by[(r['v'], r['g'])].append(r)
    for v in V:
        row = []
        for g in ('3x2', '4x1', '5x1'):
            L = by[(v, g)]; k = sum(r['ok'] for r in L); pa = np.mean([r['hits'] / r['N'] for r in L])
            cv = np.mean([r['cov'][-2] for r in L])
            row.append(f'{k:2d}/30 ({pa:.1%}, top {cv:.0%})')
        print(f'{v:8s} ' + '  '.join(row))
