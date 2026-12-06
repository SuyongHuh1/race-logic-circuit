import numpy as np, json
from multiprocessing import Pool
from collections import defaultdict
from golden import GoldenNet
from fasthw import train_fast
from diag25 import tables, depth
V = {  # name: (net kwargs, train kwargs)
 'base':          ({}, {}),
 'noskip':        (dict(skip=False), {}),
 'ofi12':         (dict(out_fan_in=12), dict(rmode=2)),
 'ofi24':         (dict(out_fan_in=24), dict(rmode=2)),
 'ofi12_th1':     (dict(out_fan_in=12, out_theta=1), dict(rmode=2)),
 'ofi24_th1':     (dict(out_fan_in=24, out_theta=1), dict(rmode=2)),
 'ofi24_th4':     (dict(out_fan_in=24, out_theta=4), dict(rmode=2)),
 'ofi24_c2W4':    (dict(out_fan_in=24), dict(rmode=2, credit=2, W=4)),
 'ofi24_th1_c2W4':(dict(out_fan_in=24, out_theta=1), dict(rmode=2, credit=2, W=4)),
}
def run(args):
    v, it = args
    nk, tk = V[v]
    L = [32 + 16 * (it['nout'] - 1)] * depth(it['nin'])
    net = GoldenNet(it['nin'], it['nout'], L, seed=it['seed'], **nk)
    r = train_fast(net, it['X'], it['Y'], 1500, **tk)
    hid = [n - net.n_src for nodes in net.layer_nodes[:-1] for n in nodes]
    return dict(v=v, g=it['g'], ok=r['ok'], hits=r['hits'], N=r['N'], cov=float(np.mean(r['upd'][hid] > 0)))
if __name__ == '__main__':
    T = tables()
    with Pool(2) as p:
        R = list(p.imap_unordered(run, [(v, it) for v in V for it in T], chunksize=4))
    json.dump(R, open('outfan.json', 'w'))
    by = defaultdict(list)
    for r in R: by[(r['v'], r['g'])].append(r)
    for v in V:
        row = []
        for g in ('3x2', '4x1', '5x1'):
            L = by[(v, g)]; k = sum(r['ok'] for r in L)
            row.append(f"{k:2d}/30 ({np.mean([r['hits']/r['N'] for r in L]):.1%}, hid {np.mean([r['cov'] for r in L]):.0%})")
        print(f'{v:15s} ' + '  '.join(row), flush=True)
