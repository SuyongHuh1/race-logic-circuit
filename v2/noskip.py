import numpy as np, json
from multiprocessing import Pool
from collections import defaultdict
from golden import GoldenNet
from fasthw import train_fast
from p25 import bits
from diag25 import depth
def tables():
    rng = np.random.default_rng(777); T = []
    for nin, nout in ((3, 2), (4, 1), (4, 2), (5, 1), (5, 2)):
        for f in range(30):
            X = [bits(v, nin) for v in range(2 ** nin)]; cols = []
            for _ in range(nout):
                while True:
                    c = rng.integers(0, 2, 2 ** nin)
                    if 0 < c.sum() < 2 ** nin: break
                cols.append(c)
            T.append(dict(g=f'{nin}x{nout}', nin=nin, nout=nout, X=X,
                          Y=[[int(cols[o][v]) for o in range(nout)] for v in range(2 ** nin)], seed=2000 + f))
    return T
V = {
 'base':              ({}, {}, 1500),
 'noskip':            (dict(skip=False), {}, 1500),
 'noskip_oth4':       (dict(skip=False, out_fan_in=24, out_theta=4), dict(rmode=2), 1500),
 'noskip_c2W4':       (dict(skip=False), dict(credit=2, W=4), 1500),
 'noskip_ep6000':     (dict(skip=False), {}, 6000),
 'noskip_kc5':        (dict(skip=False), dict(kmode=3, kconst=5), 1500),
}
def run(args):
    v, it = args; nk, tk, ep = V[v]
    L = [32 + 16 * (it['nout'] - 1)] * depth(it['nin'])
    net = GoldenNet(it['nin'], it['nout'], L, seed=it['seed'], **nk)
    r = train_fast(net, it['X'], it['Y'], ep, **tk)
    return dict(v=v, g=it['g'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'])
if __name__ == '__main__':
    T = tables()
    with Pool(2) as p:
        R = list(p.imap_unordered(run, [(v, it) for v in V for it in T], chunksize=4))
    json.dump(R, open('noskip.json', 'w'))
    by = defaultdict(list)
    for r in R: by[(r['v'], r['g'])].append(r)
    G = ('3x2', '4x1', '4x2', '5x1', '5x2')
    print(' ' * 15 + ''.join(f'{g:>17s}' for g in G))
    for v in V:
        row = []
        for g in G:
            L = by[(v, g)]; k = sum(r['ok'] for r in L)
            row.append(f"{k:2d}/30 ({np.mean([r['hits']/r['N'] for r in L]):.1%})")
        print(f'{v:15s}' + ''.join(f'{c:>17s}' for c in row), flush=True)
