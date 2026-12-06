"""Pre-registered v1.2 test (gen seed 20261130, net seeds 3000+f) + factor separation + v1.1 comparison."""
import numpy as np, json, math
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from p25 import bits, make_tables as old_tables
def tables(seed=20261130, groups=((3,1),(3,2),(4,1),(4,2),(5,1),(5,2),(6,1),(6,2)), base=3000):
    rng = np.random.default_rng(seed); T = []
    for nin, nout in groups:
        for f in range(30):
            X = [bits(v, nin) for v in range(2 ** nin)]; cols = []
            for _ in range(nout):
                while True:
                    c = rng.integers(0, 2, 2 ** nin)
                    if 0 < c.sum() < 2 ** nin: break
                cols.append(c)
            T.append(dict(g=f'{nin}x{nout}', nin=nin, nout=nout, f=f, X=X,
                          Y=[[int(cols[o][v]) for o in range(nout)] for v in range(2 ** nin)], seed=base + f))
    return T
V = {  # name: (skip, epochs, train kwargs)
 'v12':          (False, 6000, {}),
 'v11':          (True, 1500, {}),
 'v12_skip':     (True, 6000, {}),
 'v12_ep1500':   (False, 1500, {}),
 'v12_const5':   (False, 6000, dict(kmode=3, kconst=5)),
}
def run(args):
    v, it, tag = args; skip, ep, kw = V[v]
    L = [32 + 16 * (it['nout'] - 1)] * (2 * math.ceil(math.log2(it['nin'])))
    net = GoldenNet(it['nin'], it['nout'], L, seed=it['seed'], skip=skip)
    r = train_fast(net, it['X'], it['Y'], ep, **kw)
    return dict(set=tag, v=v, g=it['g'], f=it['f'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'])
if __name__ == '__main__':
    T = tables()
    old = [dict(it, g=it['group']) for it in old_tables()]
    jobs = [(v, it, 'new') for v in V for it in T] + [('v12', it, 'old') for it in old]
    jobs.sort(key=lambda j: -j[1]['nin'])  # long jobs first
    with Pool(2) as p:
        R = list(p.imap_unordered(run, jobs, chunksize=1))
    json.dump(R, open('v12test.json', 'w'))
    print('done', len(R))
