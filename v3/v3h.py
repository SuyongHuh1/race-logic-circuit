"""v3-H: re-judge training settings on proposed model v1.3 + v2 stop (EVM=2). Dev set seed 20261203 (no test set)."""
import sys, json, math, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from v12test import tables
V = {'base': ({}, {}), 'nojitter': ({}, dict(kmode=1)), 'const5': ({}, dict(kmode=3, kconst=5)),
     'cellrand': ({}, dict(rmode=1)), 'seqorder': ({}, dict(order=1)), 'margin0': ({}, dict(margin=0)),
     'margin3': ({}, dict(margin=3)), 'margin12': ({}, dict(margin=12)), 'init_narrow': (dict(n_init=(35, 45)), {})}
def run(a):
    v, it, E = a; nk, tk = V[v]
    L = [32 + 16 * (it['nout'] - 1)] * (2 * math.ceil(math.log2(it['nin'])))
    net = GoldenNet(it['nin'], it['nout'], L, seed=it['seed'], skip=False, disjoint_out=True, **nk)
    r = train_fast(net, it['X'], it['Y'], E, **tk)
    d = [int(r['dly'][c, j]) for c in range(len(r['fan'])) for j in range(r['fan'][c])] if v == 'base' else None
    return dict(v=v, g=it['g'], f=it['f'], E=E, ok=bool(r['ok']), hits=int(r['hits']), N=int(r['N']), epochs=int(r['epochs']), dly=d)
if __name__ == '__main__':
    E = int(sys.argv[1]); out = sys.argv[2]
    T = tables(seed=20261203, groups=((3,1),(4,1),(4,2),(5,1),(5,2)), base=3000)
    jobs = sorted([(v, it, E) for v in V for it in T], key=lambda j: -j[1]['nin'])
    with Pool(2) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            fo.write(json.dumps(r) + '\n'); fo.flush()
