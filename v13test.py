import numpy as np, json, math
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from v12test import tables
V = {'v13_6000': (True, 6000), 'v12_6000': (False, 6000), 'v13_1500': (True, 1500), 'v12_1500': (False, 1500)}
def run(args):
    v, it = args; dj, ep = V[v]
    L = [32 + 16 * (it['nout'] - 1)] * (2 * math.ceil(math.log2(it['nin'])))
    net = GoldenNet(it['nin'], it['nout'], L, seed=it['seed'], skip=False, disjoint_out=dj)
    r = train_fast(net, it['X'], it['Y'], ep)
    return dict(v=v, g=it['g'], f=it['f'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'])
if __name__ == '__main__':
    T = tables(seed=20261201, base=4000)
    jobs = sorted([(v, it) for v in V for it in T], key=lambda j: -j[1]['nin'] * (2 if '6000' in j[0] else 1))
    with Pool(2) as p:
        R = list(p.imap_unordered(run, jobs, chunksize=1))
    json.dump(R, open('v13test.json', 'w')); print('done', len(R))
