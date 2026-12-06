"""P2.5: frozen spec v1.1 on pre-registered random truth tables + dev comparison + ablations."""
import numpy as np, json, math, sys
from multiprocessing import Pool
from racesim import task
from golden import GoldenNet
from fasthw import train_fast

def arch(nin, nout, shallow=False):
    depth = 2 if shallow else 2 * math.ceil(math.log2(nin))
    return [32 + 16 * (nout - 1)] * depth

def bits(v, n): return [(v >> q) & 1 for q in range(n)]

def make_tables():
    rng = np.random.default_rng(20261129)
    T = []
    for nin in (3, 4, 5):
        for nout in (1, 2):
            for f in range(30):
                X = [bits(v, nin) for v in range(2 ** nin)]
                cols = []
                for _ in range(nout):
                    while True:
                        c = rng.integers(0, 2, 2 ** nin)
                        if 0 < c.sum() < 2 ** nin: break
                    cols.append(c)
                Y = [[int(cols[o][v]) for o in range(nout)] for v in range(2 ** nin)]
                T.append(dict(group=f'{nin}x{nout}', nin=nin, nout=nout, f=f, X=X, Y=Y, seed=1000 + f))
    return T

VARIANTS = {'frozen': {}, 'A1_nojitter': dict(kmode=1), 'A2_const_jitter': dict(kmode=2),
            'A3_cell_rand': dict(rmode=1), 'A4_seq_order': dict(order=1), 'A5_shallow': 'shallow',
            'A6_margin0': dict(margin=0), 'B1_reheat': dict(reheat=30)}

def run_one(args):
    name, item = args
    opt = VARIANTS[name]
    L = arch(item['nin'], item['nout'], shallow=(opt == 'shallow'))
    kw = {} if opt == 'shallow' else opt
    net = GoldenNet(item['nin'], item['nout'], L, seed=item['seed'])
    r = train_fast(net, item['X'], item['Y'], 1500, **kw)
    return dict(variant=name, group=item['group'], f=item['f'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'])

if __name__ == '__main__':
    T = make_tables()
    dev = []
    for tk in ('xor', 'parity3', 'adder2'):
        X, Y = task(tk)
        for s in range(1000, 1030):
            dev.append(dict(group='dev_' + tk, nin=len(X[0]), nout=len(Y[0]), f=s - 1000, X=X, Y=Y, seed=s))
    jobs = [('frozen', it) for it in T + dev]
    jobs += [(v, it) for v in VARIANTS if v != 'frozen' for it in T if it['nin'] in (3, 4)]
    with Pool(2) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(run_one, jobs, chunksize=2)):
            res.append(r)
            if i % 100 == 0: print(i, len(jobs), flush=True)
    json.dump(res, open('p25_results.json', 'w'))
    print('done', len(res))
