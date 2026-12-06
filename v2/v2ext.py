"""v2 epoch-cap rule (plan 3-1): main-condition batches with >5% runs ending at the cap, rerun at 2x cap (anneal schedule stretched)."""
import json, math, sys
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from racesim import task
from p25 import make_tables, arch
from v12test import tables as t12
from p25 import make_tables as old_tables
def run(job):
    exp, g, it, ep, skip, dj = job
    L = arch(it['nin'], it['nout']) if exp == 'p25' else [32 + 16 * (it['nout'] - 1)] * (2 * math.ceil(math.log2(it['nin'])))
    kw = dict(seed=it['seed'])
    if exp != 'p25': kw.update(skip=skip)
    if dj: kw.update(disjoint_out=True)
    net = GoldenNet(it['nin'], it['nout'], L, **kw)
    r = train_fast(net, it['X'], it['Y'], ep)
    return dict(exp=exp, g=g, f=it['f'], ep_cap=ep, ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'])
if __name__ == '__main__':
    jobs = []
    for it in make_tables(): jobs.append(('p25', it['group'], it, 3000, True, False))
    for tk in ('xor', 'parity3', 'adder2'):
        X, Y = task(tk)
        for s in range(1000, 1030): jobs.append(('p25', 'dev_' + tk, dict(nin=len(X[0]), nout=len(Y[0]), f=s - 1000, X=X, Y=Y, seed=s), 3000, True, False))
    for it in t12():
        if it['g'] in ('5x1', '6x1', '6x2'): jobs.append(('v12', it['g'], it, 12000, False, False))
    for it in old_tables():
        if it['group'] == '5x2': jobs.append(('v12_oldset', '5x2', dict(it, g='5x2'), 12000, False, False))
    for it in t12(seed=20261201, base=4000):
        if it['g'] == '6x1': jobs.append(('v13', '6x1', it, 12000, False, True))
    jobs.sort(key=lambda j: -j[3] * j[2]['nin'])
    with Pool(2) as p:
        R = list(p.imap_unordered(run, jobs, chunksize=1))
    json.dump(R, open('v2ext.json', 'w')); print('done', len(R))
