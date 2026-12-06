"""v3 S2: hardware approximations re-judged on the final spec (v3/spec.json) and v1.3 structure, dev set 20261203.
Usage: EVM=2 [SIG0 SIG1 GMAX via spec] python v3/s2.py <cond> <out>"""
import sys, os, json, math, copy
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
from multiprocessing import Pool
from golden import GoldenNet
from fasthw_s2 import train_s2
from v12test import tables
SP = json.load(open('v3/spec.json'))
C = {'base': {}, 'cont16': dict(R=16), 'gauss_edge': dict(nmode=1), 'gauss_cell': dict(nmode=2), 'b3': dict(nmode=3),
     'Q2': dict(Q=2), 'Q4': dict(Q=4), 'nmax63': dict(nmax=63), 'nmax127': dict(nmax=127), 'nmax255': dict(nmax=255), 'slot_edge': dict(rmode=0), 'nmax31': dict(nmax=31), 'acc2': dict(accw=2), 'acc3': dict(accw=3), 'acc4': dict(accw=4), 'acc6': dict(accw=6), 'kcap2': dict(kcap=2), 'kcap1': dict(kcap=1), 'Q2b': dict(Q=2), 'Q4': dict(Q=4), 'Q2acc2': dict(Q=2, accw=2), 'Q2acc3': dict(Q=2, accw=3), 'Q2acc4': dict(Q=2, accw=4), 'Q2acc6': dict(Q=2, accw=6), 'Q2kcap1': dict(Q=2, kcap=1), 'fin': dict(Q=2, accw=2, kcap=1), 'fin_k2': dict(Q=2, accw=2, kcap=2), 'fin_k99': dict(Q=2, accw=2, kcap=99), 'fin_ideal': dict(Q=2, accw=2, kcap=1, rmode=2, order=2), 'fin_rand_ideal': dict(Q=2, accw=2, kcap=1, rmode=2), 'fin_order_ideal': dict(Q=2, accw=2, kcap=1, order=2)}
def run(a):
    cond, it = a
    w = SP['w']; depth = 2 * math.ceil(math.log2(it['nin'])) if SP['depth'] == 'std' else math.ceil(math.log2(it['nin'])) + 1
    net = GoldenNet(it['nin'], it['nout'], [w + (w // 2) * (it['nout'] - 1)] * depth, fan_in=SP['fan'], theta_choices=tuple(SP['th']),
                    seed=it['seed'], n_init=tuple(SP['n_init']), skip=False, disjoint_out=True)
    kw = dict(rmode=SP['rmode'], order=SP['order']); kw.update(C[cond])
    r = train_s2(net, it['X'], it['Y'], SP['E'], margin=SP['M'], nseed=it['seed'], **kw)
    return dict(c=cond, g=it['g'], f=it['f'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'])
if __name__ == '__main__':
    cond, outp = sys.argv[1], sys.argv[2]
    T = tables(seed=20261203, groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=3000)
    with Pool(2) as p, open(outp, 'a') as fo:
        for r in p.imap_unordered(run, [(cond, it) for it in T], chunksize=1):
            fo.write(json.dumps(r) + '\n'); fo.flush()
