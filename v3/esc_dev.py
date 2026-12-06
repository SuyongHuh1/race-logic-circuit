"""Digital v1.5 noise-cap escape (ESC) on dev 270 tables, fasthw_q15 in 2-tick units. Usage: <cond> <out>."""
import sys, os, json, math, copy
C = {'k1': {}, 'k1_esc10': dict(ESC='10'), 'k1_esc40': dict(ESC='40'), 'nocap': dict(KCAP='99'), 'tok_round': dict(TOKMODE='1'), 'tok_ceil': dict(TOKMODE='2')}
cond, outp = sys.argv[1], sys.argv[2]
os.environ.update(dict(THETA='3', GMAX='1', SIG0='2', SIG1='0.5', ACCW='0', NMAX='63', NMIN='1', TLATE='60', EVM='1', KSUB='1', KCAP='1')); os.environ.update(C[cond])
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
from multiprocessing import Pool
from golden import GoldenNet
from fasthw_q15 import train_fast
from v12test import tables
def run(it):
    L = [24 + 12 * (it['nout'] - 1)] * (math.ceil(math.log2(it['nin'])) + 1)
    net = GoldenNet(it['nin'], it['nout'], L, fan_in=5, seed=it['seed'], n_init=(10, 30), skip=False, disjoint_out=True)
    r = train_fast(copy.deepcopy(net), it['X'], it['Y'], 6000, rmode=1, order=1, margin=3)
    return dict(c=cond, g=it['g'], f=it['f'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'])
if __name__ == '__main__':
    T = tables(seed=int(os.environ.get('TSEED', 20261203)), groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=int(os.environ.get('TBASE', 3000)))
    G = os.environ.get('ONLYG')
    if G: T = [t for t in T if t['g'] == G]
    with Pool(2) as p, open(outp, 'a') as fo:
        for r in p.imap_unordered(run, T, chunksize=1): fo.write(json.dumps(r) + '\n'); fo.flush()
