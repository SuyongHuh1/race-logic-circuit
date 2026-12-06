"""3-4 stage 2 (model v2.0): bit-width / unit conditions on spec_st1v2 (token-rate noise), dev 270 tables + XOR [24,24] & parity3 [24,24,24] net seeds 0-29.
Usage: python v3/st2v2.py <cond> <out>. Env: EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 (+ EMAB/EMAS per cond)."""
import sys, os, json, math
C = {'base': dict(Q=1), 'Q2': dict(Q=2), 'Q4': dict(Q=4), 'nmax63': dict(Q=1, nmax=63),
     'Q2acc2': dict(Q=2, accw=2), 'Q2acc3': dict(Q=2, accw=3), 'Q2e6s2': dict(Q=2, env=dict(EMAB='6', EMAS='2')), 'Q2e8s2': dict(Q=2, env=dict(EMAB='8', EMAS='2')),
     'Q2e8s3': dict(Q=2, env=dict(EMAB='8', EMAS='3')), 'Q2e4s2': dict(Q=2, env=dict(EMAB='4', EMAS='2')),
     'fin': dict(Q=2, accw=2, env=dict(EMAB='6', EMAS='2')),
     'cell': dict(Q=2, accw=2, env=dict(CELLTOK='1')), 'min2': dict(Q=2, accw=2, env=dict(EMAB='6', EMAS='2', TOKMIN='3')),
     'v15': dict(Q=2, accw=2, kcap=1, env=dict(TOKMODE='0', SIG0='2', SIG1='0.5')), 'v15esc': dict(Q=2, accw=2, kcap=1, env=dict(TOKMODE='0', SIG0='2', SIG1='0.5', ESC='40')),
     'v15nocap': dict(Q=2, accw=2, env=dict(TOKMODE='0', SIG0='2', SIG1='0.5')), 'tstall': dict(Q=2, accw=2, env=dict(EMAB='6', EMAS='2', TSTALL='200')), 'trup': dict(Q=2, accw=2, env=dict(EMAB='6', EMAS='2', TRUP='1')),
     'fin_ideal': dict(Q=2, accw=2, rmode=2, order=2, env=dict(EMAB='6', EMAS='2'))}
cond, outp = sys.argv[1], sys.argv[2]; cfg = dict(C[cond]); os.environ.update(cfg.pop('env', {}))
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
import numpy as np
from multiprocessing import Pool
from golden import GoldenNet
from fasthw_s2 import train_s2
from v12test import tables
from racesim import task
SP = json.load(open('v3/spec_st1v2.json'))
def run(it):
    w = SP['w']; depth = math.ceil(math.log2(it['nin'])) + 1
    L = it.get('L') or [w + (w // 2) * (it['nout'] - 1)] * depth
    net = GoldenNet(it['nin'], it['nout'], L, fan_in=SP['fan'], theta_choices=tuple(SP['th']), seed=it['seed'], n_init=tuple(SP['n_init']), skip=False, disjoint_out=True)
    kw = dict(rmode=1, order=1); kw.update(cfg)
    r = train_s2(net, it['X'], it['Y'], 6000, margin=SP['M'], nseed=it['seed'], **kw)
    return dict(c=cond, g=it['g'], f=it['f'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'])
if __name__ == '__main__':
    T = [] if os.environ.get('NOTAB') else tables(seed=int(os.environ.get('TSEED', 20261203)), groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=int(os.environ.get('TBASE', 3000)))
    for tk, L, g in (('xor', [24, 24], 'xor'), ('parity3', [24, 24, 24], 'par')):
        X, Y = task(tk); X = np.asarray(X); Y = np.asarray(Y)
        T += [dict(g=g, f=s, seed=s, nin=X.shape[1], nout=Y.shape[1], X=X, Y=Y, L=L) for s in range(int(os.environ.get('S0', 0)), int(os.environ.get('S0', 0)) + int(os.environ.get('SN', 30)))]
    with Pool(2) as p, open(outp, 'a') as fo:
        for r in p.imap_unordered(run, T, chunksize=1): fo.write(json.dumps(r) + '\n'); fo.flush()
