"""Stage 3a (v1.5 -> digits): transfer of v1.5 knobs to the D14 digits net ([96,60], out fan-in 12, out theta 4, parents 'all'),
then leave-one-out ablations back to D14 values. Validation only (seeds 101-115, d.va), 1000 epochs. Pre-registered doc rev55.
Q2 conditions run in 2-tick units: NMAX 63, NMIN 1, EVM 1, margin 3, gray g/2, n_init/2, jitter bits -1 cap 1, accumulator 2 bits.
Usage: python v3/s3d.py <cond> <out>"""
import sys, os, json, copy
Q2 = dict(NMAX='63', NMIN='1', EVM='1', KSUB='1', KCAP='1', ACCW='2')
Q1 = dict(NMAX='127', NMIN='2', EVM='2', KSUB='0', KCAP='99', ACCW='0')
V15 = dict(env=dict(SIG0='2', SIG1='0.5', GMAX='1', THETA='3', **Q2), fan=5, n_init=(10, 30), rmode=1, g=2, margin=3, L=[96, 60])
def mod(base, env=None, **kw):
    c = copy.deepcopy(base); c['env'].update(env or {}); c.update(kw); return c
C = {'d14': dict(env=dict(SIG0='8', SIG1='0.5', GMAX='3', THETA='2,3', **Q1), fan=6, n_init=(20, 60), rmode=0, g=4, margin=6, L=[96, 60]),
     'v15': V15,
     'v15_q1': mod(V15, Q1, n_init=(20, 60), g=4, margin=6),
     'v15_sig8': mod(V15, dict(SIG0='8')), 'v15_gmax3': mod(V15, dict(GMAX='3')), 'v15_th23': mod(V15, dict(THETA='2,3')),
     'v15_fan6': mod(V15, fan=6), 'v15_edge': mod(V15, rmode=0)}
V15F = mod(V15, fan=6)
C.update({'v15f6_q1': mod(V15F, Q1, n_init=(20, 60), g=4, margin=6), 'v15f6_e2000': mod(V15F, E=2000), 'd14_e2000': mod(C['d14'], E=2000),
          'v15f6_fan8': mod(V15F, fan=8), 'd14_fan8': mod(C['d14'], fan=8)})
D = C['d14']
C.update({'d14_sig2': mod(D, dict(SIG0='2')), 'd14_gmax1': mod(D, dict(GMAX='1')), 'd14_th3': mod(D, dict(THETA='3')),
          'd14_cell': mod(D, rmode=1), 'd14_q2': mod(D, Q2, n_init=(10, 30), g=2, margin=3)})
DX = mod(D, dict(THETA='3', GMAX='1'))
C.update({'dx': DX, 'dx_q2nocap': mod(DX, dict(Q2, KCAP='99'), n_init=(10, 30), g=2, margin=3), 'dx_cell': mod(DX, rmode=1)})
C.update({'dx_e2000': mod(DX, E=2000), 'dx_fan8': mod(DX, fan=8), 'dx_g2': mod(DX, g=2), 'dx_g8': mod(DX, g=8),
          'dx_of8': mod(DX, ofan=8), 'dx_of16': mod(DX, ofan=16), 'dx_ot3': mod(DX, oth=3), 'dx_ot5': mod(DX, oth=5)})
DB = mod(DX, oth=3)
C.update({'db_64_48': mod(DB, L=[64, 48, 60]), 'db_80': mod(DB, L=[80, 60]), 'db_128': mod(DB, L=[128, 60])})
cond, out = sys.argv[1], sys.argv[2]; cfg = C[cond]
os.environ.update(cfg['env'])
sys.path.insert(0, '.')
import numpy as np
from multiprocessing import Pool
import dgray as d
from golden import GoldenNet
from digits import onehot, predict
from fasthw_q15 import train_fast
def job(s):
    net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g'])
    r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    pv, M = predict(net, r['final'], X[d.va]); yv = d.y[d.va]
    o = M.astype(float).copy(); tr = o[np.arange(len(yv)), yv].copy(); o[np.arange(len(yv)), yv] = -1e9
    pt, _ = predict(net, r['final'], X[d.tr])
    return dict(c=cond, seed=s, val=float((pv == yv).mean()), marg=float((tr - o.max(1) >= int(cfg['env']['EVM'])).mean()),
                train=float((pt == d.y[d.tr]).mean()), edges=int(len(r['final'])), tok=r['tok_frames'])
if __name__ == '__main__':
    with Pool(2) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(job, range(101, 116)):
            fo.write(json.dumps(r) + '\n'); fo.flush()
