"""Why does digital v1.5 fail on 2-input XOR [24,24]? Leave-one-out from v1.5 toward v1.4 values, 30 net seeds, cap 6000. fasthw_q15."""
import sys, os, json, copy
Q2 = dict(NMAX='63', NMIN='1', TLATE='60', EVM='1', KSUB='1', KCAP='1')
B = dict(env=dict(THETA='3', GMAX='1', SIG0='2', SIG1='0.5', ACCW='0', **Q2), fan=5, ninit=(10, 30), margin=3, rmode=1)
def mod(env=None, **kw):
    c = copy.deepcopy(B); c['env'].update(env or {}); c.update(kw); return c
C = {'tok_round': mod(dict(TOKMODE='1')), 'tok_ceil': mod(dict(TOKMODE='2')), 'esc10': mod(dict(ESC='10')), 'esc40': mod(dict(ESC='40')), 'v15': B, 'kcap2': mod(dict(KCAP='2')), 'kcap_off': mod(dict(KCAP='99')), 'kcap_off_ksub0': mod(dict(KCAP='99', KSUB='0')), 'sig0_8': mod(dict(SIG0='8')),
     'gmax3': mod(dict(GMAX='3')), 'th23': mod(dict(THETA='2,3')), 'fan6': mod(fan=6), 'edge_rand': mod(rmode=0),
     'tlate20': mod(dict(TLATE='20')), 'q1': mod(dict(NMAX='127', NMIN='2', TLATE='120', EVM='2', KSUB='0'), ninit=(20, 60), margin=6),
     'v14': dict(env=dict(THETA='2,3', GMAX='3', SIG0='8', SIG1='0.5', ACCW='0', NMAX='127', NMIN='2', TLATE='40', EVM='2', KSUB='0', KCAP='99'), fan=6, ninit=(20, 60), margin=6, rmode=1)}
cond, task = sys.argv[1], sys.argv[2]; cfg = C[cond]; os.environ.update(cfg['env'])
sys.path.insert(0, '.')
import numpy as np
from racesim import task as T
from golden import GoldenNet
from fasthw_q15 import train_fast
X, Y = T(task); X = np.asarray(X); Y = np.asarray(Y); L = {'xor': [24, 24], 'parity3': [24, 24, 24]}[task]
for s in range(int(os.environ.get('S0', 0)), int(os.environ.get('S1', 30))):
    net = GoldenNet(len(X[0]), len(Y[0]), L, fan_in=cfg['fan'], seed=s, n_init=cfg['ninit'], skip=False, disjoint_out=True)
    r = train_fast(copy.deepcopy(net), X, Y, 6000, rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    print(json.dumps(dict(c=cond, task=task, seed=s, ok=bool(r['ok']), hits=int(r['hits']), ep=int(r['epochs']), hist_tail=r['hist'][-3:].tolist(), clip=r['clip'].tolist())), flush=True)
