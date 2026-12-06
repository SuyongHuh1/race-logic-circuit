"""3-5 stage 2 (model v2.1, TSTALL default 200): bit-width / unit conditions on spec_st1v2 (token-rate noise), dev 270 tables + XOR [24,24] & parity3 [24,24,24] net seeds 0-29.
Usage: python v3/st2v21.py <cond> <out>. Env: EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 (+ EMAB/EMAS per cond)."""
import sys, os, json, math
UQ = int(os.environ.get('UQ', 2)); UA = int(os.environ.get('UA', 0)); UE = json.loads(os.environ.get('UE', '{}')); US = os.environ.get('US', '200')
E6 = dict(EMAB='6', EMAS='2')
def _c(Q, accw=0, **env): return dict(Q=Q, accw=accw, env=env)
C = {'base': _c(1), 'Q2': _c(2), 'Q4': _c(4), 'nmax63': dict(Q=1, nmax=63),
     'acc2': _c(UQ, 2), 'acc3': _c(UQ, 3),
     'e4': _c(UQ, UA, EMAB='4', EMAS='2'), 'e6': _c(UQ, UA, **E6), 'e8': _c(UQ, UA, EMAB='8', EMAS='2'), 'e8s3': _c(UQ, UA, EMAB='8', EMAS='3'),
     'S32': _c(UQ, UA, TSTALL='32', **UE), 'S64': _c(UQ, UA, TSTALL='64', **UE), 'S128': _c(UQ, UA, TSTALL='128', **UE), 'S200': _c(UQ, UA, TSTALL='200', **UE),
     'S0': _c(UQ, UA, TSTALL='0', **UE), 'Sb3': _c(UQ, UA, TSTALL=US, TBOOST='1', **UE),
     'fin': _c(UQ, UA, TSTALL=US, **UE), 'fin_ideal': dict(Q=UQ, accw=UA, rmode=2, order=2, env=dict(TSTALL=US, **UE)),
     'v15esc': dict(Q=2, accw=2, kcap=1, env=dict(TOKMODE='0', SIG0='2', SIG1='0.5', ESC='40', TSTALL='0')),
     'v21': _c(UQ, UA, TSTALL='128', TBOOST='1', **UE), 'v22': _c(UQ, UA, TSTALL='128', TBOOST='1', TOKMX='2', TBLEN='32', **UE),
     'v22m': _c(UQ, UA, TSTALL='0', TOKMX='2', **UE), 'v22b': _c(UQ, UA, TSTALL='128', TBOOST='1', TBLEN='32', **UE),
     'L': _c(UQ, UA, TOKMODE='3', TOKK='5', TSTALL='0', LOCAL='1', CSTRK='32', **UE), 'L_g': _c(UQ, UA, TOKMODE='3', TOKK='5', TSTALL='0', LOCAL='0', **UE), 'L_nc': _c(UQ, UA, TOKMODE='3', TOKK='5', TSTALL='0', LOCAL='1', CSTRK='0', **UE),
     'R_log': _c(UQ, UA, TOKMODE='3', TOKK='5', TSTALL='0', ROBUST='1', **UE), 'R_logb': _c(UQ, UA, TOKMODE='3', TOKK='5', TSTALL='128', TBOOST='1', ROBUST='1', **UE), 'R_lin': _c(UQ, UA, TOKMODE='2', TOKK='5', TSTALL='128', TBOOST='1', ROBUST='1', **UE),
     'T2': _c(UQ, UA, TOKMODE='2', TOKK='5', TSTALL='128', TBOOST='1', ROBUST='1', ROBM='2', **UE),
     'E': _c(UQ, UA, TOKMODE='4', TOKK='5', TSTALL='0', LOCAL='2', CSTRK='32', **UE), 'E_s': _c(UQ, UA, TOKMODE='4', TOKK='5', TSTALL='0', LOCAL='1', CSTRK='32', **UE), 'E_nc': _c(UQ, UA, TOKMODE='4', TOKK='5', TSTALL='0', LOCAL='2', CSTRK='0', **UE),
     'min2': _c(UQ, UA, TOKMIN='3', TSTALL='0', **UE)}
C.update({'G5': _c(UQ, UA, TOKK='5', TSTALL='0', TOKMX='2', ROT='1', **UE), 'G3': _c(UQ, UA, TOKK='3', TSTALL='0', TOKMX='2', ROT='1', **UE),
          'U8R': dict(Q=2, accw=2, env=dict(TOKMODE='0', SIG0='8', SIG1='0.5', TSTALL='0', ROT='1')), 'U8': dict(Q=2, accw=2, env=dict(TOKMODE='0', SIG0='8', SIG1='0.5', TSTALL='0'))})
F1R = _c(UQ, UA, TOKMODE='4', TOKK='2', TSTALL='0', ROT='1', **UE)
C.update({'V3a2': dict(F1R, env=dict(F1R['env'], SLEEP='1', SLP='2', KS='5', SLEND='50')), 'V3b2': dict(F1R, env=dict(F1R['env'], SLEEP='2', SLP='2', KS='5', SLEND='50')), 'V3a8': dict(F1R, env=dict(F1R['env'], SLEEP='1', SLP='8', KS='5', SLEND='50')), 'F1R': F1R, 'V3p': dict(F1R, env=dict(F1R['env'], SLEEP='3', KS='5', SLEND='50'))})
C.update({'V3p_nR': dict(F1R, env=dict(F1R['env'], SLEEP='3', KS='5', SLEND='50', ROT='0')), 'V3p_LF': dict(F1R, env=dict(F1R['env'], SLEEP='3', KS='5', SLEND='50', LFREE='1'))})
BASES_T = {'v15': C['v15esc'], 'v20': _c(UQ, UA, TOKK='3', TSTALL='0', EMAB='6', EMAS='2'), 'v21': C['v21'], 'v22': C['v22'], 'E': C['E'], 'F1': _c(UQ, UA, TOKMODE='4', TOKK='2', TSTALL='0', **UE)}
import copy as _cp
for _b, _cfg in BASES_T.items():
    C['X_' + _b] = _cfg
    for _v, _e in (('S', dict(SOFT='1')), ('R', dict(ROT='1')), ('SR', dict(SOFT='1', ROT='1'))):
        _d = _cp.deepcopy(_cfg); _d.setdefault('env', {}).update(_e); C['X_' + _b + '_' + _v] = _d

V3F = dict(F1R, env=dict(F1R['env'], SLEEP='3', KS='5', SLEND='50', ROT='0'))
def _h(env=None, **kw):
    d = _cp.deepcopy(V3F); d['env'].update(env or {}); d.update(kw); return d
C.update({'H_base': _h(), 'H_cont16': _h(R=16), 'H_gauss_e': _h(dict(GMODE='1')), 'H_gauss_c': _h(dict(GMODE='2')), 'H_edge': _h(rmode=0), 'H_ideal': _h(rmode=2, order=2),
          'H_Q1': _h(Q=1), 'H_Q4': _h(Q=4), 'H_nmax63': _h(nmax=63), 'H_nmax255': _h(nmax=255), 'H_acc3': _h(accw=3), 'H_accF': _h(accw=0),
          'H_sqb2': _h(dict(SQB='2')), 'H_sqb4': _h(dict(SQB='4')), 'H_scap4': _h(dict(SCAP='4')), 'H_scap6': _h(dict(SCAP='6')), 'H_tie': _h(dict(TIE='1'))})
# V10 (pre-registered 12-06 19:15): sleep jitter KS 3/4, sleep counter saturation 8/10 bits, token accumulator 1/4 bits (base 2 = UA)
C.update({'H_ks3': _h(dict(KS='3')), 'H_ks4': _h(dict(KS='4')), 'H_scap8': _h(dict(SCAP='8')), 'H_scap10': _h(dict(SCAP='10')), 'H_acc1': _h(accw=1), 'H_acc4': _h(accw=4)})
cond, outp = sys.argv[1], sys.argv[2]; cfg = dict(C[cond]); os.environ.update(cfg.pop('env', {}))
sys.path.insert(0, '.'); sys.path.insert(0, './v2')
import numpy as np
from multiprocessing import Pool
from golden import GoldenNet
from fasthw_s2 import train_s2
from v12test import tables
from racesim import task
SP = json.load(open('./v3/spec_st1v21.json'))
def run(it):
    w = SP['w']; depth = math.ceil(math.log2(it['nin'])) + 1
    L = it.get('L') or [w + (w // 2) * (it['nout'] - 1)] * depth
    net = GoldenNet(it['nin'], it['nout'], L, fan_in=SP['fan'], theta_choices=tuple(SP['th']), seed=it['seed'], n_init=tuple(SP['n_init']), skip=False, disjoint_out=True)
    kw = dict(rmode=1, order=1); kw.update(cfg)
    r = train_s2(net, it['X'], it['Y'], 6000, margin=SP['M'], nseed=it['seed'], **kw)
    return dict(c=cond, g=it['g'], f=it['f'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'], nsleep=int(r['kh'][0]) if os.environ.get('SLEEP') else 0, sframes=int(r['kh'][1]) if os.environ.get('SLEEP') else 0)
if __name__ == '__main__':
    T = [] if os.environ.get('NOTAB') else tables(seed=int(os.environ.get('TSEED', 20261203)), groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=int(os.environ.get('TBASE', 3000)))
    for tk, L, g in (('xor', [24, 24], 'xor'), ('parity3', [24, 24, 24], 'par')):
        X, Y = task(tk); X = np.asarray(X); Y = np.asarray(Y)
        T += [dict(g=g, f=s, seed=s, nin=X.shape[1], nout=Y.shape[1], X=X, Y=Y, L=L) for s in range(int(os.environ.get('S0', 0)), int(os.environ.get('S0', 0)) + int(os.environ.get('SN', 30)))]
    with Pool(2) as p, open(outp, 'a') as fo:
        for r in p.imap_unordered(run, T, chunksize=1): fo.write(json.dumps(r) + '\n'); fo.flush()
