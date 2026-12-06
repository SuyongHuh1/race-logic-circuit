"""v2.1 stage 3-d (digits, 3-5): token-rate noise v2.1 vs schedule on the v1.5 digits final; based on s3d.py (v1.5 -> digits): transfer of v1.5 knobs to the D14 digits net ([96,60], out fan-in 12, out theta 4, parents 'all'),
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
DF = C['db_80']
T21 = dict(TOKMODE='2', TOKMIN='2', EMAB='4', EMAS='2', TSTALL='128', TBOOST='1')
C.update({'dfin': DF, 'dk3': mod(DF, dict(T21, TOKK='3')), 'dk4': mod(DF, dict(T21, TOKK='4')), 'dk5': mod(DF, dict(T21, TOKK='5')), 'dk3_s0': mod(DF, dict(T21, TOKK='3', TSTALL='0')), 'dk4_s0': mod(DF, dict(T21, TOKK='4', TSTALL='0')), 'dk5_s0': mod(DF, dict(T21, TOKK='5', TSTALL='0'))})
S0 = dict(T21, TSTALL='0')
C.update({'b1_m12': mod(DF, dict(S0, TOKK='5', TOKM='12')), 'b1_m24': mod(DF, dict(S0, TOKK='5', TOKM='24')),
          'b2_k6': mod(DF, dict(S0, TOKK='6')), 'b3_g8': mod(DF, dict(T21, TOKK='5', TBG='8')),
          'b4_l5': mod(DF, dict(S0, TOKMODE='3', TOKK='5')), 'b4_l6': mod(DF, dict(S0, TOKMODE='3', TOKK='6')),
          'b5_bo': mod(DF, dict(T21, TOKK='5', TBLEN='32')), 'bc': mod(DF, dict(T21, TOKK='5', TOKM='12', TBLEN='32')), 'dv20': mod(DF, dict(TOKMODE='2', TOKK='3', TOKMIN='2', EMAB='6', EMAS='2'))})
L23 = dict(TOKMODE='3', TOKK='5', TOKMIN='2', EMAB='4', EMAS='2', TSTALL='0', LOCAL='1', CSTRK='32')
RB = dict(TOKK='5', TOKMIN='2', EMAB='4', EMAS='2', ROBUST='1')
C.update({'dR_log': mod(DF, dict(RB, TOKMODE='3', TSTALL='0')), 'dR_logb': mod(DF, dict(RB, TOKMODE='3', TSTALL='128', TBOOST='1')), 'dR_lin': mod(DF, dict(RB, TOKMODE='2', TSTALL='128', TBOOST='1')), 'dT2': mod(DF, dict(RB, TOKMODE='2', TSTALL='128', TBOOST='1', ROBM='2')), 'dT2_nb': mod(DF, dict(RB, TOKMODE='2', TSTALL='0', ROBM='2')), 'dR_nb': mod(DF, dict(RB, TOKMODE='2', TSTALL='0'))})
EX = dict(TOKMODE='4', TOKK='5', TOKMIN='1', TSTALL='0', LOCAL='2', CSTRK='32')
C.update({'dE': mod(DF, EX), 'dE_s': mod(DF, dict(EX, LOCAL='1'))})
C.update({'dL': mod(DF, L23), 'dL_g': mod(DF, dict(L23, LOCAL='0')), 'dL_nc': mod(DF, dict(L23, CSTRK='0'))})
GB = dict(TOKMODE='2', TOKMIN='2', EMAB='4', EMAS='2', TSTALL='0', TOKM='12', ROT='1')
C.update({'G5': mod(DF, dict(GB, TOKK='5')), 'G3': mod(DF, dict(GB, TOKK='3'))})
F1R = mod(DF, dict(TOKMODE='4', TOKK='1', TOKMIN='1', TSTALL='0', ROT='1'))
for _r, _sv in (('a', '1'), ('b', '2')):
    for _p in ('2', '4', '8'):
        C['SL%s%s' % (_r, _p)] = mod(F1R, dict(SLEEP=_sv, SLP=_p, KS='5'))
C['SL0'] = F1R
C['dV3p'] = mod(F1R, dict(SLEEP='3', KS='5', SLEND='50'))
C['dV3p_nR'] = mod(F1R, dict(SLEEP='3', KS='5', SLEND='50', ROT='0')); C['dV3p_LF'] = mod(F1R, dict(SLEEP='3', KS='5', SLEND='50', LFREE='1'))
for _e in ('1', '5', '20'):
    C['dV3p_e' + _e] = mod(F1R, dict(SLEEP='3', KS='5', SLEND=_e))
for _r, _sv in (('a', '1'), ('b', '2')):
    for _p in ('2', '4', '8'):
        C['SW%s%s' % (_r, _p)] = mod(F1R, dict(SLEEP=_sv, SLP=_p, KS='5', SLEND='50'))
    for _k in ('2', '3', '4'):
        C['SW%s4k%s' % (_r, _k)] = mod(F1R, dict(SLEEP=_sv, SLP='4', KS=_k, SLEND='50'))
BASES_D = {'v15': C['dfin'], 'v20': C['dv20'], 'v21': C['dk3'], 'v22': C['bc'], 'E': C['dE'], 'F1': mod(DF, dict(TOKMODE='4', TOKK='1', TOKMIN='1', TSTALL='0'))}
for _b, _cfg in BASES_D.items():
    C['X_' + _b] = _cfg
    for _v, _e in (('S', dict(SOFT='1')), ('R', dict(ROT='1')), ('SR', dict(SOFT='1', ROT='1'))):
        C['X_' + _b + '_' + _v] = mod(_cfg, _e)

DV = C['dV3p_nR']
for _n, _e in (('cell', None), ('ideal', None), ('gauss', dict(GMODE='1')), ('nmax63', dict(NMAX='63')), ('nmax255', dict(NMAX='255')), ('acc2', dict(ACCW='2')), ('acc3', dict(ACCW='3')),
               ('sqb2', dict(SQB='2')), ('sqb4', dict(SQB='4')), ('sqb6', dict(SQB='6')), ('scap8', dict(SCAP='8')), ('scap10', dict(SCAP='10')), ('tie', dict(TIE='1')), ('base', None)):
    C['dH_' + _n] = mod(DV, _e)
C['dH_cell']['rmode'] = 1; C['dH_ideal']['rmode'] = 2
C['dH_acc2cell'] = mod(DV, dict(ACCW='2'), rmode=1)
C['dH_LF'] = mod(DV, dict(LFREE='1')); C['dH_noS'] = mod(DV, dict(SLEEP='0'))  # V7 (pre-registered 12-06 03:56)
C['dH_A1'] = mod(DV, dict(TOKK='0', TOKMIN='0', KS='0')); C['dH_A2'] = mod(DV, dict(TOKK='5', TOKMIN='5', SLEEP='0'))
# V10 (pre-registered 12-06 19:15): 4-tick time unit (fasthw_s2 Q rule), sleep counter saturation 4/6 bits, real-valued delays (RRES 16)
C['dH_Q4'] = mod(DV, dict(NMAX='31', NMIN='1', EVM='1', TOKK='0', TOKMIN='0', KS='3'), g=1, n_init=(5, 15), margin=2)
C['dH_scap4'] = mod(DV, dict(SCAP='4')); C['dH_scap6'] = mod(DV, dict(SCAP='6'))
C['dH_real'] = mod(DV, dict(RRES='16'), g=4 * 16)

for _b, _k in (('dH_base', 'v3'), ('dfin', 'v15')):
    _B = C[_b]
    C.update({f'x{_k}_E500': mod(_B, E=500), f'x{_k}_E2000': mod(_B, E=2000), f'x{_k}_g2': mod(_B, g=2), f'x{_k}_g8': mod(_B, g=8),
              f'x{_k}_L644860': mod(_B, L=[64, 48, 60]), f'x{_k}_L12860': mod(_B, L=[128, 60]), f'x{_k}_of8': mod(_B, ofan=8), f'x{_k}_of16': mod(_B, ofan=16),
              f'x{_k}_cr2': mod(_B, credit=2, W=4), f'x{_k}_L9660': mod(_B, L=[96, 60])})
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
    r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'], credit=cfg.get('credit', 0), W=cfg.get('W', 0))
    pv, M = predict(net, r['final'], X[d.va]); yv = d.y[d.va]
    o = M.astype(float).copy(); tr = o[np.arange(len(yv)), yv].copy(); o[np.arange(len(yv)), yv] = -1e9
    pt, _ = predict(net, r['final'], X[d.tr])
    return dict(c=cond, seed=s, val=float((pv == yv).mean()), marg=float((tr - o.max(1) >= int(cfg['env']['EVM']) * int(cfg['env'].get('RRES', 1))).mean()),
                train=float((pt == d.y[d.tr]).mean()), edges=int(len(r['final'])), tok=r['tok_frames'], boost=r.get('boost_eps', 0), epochs=r['epochs'], sframes=r.get('sleep_frames', 0))
if __name__ == '__main__':
    with Pool(2) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(job, range(101, 116)):
            fo.write(json.dumps(r) + '\n'); fo.flush()
