"""v2.1 stage 3-m21: token-rate noise v2.1 vs schedule on MNIST final mf; based on Stage 3 MNIST (v1.5 re-optimization): OvR 10 class nets (P8 outputs), 14x14 gray, 4096 train, validation 50000-59999 only.
Primary metric = hardware RTL judgment: pair-vote, tie -> lowest class index. Pre-registered doc (3단계-m).
Usage: python v3/s3m.py <cond> <seed> <out>"""
import sys, os, json, copy
Q1 = dict(NMAX='127', NMIN='2', EVM='2', KSUB='0', KCAP='99', ACCW='0')
M14 = dict(env=dict(SIG0='8', SIG1='0.5', GMAX='3', THETA='2,3', **Q1), fan=6, L=[96, 60], ofan=12, oth=4, rf=7, E=500, rmode=0, g=4)
def mod(base, env=None, **kw):
    c = copy.deepcopy(base); c['env'].update(env or {}); c.update(kw); return c
MX = mod(M14, dict(THETA='3', GMAX='1'), oth=3)
C = {'m14': M14, 'm14_th3gm1': mod(M14, dict(THETA='3', GMAX='1')), 'm14_ot3': mod(M14, oth=3), 'mx': MX,
     'mx_80': mod(MX, L=[80, 60]), 'mx_rf5': mod(MX, rf=5), 'mx_rf9': mod(MX, rf=9), 'mx_e1000': mod(MX, E=1000),
     'mx_cell': mod(MX, rmode=1), 'mx_sig2': mod(MX, dict(SIG0='2'))}
MM = mod(M14, oth=3)
C.update({'m14_th3': mod(M14, dict(THETA='3')), 'm14_gm1': mod(M14, dict(GMAX='1')), 'mm_80': mod(MM, L=[80, 60]),
          'mm_rf5': mod(MM, rf=5), 'mm_rf9': mod(MM, rf=9), 'mm_e1000': mod(MM, E=1000)})
C.update({'mf': mod(MM, dict(THETA='3'), L=[80, 60], rf=5)})
MF = C['mf']
T21 = dict(TOKMODE='2', TOKMIN='2', EMAB='4', EMAS='2', TSTALL='128', TBOOST='1')
C.update({'mfin': MF, 'mk3': mod(MF, dict(T21, TOKK='3')), 'mk4': mod(MF, dict(T21, TOKK='4')), 'mk5': mod(MF, dict(T21, TOKK='5')), 'mk5_s0': mod(MF, dict(T21, TOKK='5', TSTALL='0')), 'mb1': mod(MF, dict(T21, TOKK='5', TSTALL='0', TOKM='12')), 'mbc': mod(MF, dict(T21, TOKK='5', TOKM='12', TBLEN='32')), 'mv20': mod(MF, dict(TOKMODE='2', TOKK='3', TOKMIN='2', EMAB='6', EMAS='2'))})
L23 = dict(TOKMODE='3', TOKK='5', TOKMIN='2', EMAB='4', EMAS='2', TSTALL='0', LOCAL='1', CSTRK='32')
RB = dict(TOKK='5', TOKMIN='2', EMAB='4', EMAS='2', ROBUST='1')
C.update({'mT2': mod(MF, dict(RB, TOKMODE='2', TSTALL='128', TBOOST='1', ROBM='2')), 'mR_lin': mod(MF, dict(RB, TOKMODE='2', TSTALL='128', TBOOST='1'))})
EX = dict(TOKMODE='4', TOKK='5', TOKMIN='1', TSTALL='0', LOCAL='2', CSTRK='32')
GB = dict(TOKMODE='2', TOKMIN='2', EMAB='4', EMAS='2', TSTALL='0', TOKM='12', ROT='1')
C.update({'mG5': mod(MF, dict(GB, TOKK='5')), 'mG3': mod(MF, dict(GB, TOKK='3'))})
F1RM = mod(MF, dict(TOKMODE='4', TOKK='1', TOKMIN='1', TSTALL='0', ROT='1'))
C.update({'mV3a2': mod(F1RM, dict(SLEEP='1', SLP='2', KS='5', SLEND='50')), 'mF1R': F1RM, 'mV3p': mod(F1RM, dict(SLEEP='3', KS='5', SLEND='50')), 'mV3p_LF': mod(F1RM, dict(SLEEP='3', KS='5', SLEND='50', LFREE='1')), 'mV3p_nR': mod(F1RM, dict(SLEEP='3', KS='5', SLEND='50', ROT='0'))})
C.update({'mX_v15_R': mod(MF, dict(ROT='1')), 'mX_v22_R': mod(C['mbc'], dict(ROT='1'))})
C.update({'mE': mod(MF, EX), 'mE_s': mod(MF, dict(EX, LOCAL='1'))})
C.update({'mL': mod(MF, L23), 'mL_g': mod(MF, dict(L23, LOCAL='0'))})

MV = C['mV3p_nR']
C.update({'mH_acc2': mod(MV, dict(ACCW='2')), 'mH_cell': mod(MV, rmode=1), 'mH_acc2cell': mod(MV, dict(ACCW='2'), rmode=1)})
C.update({'mxv3_E250': mod(MV, E=250), 'mxv15_E250': mod(C['mX_v15_R'], E=250)})
for _L in ([40, 30], [160, 120], [320, 240], [640, 480]): C['k3_L%d' % _L[0]] = mod(MV, L=_L)
for _m, _b in (('1', '1'), ('1', '2'), ('1', '3'), ('2', '2'), ('3', '2')): C[f'k3m_h{_m}b{_b}'] = mod(MV, dict(HM=_m, HB=_b))
cond, seed, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]; cfg = C[cond]
os.environ.update(cfg['env'])
sys.path.insert(0, '.')
import numpy as np
from multiprocessing import Pool
import mnist_size as M
from golden import GoldenNet
from fasthw_q15 import train_fast
from race_judge import out_times
def make(seed):
    net = GoldenNet(196, 8, cfg['L'], fan_in=cfg['fan'], seed=seed, skip=False, disjoint_out='all', out_fan_in=cfg['ofan'], out_theta=cfg['oth'])
    rr = np.random.default_rng(seed + 5); rf = cfg['rf']
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 14 - rf + 1, size=2)
        rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(rf) for j in range(rf) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
def one(k):
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); va = np.arange(50000, 60000)
    net = make(seed); f = train_fast(copy.deepcopy(net), X[tr], np.tile((y[tr] == k).astype(np.int64)[:, None], (1, 8)), cfg['E'], rmode=cfg['rmode'], order=1)
    T = out_times(net, f['final'], X[va]); return k, T[:, 0::2], T[:, 1::2], int(len(f['final'])), f.get('boost_eps', 0), f['epochs'], f.get('sleep_frames', 0)
if __name__ == '__main__':
    X, y = M.load(); yv = y[np.arange(50000, 60000)]
    with Pool(2) as p: R = sorted(p.map(one, range(10)), key=lambda q: q[0])
    TY = np.stack([q[1] for q in R], 1); TN = np.stack([q[2] for q in R], 1)
    S = (TN - TY).sum(2); score = (TY < TN).sum(2); cand = score == score.max(1, keepdims=True)
    tl = float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == yv).mean())
    tm = float((np.where(cand, S, -(1 << 30)).argmax(1) == yv).mean())
    open(outp, 'a').write(json.dumps(dict(c=cond, seed=seed, tie_low=tl, tie_margin=tm, margin_sum=float((S.argmax(1) == yv).mean()), edges=sum(q[3] for q in R), boost=float(np.mean([q[4] for q in R])), epochs=float(np.mean([q[5] for q in R])), sframes=float(np.mean([q[6] for q in R])))) + '\n')
