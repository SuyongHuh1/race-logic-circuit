"""Stage 4 physical tap-table simulation (measured tap tables dl_taps.npy, 1 tap ~ 308 ps ~ one v1.5 time unit).
Usage: python v3/s4p.py <cond> <task> <seed> ; env set per condition below before import. Pre-registered doc (4단계-a)."""
import sys, os, json, copy
P15 = dict(env=dict(THETA='3', GMAX='1', ACCW='2', KSUB='1', KCAP='1', SIG0='2', SIG1='0.5', TLATE='65', NTAP='64'), km=3, ke=1, fan=5, L=None)
P14 = dict(env=dict(THETA='2,3', GMAX='3', ACCW='0', KSUB='0', KCAP='99', SIG0='8', SIG1='0.5', TLATE='65', NTAP='64'), km=6, ke=2, fan=6, L=None)
def mod(b, env=None, **kw):
    c = copy.deepcopy(b); c['env'].update(env or {}); c.update(kw); return c
C = {'p14': P14, 'p15': P15, 'p15_km4': mod(P15, km=4), 'p15_km6': mod(P15, km=6), 'p15_ke2': mod(P15, ke=2),
     'p15_kcap2': mod(P15, dict(KCAP='2')), 'p15_ntap128': mod(P15, dict(NTAP='128')), 'p15_tl130': mod(P15, dict(TLATE='130')),
     'p15_small': mod(P15, L='small'), 'p15_fan6': mod(P15, fan=6), 'p14_tl40': mod(P14, dict(TLATE='40')), 'p15_frz': mod(P15, frz=1), 'p14_frz': mod(P14, frz=1), 'p15_km6_esc40': mod(P15, dict(ESC='40'), km=6)}
V3E = dict(SLEEP='3', KS='4', SLEND='50')
C.update({'q15': mod(P15, km=6), 'v3': mod(P15, V3E, km=6, kmode=3, kconst=1), 'v3_ks3': mod(P15, dict(V3E, KS='3'), km=6, kmode=3, kconst=1),
          'v3_ks5': mod(P15, dict(V3E, KS='5'), km=6, kmode=3, kconst=1), 'f1': mod(P15, km=6, kmode=3, kconst=1)})
cond, task, s = sys.argv[1], sys.argv[2], int(sys.argv[3]); cfg = C[cond]
os.environ.update(cfg['env']); os.environ['EVM'] = str(308 * cfg['ke'])
sys.path.insert(0, '.')
import numpy as np
from racesim import task as T
from golden import GoldenNet
from fasthw_lut import train_fast, TS
A = np.load('./dl_taps.npy') * 1000.0
NT = int(cfg['env']['NTAP'])
X, Y = T(task); X = np.asarray(X); Y = np.asarray(Y)
L = {'xor': [16, 16], 'parity3': [16, 16, 16]}[task] if cfg['L'] is None else {'xor': [12, 12], 'parity3': [12, 12, 12]}[task]
net = GoldenNet(len(X[0]), len(Y[0]), L, fan_in=cfg['fan'], theta_choices=tuple(int(v) for v in cfg['env']['THETA'].split(',')), seed=int(os.environ.get('NETSEED', 0)), n_init=(20, 60), skip=False, disjoint_out=True)
nc = net.n_cells; F = max(len(q) for q in net.src); LUT = np.zeros((nc, F, NT), np.int64); rs = np.random.default_rng(900 + s)
for c in range(nc):
    for e in range(len(net.src[c])):
        a = A[rs.integers(8)]
        if NT > 64: a = np.concatenate([a, a[-1] + (a - a[0] + (a[1] - a[0]))])[:NT]   # 128 taps: second chain continues after the first
        LUT[c, e] = np.round(a)
d0 = np.concatenate([(np.asarray(q) - 20) // 2 for q in net.dly]).astype(np.int64)
FR = np.ones((nc, F), np.int64) if cfg.get('frz') else None
r = train_fast(copy.deepcopy(net), X, Y, 3000 if not cfg.get('frz') else 50, margin=cfg['km'] * TS, dly0=d0, lut=LUT, rmode=1, order=1, frz=FR, kmode=cfg.get('kmode', 0), kconst=cfg.get('kconst', 0))
print(json.dumps(dict(c=cond, task=task, net=int(os.environ.get('NETSEED', 0)), seed=s, edges=int(sum(len(q) for q in net.src)), ok=bool(r['ok']), hits=int(r['hits']), N=len(X), stop=int(r['epochs']), tokf=int(r['tok_frames'] & 0xFFFFFFFF), sf=int(r.get('sleep_frames', 0)))), flush=True)
