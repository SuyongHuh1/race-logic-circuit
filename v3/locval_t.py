"""3-5 local-term pre-check, truth tables (s2 model, v2.1 config without boost = S0, Q2, acc2, EMA4).
Per-cell cumulative update counts every 10 epochs; counterfactual k_loc = clip(Kg - floor(0.5*log2(1+n/N)),0,4), Kg = 4 + ceil(log2 r) (Q2 units)."""
import os, sys, json, math
os.environ.update(EVM='2', TLATE='120', GMAX='1', NMAX='127', TOKMODE='2', TOKK='3', TOKA='0.2', TOKMIN='2', EMAB='4', EMAS='2', TSTALL='0', USNAP='10')
sys.path[:0] = ['.', 'v2']
import numpy as np
from golden import GoldenNet
from fasthw_s2 import train_s2
from v12test import tables
from racesim import task
SP = json.load(open('v3/spec_st1v21.json'))
def kg(r): return 0 if r <= 0 else int(min(4, max(1, 4 + math.ceil(math.log2(r)))))
items = []
X, Y = task('xor'); X = np.asarray(X); Y = np.asarray(Y)
for s in [324, 364, 377, 386, 409, 435, 300, 301, 302, 303, 304, 305]:
    items.append(dict(g='xor', f=s, seed=s, nin=2, nout=1, X=X, Y=Y, L=[24, 24]))
T = tables(seed=20261211, groups=((6, 2), (7, 2)), base=3000)
items += [t for t in T if t['f'] < 4]
out = open('v3/locval_t.jsonl', 'w')
for it in items:
    w = SP['w']; L = it.get('L') or [w + (w // 2) * (it['nout'] - 1)] * (math.ceil(math.log2(it['nin'])) + 1)
    net = GoldenNet(it['nin'], it['nout'], L, fan_in=SP['fan'], theta_choices=tuple(SP['th']), seed=it['seed'], n_init=tuple(SP['n_init']), skip=False, disjoint_out=True)
    E = 1000
    r = train_s2(net, it['X'], it['Y'], E, margin=SP['M'], nseed=it['seed'], rmode=1, order=1, Q=2, accw=2)
    N = len(it['X']); rows = []
    for i in range(min(len(r['uh']), r['epochs'] // 10 + 1)):
        n = r['uh'][i].astype(float); act = n[n > 0]
        kl = np.clip(4 - np.floor(0.5 * np.log2(1 + act / N)), 0, 4) if len(act) else np.array([4.0])
        rows.append(dict(ep=i * 10, k=int(r['kh'][min(i * 10, E - 1)]), n_med_perN=float(np.median(act) / N) if len(act) else 0, n_max_perN=float(act.max() / N) if len(act) else 0,
                         locdrop_med=float(np.median(4 - kl)), locdrop_max=float((4 - kl).max()), active=int(len(act))))
    out.write(json.dumps(dict(g=it['g'], f=it['f'], ok=r['ok'], epochs=r['epochs'], N=N, rows=rows)) + '\n'); out.flush()
    print(it['g'], it['f'], r['ok'], r['epochs'], flush=True)
