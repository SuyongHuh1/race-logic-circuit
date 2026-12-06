"""C4 on v1.5 candidate (stage 2, pre-registered): hardware RNG/order (per-cell xorshift slice SHARED by all inputs + sequential order)
vs ideal control (independent numpy random per input + shuffle every epoch). golden model (exact). One run per call.
Usage: env (SIG0 SIG1 TLATE GMAX NMAX EVM) python v3/c4v15.py <arm hw|ideal> <task e.g. r6x1_f> <out>"""
import sys, json, math, os, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
arm, tk, out = sys.argv[1], sys.argv[2], sys.argv[3]
if arm == 'hw': os.environ['RSHARED'] = '1'
from golden import GoldenNet, train_golden
from v12test import tables
g, f = tk.split('_'); g = g[1:]; f = int(f)
T = tables(seed=20261203, groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=3000)
it = [t for t in T if t['g'] == g and t['f'] == f][0]
d = math.ceil(math.log2(it['nin'])) + 1
net = GoldenNet(it['nin'], it['nout'], [24 + 12 * (it['nout'] - 1)] * d, fan_in=5, theta_choices=(3,), seed=it['seed'], skip=False, disjoint_out=True,
                rand='xorshift' if arm == 'hw' else 'numpy')
r = train_golden(net, it['X'], it['Y'], epochs=6000, order='seq' if arm == 'hw' else 'shuffle', seed=it['seed'])
open(out, 'a').write(json.dumps(dict(arm=arm, g=g, f=f, ok=r['acc'] == 1.0, epochs=r['epochs'])) + '\n')
