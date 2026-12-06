"""Stage 6 (v3.0) fault-recovery board, pre-registered in the doc: digits net of dv3s1 ([80,60], dH_base v3.0), E1=1000 clean,
dead = 10% hidden cells (all inputs +1023, = fasthw_q15 xl), stuck = 10% edges U[2,127], rng default_rng(20261130); E2=200 warm restart.
ISSP source bits: [15] reset, [14] scan shift, [13:12] fsel, [11] ph2, [10] keep. Env: dH_base + V3CELL=1 ORDER=1 MARGIN=6 V3SLEEP=1 WAKEK=1 SLEEPK=5."""
import sys; sys.path.insert(0, '.')
import copy, json, os, shutil, numpy as np, gen_p2, d1rtl, dgray as d
from gen_fpga6 import SDC
from gen_fpga10 import wrapper
from fasthw_q15 import train_fast
from fasthw_f import predict_f
from golden import GoldenNet
tag = 'dv3f1'; E1 = d1rtl.EP; E2 = 200; NMAX = int(os.environ['NMAX'])
X, Y = d1rtl.data()
net = GoldenNet(64, 10, [80, 60], seed=1, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
nc = net.n_cells; fan = [len(s) for s in net.src]; F = max(fan); off = np.concatenate([[0], np.cumsum(fan)])
rs = np.random.default_rng(20261130)
outc = set(int(o) - net.n_src for o in net.out_nodes); hid = [c for c in range(nc) if c not in outc]
dead = sorted(int(c) for c in rs.choice(hid, round(0.1 * len(hid)), replace=False))
E = [(c, e) for c in range(nc) for e in range(fan[c])]
stk = {E[k]: int(rs.integers(2, NMAX + 1)) for k in rs.choice(len(E), round(0.1 * len(E)), replace=False)}
top, TOT = gen_p2.build_top_f(copy.deepcopy(net), X, Y, E1, tag, dict(dead=dead, stk=stk, E2=E2), scan=True)
dd = os.path.join('fpga_runs', tag); os.makedirs(dd, exist_ok=True)
for fn, txt in gen_p2.build_top.hex.items(): open(f'{dd}/{fn}', 'w').write(txt)
open(f'{dd}/race_top_{tag}.v', 'w').write(top); open(f'{dd}/de10_top.v', 'w').write(wrapper(tag))
shutil.copy('rtl/race_cell3f.v', dd); shutil.copy('fpga_runs/xor0/race_fpga.qpf', dd)
open(f'{dd}/race_fpga.sdc', 'w').write(SDC)
open(f'{dd}/race_fpga.qsf', 'w').write(open('fpga_runs/xor0/race_fpga.qsf').read().replace('race_top_xor0.v', f'race_top_{tag}.v').replace('race_cell2.v', 'race_cell3f.v'))
open(f'{dd}/tot.txt', 'w').write(str(TOT)); print(tag, 'TOT', TOT, 'dead', len(dead), 'stuck', len(stk), flush=True)
Xv = d.Xg(4)[d.va]; yv = d.y[d.va]
def acc(f, xl=None): p, _ = predict_f(net, f, Xv, xl); return float((p == yv).mean())
T = lambda ep, **kw: train_fast(copy.deepcopy(net), X, Y, ep, rmode=0, order=1, margin=6, **kw)
a = T(E1)
res = dict(tag=tag, TOT=TOT, scan_order='reversed', E1=E1, E2=E2, dead=dead, stuck=[[int(c), int(e), int(v)] for (c, e), v in stk.items()],
           clean=dict(stop_ep=int(a['epochs'] - 1), hits=int(a['hits']), final=[int(v) for v in a['final']], val=acc(a['final'])))
xl = np.zeros((nc, F), np.int64); xl[dead, :] = 1023
b = T(E2, xl=xl, dly0=a['final'])
res['dead_phase'] = dict(fsel=1, stop_ep=int(b['epochs'] - 1), hits=int(b['hits']), final=[int(v) for v in b['final']], val_A=acc(a['final'], xl), val_B=acc(b['final'], xl))
frz = np.zeros((nc, F), np.int64); fA = a['final'].copy()
for (c, e), v in stk.items(): frz[c, e] = 1; fA[off[c] + e] = v
s_ = T(E2, frz=frz, dly0=fA)
reg = s_['final'].copy()
for (c, e) in stk: reg[off[c] + e] = a['final'][off[c] + e]
res['stuck_phase'] = dict(fsel=2, stop_ep=int(s_['epochs'] - 1), hits=int(s_['hits']), final=[int(v) for v in reg], val_A=acc(fA), val_B=acc(s_['final']))
json.dump(res, open(f'{dd}/expected.json', 'w'))
print({k: {q: res[k][q] for q in res[k] if q != 'final'} for k in ('clean', 'dead_phase', 'stuck_phase')})
