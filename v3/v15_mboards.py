"""Stage 6: MNIST final candidate boards ([80,60], rf 5x5, theta{3} via env, out theta 3, GMAX 3, SIG0 8), seeds 1..3, 10 classes per board run."""

import sys; sys.path.insert(0, ".")  # v3/S7: D14 config via env (V3CELL THETA ORDER SIG1 GMAX NMAX)
import sys, copy, json, os, shutil, numpy as np, gen_p2, mn_rtl, gen_fpga6, gen_fpga8
from fasthw import train_fast
seed = int(sys.argv[1]); tag = f'mfs{seed}'
mn_rtl.SEED = seed
X, y = mn_rtl.data(); import mnist_ovr2 as O; net = O.make([80, 60], mn_rtl.P, 12, 3, seed, 5); net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
top, TOT = gen_p2.build_top(copy.deepcopy(net), X, y, mn_rtl.EP, tag, scan=True, ovr=mn_rtl.P)
dd = os.path.join('fpga_runs', tag); os.makedirs(dd, exist_ok=True)
for fn, txt in gen_p2.build_top.hex.items(): open(f'{dd}/{fn}', 'w').write(txt)
open(f'{dd}/race_top_{tag}.v', 'w').write(top); open(f'{dd}/de10_top.v', 'w').write(gen_fpga8.wrapper(tag))
shutil.copy('rtl/race_cell3.v', dd); shutil.copy('fpga_runs/xor0/race_fpga.qpf', dd)
open(f'{dd}/race_fpga.sdc', 'w').write(gen_fpga6.SDC)
open(f'{dd}/race_fpga.qsf', 'w').write(open('fpga_runs/xor0/race_fpga.qsf').read().replace('race_top_xor0.v', f'race_top_{tag}.v').replace('race_cell2.v', 'race_cell3.v'))
open(f'{dd}/tot.txt', 'w').write(str(TOT)); print(tag, 'TOT', TOT, flush=True)
exp = {}
for k in range(10):
    f = train_fast(copy.deepcopy(net), X, mn_rtl.Yk(y, k), mn_rtl.EP)
    exp[k] = dict(stop_ep=int(f['epochs'] - 1), hits=int(f['hits']), final=[int(v) for v in f['final']])
    print(tag, 'class', k, 'hits', f['hits'], 'stop', f['epochs'] - 1, flush=True)
json.dump(dict(tag=tag, seed=seed, TOT=TOT, scan_order='reversed', classes=exp), open(f'{dd}/expected.json', 'w'))
