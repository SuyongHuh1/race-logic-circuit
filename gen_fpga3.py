"""Board check for v1.2: new test set 5x1 function #0 (pre-registered, regardless of outcome)."""
import numpy as np, copy, json, os, shutil
from golden import GoldenNet
from fasthw import train_fast
import gen_p2, gen_fpga2
from v12test import tables
it = [t for t in tables() if t['g'] == '5x1' and t['f'] == 0][0]
L = [32] * 6; EP = 6000
net = GoldenNet(5, 1, L, seed=it['seed'], skip=False)
net.xs_seed = list(net.xs)
tag = 'v12_5x1_f0'
top, TOT = gen_p2.build_top(copy.deepcopy(net), it['X'], it['Y'], EP, tag)
f = train_fast(copy.deepcopy(net), it['X'], it['Y'], EP)
d = os.path.join('fpga_runs', tag); os.makedirs(d, exist_ok=True)
open(f'{d}/race_top_{tag}.v', 'w').write(top)
open(f'{d}/de10_top.v', 'w').write(gen_fpga2.wrapper(tag, TOT))
shutil.copy('rtl/race_cell2.v', d)
for fn in ('race_fpga.qpf', 'race_fpga.sdc'): shutil.copy(f'fpga_runs/xor0/{fn}', d)
q = open('fpga_runs/xor0/race_fpga.qsf').read().replace('race_top_xor0.v', f'race_top_{tag}.v')
open(f'{d}/race_fpga.qsf', 'w').write(q)
open(f'{d}/tot.txt', 'w').write(str(TOT))
exp = dict(tag=tag, TOT=TOT, stop_ep=f['epochs'] - 1, hits=f['hits'], N=f['N'], acc=f['hits'] / f['N'],
           final=[int(v) for v in f['final']], Y=[y[0] for y in it['Y']])
json.dump(exp, open(f'{d}/expected.json', 'w'))
print(tag, 'TOT', TOT, 'golden(fast) epochs', f['epochs'], 'hits', f['hits'], '/', f['N'], 'cells', net.n_cells)
