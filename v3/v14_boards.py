"""v3 (v1.3 structure: skip off, disjoint rail parents) digital board projects: same configs as P3 (xor0-4, parity30-31), P4 (gr0, gr1), v1.2 board (5x1 f0); eval margin EVM=2."""
import copy, json, os, shutil, numpy as np, sys
assert os.environ.get('EVM') == '2'
from racesim import task
from golden import GoldenNet, train_hw
from fasthw import train_fast
import gen_p2, gen_fpga2, p4_graded as p
from v12test import tables
def emit(tag, net, X, Y, EP, golden=True):
    net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
    top, TOT = gen_p2.build_top(copy.deepcopy(net), X, Y, EP, tag)
    d = os.path.join('fpga_runs', tag); os.makedirs(d, exist_ok=True)
    open(f'{d}/race_top_{tag}.v', 'w').write(top); open(f'{d}/de10_top.v', 'w').write(gen_fpga2.wrapper(tag, TOT))
    shutil.copy('rtl/race_cell3.v', d)
    for fn in ('race_fpga.qpf', 'race_fpga.sdc'): shutil.copy(f'fpga_runs/xor0/{fn}', d)
    open(f'{d}/race_fpga.qsf', 'w').write(open('fpga_runs/xor0/race_fpga.qsf').read().replace('race_top_xor0.v', f'race_top_{tag}.v').replace('race_cell2.v', 'race_cell3.v'))
    open(f'{d}/tot.txt', 'w').write(str(TOT))
    if golden:
        gn = copy.deepcopy(net); g = train_hw(gn, X, Y, epochs=EP)
        exp = dict(tag=tag, TOT=TOT, stop_ep=int(g['alog'][-1][0]), hits=int(g['alog'][-1][1]), N=len(X), final=[int(v) for v in np.concatenate(gn.dly)])
    else:
        f = train_fast(copy.deepcopy(net), X, Y, EP, rmode=int(os.environ.get('RSHARED', '0')))
        exp = dict(tag=tag, TOT=TOT, stop_ep=f['epochs'] - 1, hits=f['hits'], N=f['N'], final=[int(v) for v in f['final']])
    json.dump(exp, open(f'{d}/expected.json', 'w')); print(tag, TOT, exp['stop_ep'], exp['hits'], exp['N'], flush=True); return tag
tags = []
KW = dict(skip=False, disjoint_out=True)   # theta {2,3} via env THETA
for tk, L, s in [('xor', [24, 24], s) for s in range(5)] + [('parity3', [24, 24, 24], s) for s in (0, 1)]:
    X, Y = task(tk); tags.append(emit(f'{tk}{s}v14', GoldenNet(len(X[0]), len(Y[0]), L, fan_in=6, seed=s, **KW), X, Y, 6000, golden=False))
it = [t for t in tables() if t['g'] == '5x1' and t['f'] == 0][0]
tags.append(emit('v14_5x1_f0', GoldenNet(5, 1, [24] * 4, seed=it['seed'], **KW), it['X'], it['Y'], 6000, golden=False))
open('fpga_runs/tags_v14.txt', 'w').write(' '.join(tags))
