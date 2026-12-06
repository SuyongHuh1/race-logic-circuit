"""P4 board configs: graded input + fan-in-12 outputs (p4_graded task)."""
import copy, json, os, shutil, numpy as np, gen_p2, gen_fpga2, p4_graded as p
from golden import GoldenNet, train_hw
EP = 400
for s in (0, 1):
    X, Y = p.task(s); tag = f'gr{s}'
    net = GoldenNet(4, 2, [24, 24], fan_in=6, theta_choices=(1, 2, 3), seed=s, **p.NETKW)
    net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
    top, TOT = gen_p2.build_top(copy.deepcopy(net), X, Y, EP, tag)
    g = train_hw(copy.deepcopy(net), X, Y, epochs=EP)
    d = os.path.join('fpga_runs', tag); os.makedirs(d, exist_ok=True)
    open(f'{d}/race_top_{tag}.v', 'w').write(top)
    open(f'{d}/de10_top.v', 'w').write(gen_fpga2.wrapper(tag, TOT))
    shutil.copy('rtl/race_cell2.v', d)
    for fn in ('race_fpga.qpf', 'race_fpga.sdc'): shutil.copy(f'fpga_runs/xor0/{fn}', d)
    open(f'{d}/race_fpga.qsf', 'w').write(open('fpga_runs/xor0/race_fpga.qsf').read().replace('race_top_xor0.v', f'race_top_{tag}.v'))
    open(f'{d}/tot.txt', 'w').write(str(TOT))
    json.dump(dict(tag=tag, TOT=TOT, stop_ep=int(g['alog'][-1][0]), hits=int(g['alog'][-1][1]), N=len(X),
                   final=[int(v) for v in np.concatenate(g_net.dly)] if (g_net := None) else None), open(f'{d}/expected.json', 'w'))
    gn = copy.deepcopy(net); g = train_hw(gn, X, Y, epochs=EP)
    json.dump(dict(tag=tag, TOT=TOT, stop_ep=int(g['alog'][-1][0]), hits=int(g['alog'][-1][1]), N=len(X),
                   final=[int(v) for v in np.concatenate(gn.dly)]), open(f'{d}/expected.json', 'w'))
    print(tag, 'TOT', TOT, 'stop_ep', g['alog'][-1], 'cells', net.n_cells)
