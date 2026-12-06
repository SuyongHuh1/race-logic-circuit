"""Digits [96,60] graded, seeds 2..5, scan readout + 25 MHz (same design as d1s1b)."""
import sys; sys.path.insert(0, ".")  # v3/S7: D14 config via env (V3CELL THETA ORDER SIG1 GMAX NMAX)
import copy, json, os, shutil, sys, numpy as np, gen_p2, d1rtl, gen_fpga6
from fasthw import train_fast
from digits import predict
from golden import GoldenNet
import dgray as d
for seed in map(int, sys.argv[1:]):
    tag = f'd14s{seed}'
    X, Y = d1rtl.data()
    net = GoldenNet(64, 10, [96, 60], seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
    top, TOT = gen_p2.build_top(copy.deepcopy(net), X, Y, d1rtl.EP, tag, scan=True)
    dd = os.path.join('fpga_runs', tag); os.makedirs(dd, exist_ok=True)
    for fn, txt in gen_p2.build_top.hex.items(): open(f'{dd}/{fn}', 'w').write(txt)
    open(f'{dd}/race_top_{tag}.v', 'w').write(top); open(f'{dd}/de10_top.v', 'w').write(gen_fpga6.wrapper(tag))
    shutil.copy('rtl/race_cell3.v', dd); shutil.copy('fpga_runs/xor0/race_fpga.qpf', dd)
    open(f'{dd}/race_fpga.sdc', 'w').write(gen_fpga6.SDC)
    open(f'{dd}/race_fpga.qsf', 'w').write(open('fpga_runs/xor0/race_fpga.qsf').read().replace('race_top_xor0.v', f'race_top_{tag}.v').replace('race_cell2.v', 'race_cell3.v'))
    open(f'{dd}/tot.txt', 'w').write(str(TOT))
    f = train_fast(copy.deepcopy(net), X, Y, d1rtl.EP)
    pv, _ = predict(net, f['final'], d.Xg(4)[d.va])
    json.dump(dict(tag=tag, TOT=TOT, stop_ep=int(f['epochs'] - 1), hits=int(f['hits']), N=int(f['N']), final=[int(v) for v in f['final']],
                   scan_order='reversed', val_acc=float((pv == d.y[d.va]).mean())), open(f'{dd}/expected.json', 'w'))
    print(tag, 'TOT', TOT, 'hits', f['hits'], 'val', round(float((pv == d.y[d.va]).mean()), 4))
