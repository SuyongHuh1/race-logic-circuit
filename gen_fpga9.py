"""DE1-SoC fit check + class-board design for the MNIST race demo: [64,48], P8, rf7, seed 1 (same flow as mn1b)."""
import copy, json, os, shutil, numpy as np, gen_p2, mn_rtl, mnist_ovr2 as O, gen_fpga8, gen_fpga6
tag = 'mde1'
X, y = mn_rtl.data()
net = O.make([64, 48], 8, 12, 4, 1, 7); net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
top, TOT = gen_p2.build_top(copy.deepcopy(net), X, y, 500, tag, scan=True, ovr=8)
dd = os.path.join('fpga_runs', tag); os.makedirs(dd, exist_ok=True)
for fn, txt in gen_p2.build_top.hex.items(): open(f'{dd}/{fn}', 'w').write(txt)
open(f'{dd}/race_top_{tag}.v', 'w').write(top); open(f'{dd}/de10_top.v', 'w').write(gen_fpga8.wrapper(tag))
shutil.copy('rtl/race_cell2.v', dd); shutil.copy('fpga_runs/xor0/race_fpga.qpf', dd)
open(f'{dd}/race_fpga.sdc', 'w').write(gen_fpga6.SDC.replace('FPGA_CLK1_50', 'FPGA_CLK1_50'))
# DE1-SoC device, pins left to the fitter (resource check only)
open(f'{dd}/race_fpga.qsf', 'w').write('set_global_assignment -name FAMILY "Cyclone V"\nset_global_assignment -name DEVICE 5CSEMA5F31C6\n'
    'set_global_assignment -name TOP_LEVEL_ENTITY de10_top\nset_global_assignment -name VERILOG_FILE race_cell2.v\n'
    f'set_global_assignment -name VERILOG_FILE race_top_{tag}.v\nset_global_assignment -name VERILOG_FILE de10_top.v\n'
    'set_global_assignment -name SDC_FILE race_fpga.sdc\nset_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files\n')
open(f'{dd}/tot.txt', 'w').write(str(TOT)); print(tag, 'TOT', TOT)
