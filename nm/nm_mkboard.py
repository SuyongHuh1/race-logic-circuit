"""V10-A5: build the N-MNIST board run (one bitstream, ksel = class at run time) for a seed; expected = nb_<seed>_ne.npz (fasthw_q15, NE_T=1024,
checked bit-identical to NE_T=0 for seed 101). Env as v3/mboards.sh (+ NE_T=1024). Usage: python3 nm/nm_mkboard.py <seed>"""
import sys, os, copy, json, shutil
SEED = int(sys.argv[1])
sys.argv = [sys.argv[0], 'E1', str(SEED), '/dev/null']
sys.path.insert(0, './nm'); sys.path.insert(0, '.')
os.chdir('.')
import nm_run as R
import numpy as np, gen_p2, gen_fpga6, gen_fpga8
assert os.environ.get('V3SLEEP') == '1' and os.environ.get('NE_T') == '1024' and gen_p2.NE_T == 1024
NB, E, P = 1024, 500, 8
X, y, itr, iva = R.load(); itr = itr[:NB]; XB, yB = X[itr], y[itr]
net = R.make(); net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
tag = f'nmv3s{SEED}'; dd = os.path.join('fpga_runs', tag); os.makedirs(dd, exist_ok=True)
top, TOT = gen_p2.build_top(copy.deepcopy(net), XB, yB, E, tag, scan=True, ovr=P)
for fn, txt in gen_p2.build_top.hex.items(): open(f'{dd}/{fn}', 'w').write(txt)
open(f'{dd}/race_top_{tag}.v', 'w').write(top); open(f'{dd}/de10_top.v', 'w').write(gen_fpga8.wrapper(tag))
shutil.copy('rtl/race_cell3.v', dd); shutil.copy('fpga_runs/xor0/race_fpga.qpf', dd)
open(f'{dd}/race_fpga.sdc', 'w').write(gen_fpga6.SDC)
open(f'{dd}/race_fpga.qsf', 'w').write(open('fpga_runs/xor0/race_fpga.qsf').read().replace('race_top_xor0.v', f'race_top_{tag}.v').replace('race_cell2.v', 'race_cell3.v'))
open(f'{dd}/tot.txt', 'w').write(str(TOT))
Z = np.load(f'nm/nb_{SEED}_ne.npz')
exp = {str(k): dict(stop_ep=int(Z['stop'][k]), hits=int(Z['hits'][k]), final=[int(v) for v in Z[f'c{k}']], sleep_frames=int(Z['sf'][k])) for k in range(10)}
json.dump(dict(tag=tag, seed=SEED, TOT=TOT, NB=NB, scan_order='reversed', classes=exp), open(f'{dd}/expected.json', 'w'))
print(tag, 'TOT', TOT)
