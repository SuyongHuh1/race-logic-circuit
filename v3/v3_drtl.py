"""Stage 6 (v3.0) digits RTL check: [80,60] seed 1, 2 epochs with SLEND=0 so epoch 1 contains sleep frames; RTL every training frame vs golden.train_hw (V3SLEEP)."""
import sys, copy, subprocess, json, numpy as np
sys.path.insert(0, '.')
import gen_p2, d1rtl
from golden import GoldenNet, train_hw
X, Y = d1rtl.data(); EP = 2; tag = 'v3d1'
net = GoldenNet(64, 10, [80, 60], seed=1, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
top, TOT = gen_p2.build_top(copy.deepcopy(net), X, Y, EP, tag)
if len(sys.argv) > 1: top = top.replace("mask <= sl ? 5'd31", "mask <= sl ? 5'd15")
for fn, txt in gen_p2.build_top.hex.items(): open(fn, 'w').write(txt)
open(f'rtl/race_top_{tag}.v', 'w').write(top); open(f'rtl/tbp2_{tag}.v', 'w').write(gen_p2.tb(tag, TOT, 40_000_000, HB=11))
subprocess.run(['iverilog', '-g2012', '-o', f'rtl/simp2_{tag}', 'rtl/race_cell3.v', f'rtl/race_top_{tag}.v', f'rtl/tbp2_{tag}.v'], check=True)
subprocess.run(['vvp', f'rtl/simp2_{tag}'], check=True, capture_output=True)
L = open(f'rtl/p2_{tag}.txt').read().strip().splitlines()
D = [np.array(list(map(int, l.split()[1:]))) for l in L if l.startswith('D')]; Ev = [tuple(map(int, l.split()[1:])) for l in L if l.startswith('E ')]
g = train_hw(copy.deepcopy(net), X, Y, epochs=EP, log_delays=True)
nf = min(len(D), len(g['dlog'])); bad = sum(int(not np.array_equal(D[i], g['dlog'][i])) for i in range(nf))
print(json.dumps(dict(mut=len(sys.argv) > 1, rtl_frames=len(D), golden_frames=len(g['dlog']), bad=bad, first_bad=next((i for i in range(nf) if not np.array_equal(D[i], g['dlog'][i])), None), rtl_ev=Ev, golden_ev=g['alog'])))
