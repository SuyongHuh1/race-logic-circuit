"""V10-A5 pre-board RTL check (iverilog): raw-input path of gen_p2 on the full N-MNIST v3.0 net (seed 101), N=260 images (block-RAM path),
class 3, E epochs; RTL delays after every training frame vs fasthw_q15 (NE_T=1024) final delays."""
import sys, os, subprocess, copy, json
os.environ['NE_T'] = '1024'
E = int(sys.argv[1]) if len(sys.argv) > 1 else 1
sys.argv = [sys.argv[0], 'E1', '101', '/dev/null']
sys.path.insert(0, './nm'); sys.path.insert(0, '.')
import nm_run as R
import numpy as np, gen_p2
from fasthw_q15 import train_fast
X, y, itr, iva = R.load(); itr = itr[:260]; XB, yB = X[itr], y[itr]; net = R.make(); K = 3
net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
tag = 'nmchk'
top, TOT = gen_p2.build_top(copy.deepcopy(net), XB, yB, E, tag, ovr=8)
for fn, txt in gen_p2.build_top.hex.items(): open(fn, 'w').write(txt)
open(f'rtl/race_top_{tag}.v', 'w').write(top)
HB = max(8, int(np.log2(len(XB))) + 1)
tbv = gen_p2.tb(tag, TOT, 50_000_000, HB=HB).replace(".dl(dl));", ".ksel(4'd%d), .dl(dl));" % K)
open(f'rtl/tbp2_{tag}.v', 'w').write(tbv)
r = subprocess.run(['iverilog', '-g2012', '-o', f'rtl/simp2_{tag}', 'rtl/race_cell3.v', f'rtl/race_top_{tag}.v', f'rtl/tbp2_{tag}.v'], capture_output=True, text=True)
if r.returncode: print(r.stderr[:3000]); sys.exit(1)
subprocess.run(['vvp', f'rtl/simp2_{tag}'], check=True, capture_output=True)
lines = open(f'rtl/p2_{tag}.txt').read().strip().splitlines()
D = [np.array(list(map(int, l.split()[1:]))) for l in lines if l.startswith('D')]
f = train_fast(copy.deepcopy(net), XB, np.tile((yB == K).astype(np.int64)[:, None], (1, 8)), E, rmode=0, order=1)
fin = np.asarray(f['final'])
res = dict(E=E, rtl_frames=len(D), equal=int((D[-1] == fin).sum()), TOT=TOT, changed=int((fin != np.concatenate(net.dly)).sum()),
           evals=[l for l in lines if l.startswith('E ')], end=[l for l in lines if l.startswith('END')], golden_hits=int(f['hits']), sf=int(f.get('sleep_frames', 0)))
print(json.dumps(res)); json.dump(res, open('nm/nm_rtlcheck.json', 'w'))
