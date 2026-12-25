"""v3.1 N-MNIST raw-input RTL check (stride order, ORDER=0): seed-101 class-3 net on 256 training images (block-RAM path, N = 2^8),
one epoch, RTL stopped at MAXCYC cycles. Frame k of the RTL dump is compared with fasthw_q15 trained one epoch, sequentially, on the first k
images of the stride sequence of epoch 0 (same start/stride as the RTL and the simulator). Usage: python nm_rtlcheck31.py MAXCYC OUT"""
import sys, os, subprocess, copy, json
os.environ['NE_T'] = '1024'
for _k, _v in dict(SIG0='8', SIG1='0.5', GMAX='3', THETA='3', NMAX='127', NMIN='2', EVM='2', KSUB='0', KCAP='99', ACCW='0', TOKMODE='4', TOKK='1', TOKMIN='1',
                   TSTALL='0', ROT='0', SLEEP='3', KS='5', SLEND='50', V3CELL='1', MARGIN='6', V3SLEEP='1', WAKEK='1', SLEEPK='5', ORDER='0').items():
    os.environ.setdefault(_k, _v)   # board environment (v3/mboards.sh + ORDER=0); without MARGIN/V3SLEEP the RTL and the simulator are built with different settings
MAXCYC = int(sys.argv[1]); OUT = sys.argv[2]; NIMG = int(sys.argv[3]) if len(sys.argv) > 3 else 256
_a = list(sys.argv); sys.argv = [sys.argv[0], 'E1', '101', '/dev/null']
sys.path.insert(0, './nm'); sys.path.insert(0, '.')
import nm_run as R
import numpy as np, gen_p2, fasthw_q15 as F
X, y, itr, iva = R.load(); itr = itr[:NIMG]; XB, yB = X[itr], y[itr]; net = R.make(); K = 3; N = len(XB)
net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
tag = 'nmchk31'
top, TOT = gen_p2.build_top(copy.deepcopy(net), XB, yB, 1, tag, ovr=8)
for fn, txt in gen_p2.build_top.hex.items(): open(fn, 'w').write(txt)
open(f'rtl/race_top_{tag}.v', 'w').write(top)
tbv = gen_p2.tb(tag, TOT, MAXCYC, HB=max(9, int(np.log2(NIMG)) + 1)).replace(".dl(dl));", ".ksel(4'd%d), .dl(dl));" % K)
open(f'rtl/tbp2_{tag}.v', 'w').write(tbv)
r = subprocess.run(['iverilog', '-g2012', '-o', f'rtl/simp2_{tag}', 'rtl/race_cell3.v', f'rtl/race_top_{tag}.v', f'rtl/tbp2_{tag}.v'], capture_output=True, text=True)
if r.returncode: print(r.stderr[:3000]); sys.exit(1)
subprocess.run(['vvp', f'rtl/simp2_{tag}'], check=True, capture_output=True)
lines = open(f'rtl/p2_{tag}.txt').read().strip().splitlines()
D = [np.array(list(map(int, l.split()[1:]))) for l in lines if l.startswith('D') and len(l.split()) == TOT + 1]
gx = F._xs(np.uint64(F.GSEED)); st = int(gx & np.uint64(N - 1)); sd = 2 * int((gx >> np.uint64(8)) & np.uint64(N // 2 - 1)) + 1
idx = [(st + sd * j) % N for j in range(N)]
os.environ.pop('ORDPAD', None)
Yb = np.tile((yB == K).astype(np.int64)[:, None], (1, 8)); res = []
for k in range(1, len(D) + 1):
    f = F.train_fast(copy.deepcopy(net), XB[idx[:k]], Yb[idx[:k]], 1, rmode=0, order=1)
    fin = np.asarray(f['final']); res.append(dict(k=k, equal=int((D[k - 1] == fin).sum()), TOT=TOT, changed=int((fin != np.concatenate(net.dly)).sum())))
out = dict(N=N, st=st, sd=sd, frames=len(D), all_equal=all(r['equal'] == TOT for r in res), changed_last=res[-1]['changed'] if res else None, end=[l for l in lines if l.startswith('END')], per_frame=res)
json.dump(out, open(OUT, 'w')); print(json.dumps({k: v for k, v in out.items() if k != 'per_frame'}))
