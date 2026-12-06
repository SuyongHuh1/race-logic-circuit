"""Stage 6 (v3.0): MNIST OvR boards = main v3.0 MNIST model (mV3p_nR: 14x14 gray, rf5, [80,60], fan 6, P8 outputs fan-in 12 theta 3, THETA 3, GMAX 3,
TOKMODE 4 wake 1 bit, proportional sleep 5 bits, SLEND 50, no rotation, seq order, per-edge rand), 4096 train (perm seed 7), 500 epochs; one bitstream, ksel at run time.
Expected per class from fasthw_q15 (same as the s3m21 result runs). Env: mV3p_nR env + V3CELL=1 ORDER=1 MARGIN=6 V3SLEEP=1 WAKEK=1 SLEEPK=5."""
import sys; sys.path.insert(0, '.')
import copy, json, os, shutil, numpy as np, gen_p2, gen_fpga6, gen_fpga8
import mnist_size as M
from golden import GoldenNet
from fasthw_q15 import train_fast
assert os.environ.get('V3SLEEP') == '1' and os.environ.get('SLEEP') == '3' and os.environ.get('TOKMODE') == '4' and os.environ.get('ROT') == '0'
L, FAN, OFAN, OTH, RF, E, P = [80, 60], 6, 12, 3, 5, 500, 8
def make(seed):
    net = GoldenNet(196, P, L, fan_in=FAN, seed=seed, skip=False, disjoint_out='all', out_fan_in=OFAN, out_theta=OTH)
    rr = np.random.default_rng(seed + 5)
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 14 - RF + 1, size=2)
        rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(RF) for j in range(RF) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); X, y = X[tr], y[tr]
seed = int(sys.argv[1]); tag = f'mv3s{seed}'; mode = sys.argv[2] if len(sys.argv) > 2 else 'all'
net = make(seed); net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
dd = os.path.join('fpga_runs', tag); os.makedirs(dd, exist_ok=True)
if mode in ('all', 'build'):
    top, TOT = gen_p2.build_top(copy.deepcopy(net), X, y, E, tag, scan=True, ovr=P)
    for fn, txt in gen_p2.build_top.hex.items(): open(f'{dd}/{fn}', 'w').write(txt)
    open(f'{dd}/race_top_{tag}.v', 'w').write(top); open(f'{dd}/de10_top.v', 'w').write(gen_fpga8.wrapper(tag))
    shutil.copy('rtl/race_cell3.v', dd); shutil.copy('fpga_runs/xor0/race_fpga.qpf', dd)
    open(f'{dd}/race_fpga.sdc', 'w').write(gen_fpga6.SDC)
    open(f'{dd}/race_fpga.qsf', 'w').write(open('fpga_runs/xor0/race_fpga.qsf').read().replace('race_top_xor0.v', f'race_top_{tag}.v').replace('race_cell2.v', 'race_cell3.v'))
    open(f'{dd}/tot.txt', 'w').write(str(TOT)); print(tag, 'TOT', TOT, flush=True)
if mode in ('all', 'exp'):
    from multiprocessing import Pool
    def one(k):
        f = train_fast(copy.deepcopy(net), X, np.tile((y == k).astype(np.int64)[:, None], (1, P)), E, rmode=0, order=1)
        return k, dict(stop_ep=int(f['epochs'] - 1), hits=int(f['hits']), final=[int(v) for v in f['final']], sleep_frames=int(f.get('sleep_frames', 0)))
    with Pool(2) as p: exp = dict(p.map(one, range(10)))
    TOT = int(open(f'{dd}/tot.txt').read())
    json.dump(dict(tag=tag, seed=seed, TOT=TOT, scan_order='reversed', classes=exp), open(f'{dd}/expected.json', 'w'))
    for k in range(10): print(tag, k, 'hits', exp[k]['hits'], 'stop', exp[k]['stop_ep'], 'sf', exp[k]['sleep_frames'], flush=True)
