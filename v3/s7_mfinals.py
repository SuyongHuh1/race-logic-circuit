"""Stage 7 helper: MNIST class finals (10 OvR nets) for version v3 (mV3p_nR) or v15 (mfin) at a given net seed, fasthw_q15, 4096 train (perm 7), 500 epochs.
Usage: s7_mfinals.py v3|v15 seed [k]   (k: only that class, for reproduction checks)."""
import sys, os, json, copy
ver, seed = sys.argv[1], int(sys.argv[2]); only = int(sys.argv[3]) if len(sys.argv) > 3 else None
src = open('./v3/s3m21.py').read().split('cond, seed, outp')[0]; g = {}; exec(src, g)
cfg = g['C']['mV3p_nR' if ver == 'v3' else 'mfin']; os.environ.update(cfg['env'])
if ver == 'v3': os.environ.update(dict(V3CELL='1', ORDER='1', MARGIN='6'))
sys.path.insert(0, '.')
import numpy as np
from multiprocessing import Pool
import mnist_size as M
from golden import GoldenNet
from fasthw_q15 import train_fast
def make():
    net = GoldenNet(196, 8, cfg['L'], fan_in=cfg['fan'], seed=seed, skip=False, disjoint_out='all', out_fan_in=cfg['ofan'], out_theta=cfg['oth'])
    rr = np.random.default_rng(seed + 5); rf = cfg['rf']
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 14 - rf + 1, size=2)
        rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(rf) for j in range(rf) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); X, y = X[tr], y[tr]
def one(k):
    f = train_fast(make(), X, np.tile((y == k).astype(np.int64)[:, None], (1, 8)), cfg['E'], rmode=cfg['rmode'], order=1)
    return k, [int(v) for v in f['final']]
if __name__ == '__main__':
    ks = [only] if only is not None else list(range(10))
    with Pool(2) as p: res = dict(p.map(one, ks))
    if only is None: json.dump(dict(ver=ver, seed=seed, finals={str(k): v for k, v in res.items()}), open(f'./v3/s7m_{ver}_{seed}.json', 'w'))
    else: print(json.dumps(dict(ver=ver, seed=seed, k=only, final=res[only])))
