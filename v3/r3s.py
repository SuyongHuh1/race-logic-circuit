"""R3-S (pre-registered 12-04 21:55): physical MNIST 10-class system, one class per board. Based on B3-S (pre-registered 12-04): MNIST one-class physical sizing on measured tap tables, v3.0 MNIST config (mV3p_nR: 14x14 gray, rf5, fan 6, out fan-in 12, out theta 3).
Nets: [80,60] P8 (1032 edges), [64,48] P8 (864), [32,16] P4 (384). Classes 0 and 3, seeds 101-102, 4096 train, 10k validation (50000-59999).
Per run: 'ideal' (linear taps, digital proxy), 'measured' (measured taps, one substrate), 'multi' (measured + board-boundary wire delays U[2,10] ns) for the
pin-feasible partitions ([64,48]: L1a|L1b|L2|OUT, [32,16]: L1|L2+OUT). Metric: binary one-vs-rest accuracy and balanced accuracy (strict pair majority).
usage: b3s.py <net> out"""
import sys, os, json, copy
net_name, outp = sys.argv[1], sys.argv[2]
src_ = open('./v3/s3m21.py').read().split('cond, seed, outp')[0]; g = {}; exec(src_, g)
cfg = g['C']['mV3p_nR']; os.environ.update(cfg['env'])
sys.path.insert(0, '.')
import numpy as np
from multiprocessing import Pool
import mnist_size as M
from golden import GoldenNet
L, P = {'L1612P3': ([16, 12], 3), 'L1212P4': ([12, 12], 4), 'L3216': ([32, 16], 4)}[net_name]
def make(seed):
    net = GoldenNet(196, P, L, fan_in=6, seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
    rr = np.random.default_rng(seed + 5)
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 10, size=2)
        rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(5) for j in range(5) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
def boards(net):
    b = np.zeros(net.n_cells, int); lay = [[nd - net.n_src for nd in l] for l in net.layer_nodes]
    if net_name == 'L3216':
        for c in lay[0]: b[c] = 0
        for c in lay[1] + lay[2]: b[c] = 1
    else:
        for i, c in enumerate(lay[0]): b[c] = 0 if i < len(lay[0]) // 2 else 1
        for c in lay[1]: b[c] = 2
        for c in lay[2]: b[c] = 3
    return b

from numba import njit
from fasthw_lut import _forward
def yes_times(net, final, X, lut):
    import fasthw_lut as FL
    ncell = net.n_cells; F = max(len(q) for q in net.src)
    src = np.zeros((ncell, F), np.int64); dly = np.zeros((ncell, F), np.int64)
    fan = np.array([len(q) for q in net.src], np.int64); off = 0
    for c in range(ncell):
        src[c, :fan[c]] = net.src[c]; dly[c, :fan[c]] = final[off:off + fan[c]]; off += fan[c]
    return _yt(np.asarray(X, np.int64), net.n_bits_in, net.n_src, ncell, src, fan, np.array(net.theta, np.int64), dly,
               np.array(net.out_nodes, np.int64), net.n_bits_out, np.zeros((ncell, F), np.int64), np.zeros(ncell, np.int64), lut)
@njit(cache=False)
def _yt(X, nin, nsrc, ncell, src, fan, theta, dly, outn, nout, xl, dead, lut):
    t = np.zeros(nsrc + ncell, np.int64); cause = np.zeros(ncell, np.int64)
    a = np.zeros(src.shape[1], np.int64); arr = np.zeros((ncell, src.shape[1]), np.int64)
    xs = np.ones(ncell, np.uint64); xs2 = np.ones(ncell, np.uint64)
    T = np.zeros((X.shape[0], nout), np.int64)
    for i in range(X.shape[0]):
        _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, 0, 0, t, cause, a, arr, xl, xs2, dead, lut)
        for b in range(nout):
            T[i, b] = t[outn[2 * b]]
    return T
XA, yA = M.load(); r = np.random.default_rng(7); tr = np.sort(r.permutation(50000)[:4096]); va = np.arange(50000, 60000)
def job(a):
    k, s = a
    from fasthw_lut import train_fast as TL, predict_f as PL, TS
    A_ = np.load('./dl_taps.npy') * 1000.0
    net = make(s); nc = net.n_cells; F = max(len(q) for q in net.src); rs = np.random.default_rng(500 + s)
    Li = np.zeros((nc, F, 64), np.int64); Lm = np.zeros((nc, F, 64), np.int64)
    for c in range(nc):
        for e in range(len(net.src[c])): Li[c, e] = np.round(A_[:, 0].mean() + TS * np.arange(64)); Lm[c, e] = np.round(A_[rs.integers(8)])
    d0 = np.clip(np.concatenate([(np.asarray(q) - 20) // 2 for q in net.dly]), 0, 63).astype(np.int64)
    b = boards(net); rw = np.random.default_rng(900 + s); wire = {}; xl = np.zeros((nc, F), np.int64); lines = {}
    for c in range(nc):
        for e, sn in enumerate(net.src[c]):
            sn = int(sn)
            if sn >= net.n_src and b[sn - net.n_src] != b[c]:
                key = (sn, b[c]); wire.setdefault(key, int(rw.integers(2000, 10001))); xl[c, e] = wire[key]; lines.setdefault((b[sn - net.n_src], b[c]), set()).add(sn)
    Ytr = np.tile((yA[tr] == k).astype(np.int64)[:, None], (1, P)); yv = (yA[va] == k)
    def ev(f, lut, XL=None, tag=None):
        _, Mg = PL(net, f, XA[va], xl=XL, lut=lut); pos = (Mg > 0).sum(1) > P / 2
        if tag: np.savez_compressed(f'./v3/r3s_out/{net_name}_{tag}_k{k}_s{s}.npz', M=Mg, TY=TY_(f, lut))
        tpr = float((pos & yv).sum() / yv.sum()); tnr = float((~pos & ~yv).sum() / (~yv).sum())
        return dict(acc=round(float((pos == yv).mean()), 4), bal=round((tpr + tnr) / 2, 4), tpr=round(tpr, 4), tnr=round(tnr, 4))
    def TY_(f, lut):
        return yes_times(net, f, XA[va], lut)
    kw = dict(kmode=3, kconst=1); T = lambda lut, **x: TL(copy.deepcopy(net), XA[tr], Ytr, cfg['E'], margin=6 * TS, dly0=d0, lut=lut, rmode=cfg['rmode'], order=1, **kw, **x)
    ri = T(Li); rm = T(Lm)
    out = dict(net=net_name, cls=k, seed=s, edges=int(sum(len(q) for q in net.src)), ideal=ev(ri['final'], Li, tag='ideal'), measured=ev(rm['final'], Lm, tag='measured'),
               edges_per_board={int(q): int(sum(len(net.src[c]) for c in range(nc) if b[c] == q)) for q in sorted(set(b))},
               boundary_lines={f'{x}->{y}': len(v) for (x, y), v in sorted(lines.items())})
    return out
if __name__ == '__main__':
    with Pool(int(os.environ.get('NPROC','2'))) as Pp, open(outp, 'a') as fo:
        for r_ in Pp.imap_unordered(job, [(k, s) for s in (101, 102) for k in range(10)]): fo.write(json.dumps(r_) + '\n'); fo.flush(); print(r_, flush=True)
