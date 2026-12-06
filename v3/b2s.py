"""B2-S (pre-registered 12-04): digits multi-board physical-delay pre-simulation on measured FPGA tap tables (dl_taps.npy), v3.0 digits config (dH_base).
Nets: [64,48] (4 boards: L1a | L1b | L2 | OUT), [48,32] (3 boards: L1 | L2 | OUT), reference [80,60] (pin-infeasible, 1-substrate only).
Conditions per seed (101-105): 'single' = one substrate with measured taps; 'multi' = same + board-boundary wire delay per (source cell, destination board),
U[2,10] ns fixed (rng 900+seed). Validation accuracy (d.va). usage: b2s.py <net> out"""
import sys, os, json, copy, importlib.util
net_name, outp = sys.argv[1], sys.argv[2]
_argv = sys.argv; sys.argv = [_argv[0], 'dH_base', '/dev/null']
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.argv = _argv
cfg = m.C['dH_base']; d = m.d; np = m.np
from digits import onehot
from golden import GoldenNet
from multiprocessing import Pool
L = {'L6448': [64, 48], 'L4832': [48, 32], 'L8060': [80, 60], 'L3224': [32, 24], 'L3624': [36, 24], 'L4024': [40, 24]}[net_name]
def boards(net):
    """board id per cell: layer-wise; L1 split into halves for [64,48]."""
    b = np.zeros(net.n_cells, int); lay = [[nd - net.n_src for nd in l] for l in net.layer_nodes]
    if net_name == 'L6448':
        for i, c in enumerate(lay[0]): b[c] = 0 if i < len(lay[0]) // 2 else 1
        for c in lay[1]: b[c] = 2
        for c in lay[2]: b[c] = 3
    elif net_name in ('L3224', 'L3624', 'L4024'):   # 2 boards: L1+L2 | OUT
        for c in lay[2]: b[c] = 1
    else:
        for li, l in enumerate(lay):
            for c in l: b[c] = li
    return b
def job(s):
    from fasthw_lut import train_fast as TL, predict_f as PL, TS
    A_ = np.load('./dl_taps.npy') * 1000.0
    X = d.Xg(cfg['g']); Ytr = onehot(d.y[d.tr]); yv = d.y[d.va]
    net = GoldenNet(64, 10, L, fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 3))
    nc = net.n_cells; F = max(len(q) for q in net.src); rs = np.random.default_rng(500 + s)
    Lm = np.zeros((nc, F, 64), np.int64); Li = np.zeros((nc, F, 64), np.int64)
    for c in range(nc):
        for e in range(len(net.src[c])): Lm[c, e] = np.round(A_[rs.integers(8)]); Li[c, e] = np.round(A_[:, 0].mean() + TS * np.arange(64))
    d0 = np.clip(np.concatenate([(np.asarray(q) - 20) // 2 for q in net.dly]), 0, 63).astype(np.int64)
    b = boards(net); rw = np.random.default_rng(900 + s); wire = {}; xl = np.zeros((nc, F), np.int64); lines = {}
    for c in range(nc):
        for e, sn in enumerate(net.src[c]):
            sn = int(sn)
            if sn >= net.n_src and b[sn - net.n_src] != b[c]:
                key = (sn, b[c]); wire.setdefault(key, int(rw.integers(2000, 10001))); xl[c, e] = wire[key]
                lines.setdefault((b[sn - net.n_src], b[c]), set()).add(sn)
    edges = {int(k): int(sum(len(net.src[c]) for c in range(nc) if b[c] == k)) for k in sorted(set(b))}
    kw = dict(kmode=3, kconst=1)
    def a_(f, XL, lut=None): p, _ = PL(net, f, X[d.va], xl=XL, lut=Lm if lut is None else lut); return float((p == yv).mean())
    r1 = TL(copy.deepcopy(net), X[d.tr], Ytr, 1000, margin=cfg['margin'] * TS, dly0=d0, lut=Lm, rmode=cfg['rmode'], order=1, **kw)
    r0 = TL(copy.deepcopy(net), X[d.tr], Ytr, 1000, margin=cfg['margin'] * TS, dly0=d0, lut=Li, rmode=cfg['rmode'], order=1, **kw)
    out = dict(net=net_name, seed=s, ideal=a_(r0['final'], None, Li), single=a_(r1['final'], None), edges_per_board=edges, boundary_lines={f'{a}->{c}': len(v) for (a, c), v in sorted(lines.items())})
    if net_name != 'L8060':
        r2 = TL(copy.deepcopy(net), X[d.tr], Ytr, 1000, margin=cfg['margin'] * TS, dly0=d0, lut=Lm, rmode=cfg['rmode'], order=1, xl=xl, **kw)
        out.update(multi=a_(r2['final'], xl), multi_wo_retrain=a_(r1['final'], xl), multi_epochs=int(r2['epochs']))
    return out
if __name__ == '__main__':
    with Pool(2) as P, open(outp, 'a') as fo:
        for r in P.imap_unordered(job, range(int(os.environ.get('S0', 101)), int(os.environ.get('S1', 106)))): fo.write(json.dumps(r) + '\n'); fo.flush(); print(r, flush=True)
