"""K2 (a) levels at fixed range (NTAP env, ideal linear taps) and (b) cause-latch window (WIN env, measured taps). v3.0 digits dH_base, val only.
Usage: NTAP=64 WIN=0 python v3/k2_phys.py <a|b> out"""
import sys, os, json, copy
kmode_arg = sys.argv[1]; outp = sys.argv[2]
import importlib.util
_argv = sys.argv; sys.argv = [_argv[0], 'dH_base', '/dev/null']
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.argv = _argv
cfg = m.C['dH_base']; d = m.d; np = m.np
from digits import onehot
from golden import GoldenNet
from multiprocessing import Pool
NT = int(os.environ.get('NTAP', '64')); WIN = int(os.environ.get('WIN', '0'))
def mk(s):
    return GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
def job(s):
    from fasthw_lut import train_fast as TL, predict_f as PL, TS
    A_ = np.load('./dl_taps.npy') * 1000.0
    X = d.Xg(cfg['g']); Ytr = onehot(d.y[d.tr]); yv = d.y[d.va]; net = mk(s); nc = net.n_cells; F = max(len(q) for q in net.src)
    rs = np.random.default_rng(500 + s); L = np.zeros((nc, F, NT), np.int64)
    step = TS * 64 / NT
    for c in range(nc):
        for e in range(len(net.src[c])):
            L[c, e] = np.round(A_[:, 0].mean() + step * np.arange(NT)) if kmode_arg == 'a' else np.round(A_[rs.integers(8)])
    d0 = np.clip(np.concatenate([((np.asarray(q) - 20) // 2) * NT // 64 for q in net.dly]), 0, NT - 1).astype(np.int64)
    r = TL(copy.deepcopy(net), X[d.tr], Ytr, 1000, margin=cfg['margin'] * TS, dly0=d0, lut=L, rmode=cfg['rmode'], order=1, kmode=3, kconst=1)
    p, _ = PL(net, r['final'], X[d.va], lut=L)
    return dict(exp=kmode_arg, ntap=NT, win=WIN, seed=s, val=float((p == yv).mean()), at_top=float((r['final'] == NT - 1).mean()), at_bot=float((r['final'] == 0).mean()))
if __name__ == '__main__':
    with Pool(2) as p: R = p.map(job, [101, 102, 103, 104, 105])
    with open(outp, 'a') as f:
        for r in R: f.write(json.dumps(r) + '\n')
    print(R)
