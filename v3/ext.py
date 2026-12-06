"""v1-v1.2 techniques re-checked on v3.0 (pre-registered 12-04 01:05).
  ensd <cond>      : digits multi-class race nets, seeds 101-107 -> predictions + margins (npz)
  ensm <cond> <s0> <n> : MNIST multi-class race nets (14x14 graded, rf 7, 4096 train, same split as r10_diag) seeds s0..s0+n-1 -> npz
cond for ensd: s3d21 condition (dH_base = v3.0, dfin = v1.5). cond for ensm: s3m21 condition (mV3p_nR = v3.0, mX_v15_R = v1.5)."""
import sys, os, json, copy, importlib.util
mode, cond = sys.argv[1], sys.argv[2]
_argv = sys.argv
if mode == 'ensd':
    sys.argv = [_argv[0], cond, '/dev/null']
    spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py')
else:
    sys.argv = [_argv[0], cond, '0', '/dev/null']
    spec = importlib.util.spec_from_file_location('s3m21', './v3/s3m21.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.argv = _argv
cfg = dict(m.C[cond]); np = m.np
if os.environ.get('EXT_L'): cfg['L'] = [int(v) for v in os.environ['EXT_L'].split(',')]
NTR = int(os.environ.get('EXT_NTR', 4096)); TAG = os.environ.get('EXT_TAG', '')
from multiprocessing import Pool
from digits import onehot, predict
from golden import GoldenNet
from fasthw_q15 import train_fast
def jd(s):
    d = m.d; net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g']); r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    p, M = predict(net, r['final'], X[d.va]); return s, p, M.astype(float)
def jm(s):
    import mnist_size as MS, mnist_ovr2 as O
    X, y = MS.load(); rr = np.random.default_rng(7); tr = np.sort(rr.permutation(50000)[:4096])[:NTR] if NTR < 4096 else np.sort(rr.permutation(50000)[:4096]); va = np.arange(50000, 60000)
    net = O.make(cfg['L'], 10, cfg['ofan'], cfg['oth'], s, cfg['rf'])
    r = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), cfg['E'], rmode=cfg['rmode'], order=1)
    p, M = predict(net, r['final'], X[va]); return s, p, M.astype(float)
if __name__ == '__main__':
    with Pool(2) as P:
        if mode == 'ensd':
            s0 = int(_argv[3]) if len(_argv) > 3 else 101
            R = P.map(jd, range(s0, s0 + 7)); out = (f'./v3/ext_ensd_{cond}.npz' if s0 == 101 else f'./v3/ext_ensd_{cond}_{s0}.npz').replace('.npz', TAG + '.npz')
        else:
            s0, n = int(_argv[3]), int(_argv[4]); R = P.map(jm, range(s0, s0 + n)); out = f'./v3/ext_ensm_{cond}_{s0}{TAG}.npz'
    R = sorted(R, key=lambda q: q[0])
    np.savez(out, seeds=np.array([q[0] for q in R]), p=np.array([q[1] for q in R]), s=np.array([q[2] for q in R])); print('saved', out)
