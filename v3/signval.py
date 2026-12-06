"""3-5: per-cell sign-alternation fraction alt/(alt+same) over a run: XOR traps vs normal (s2, v2.1 no boost) and MNIST plateau (q15 mfin & mk5_s0, seed 101)."""
import os, sys, json, math
part = sys.argv[1]
import numpy as np
def summ(a, s, al=None, sl=None, e8=None):
    tot = a + s; m = tot > 0; f = a[m] / tot[m]
    wt = tot[m] / tot[m].sum(); ex = {}
    if al is not None:
        tl = al + sl; ml = tl >= 20
        ex = dict(late_cells=int(ml.sum()), late_alt_med=float(np.median(al[ml] / tl[ml])) if ml.any() else -1,
                  ev8_cell_frac=float(((e8[m] % 1000) > 0).mean()), ev8_per1k=float((e8[m] % 1000).sum() / tot[m].sum() * 1000), ev32_cells=int(((e8[m] // 1000) > 0).sum()), ev32_frac=float(((e8[m] // 1000) > 0).mean()))
    return dict(**ex, cells=int(m.sum()), alt_med=float(np.median(f)), alt_wmean=float((f * wt).sum()), alt_p90=float(np.percentile(f, 90)), top_alt=float(f[np.argsort(-tot[m])[:5]].mean()))
if part == 'T':
    os.environ.update(EVM='2', TLATE='120', GMAX='1', NMAX='127', TOKMODE='2', TOKK='3', TOKA='0.2', TOKMIN='2', EMAB='4', EMAS='2', TSTALL='0')
    sys.path[:0] = ['.', 'v2']
    from golden import GoldenNet; from fasthw_s2 import train_s2; from v12test import tables; from racesim import task
    SP = json.load(open('v3/spec_st1v21.json')); X, Y = task('xor'); X = np.asarray(X); Y = np.asarray(Y)
    items = [dict(g='xor', f=s, seed=s, nin=2, nout=1, X=X, Y=Y, L=[24, 24]) for s in [324, 364, 377, 386, 409, 435, 300, 302, 305]]
    items += [t for t in tables(seed=20261211, groups=((7, 2),), base=3000) if t['f'] < 4]
    for it in items:
        L = it.get('L') or [SP['w'] + (SP['w'] // 2) * (it['nout'] - 1)] * (math.ceil(math.log2(it['nin'])) + 1)
        net = GoldenNet(it['nin'], it['nout'], L, fan_in=SP['fan'], theta_choices=tuple(SP['th']), seed=it['seed'], n_init=tuple(SP['n_init']), skip=False, disjoint_out=True)
        r = train_s2(net, it['X'], it['Y'], 1000, margin=SP['M'], nseed=it['seed'], rmode=1, order=1, Q=2, accw=2)
        print(json.dumps(dict(part='T', g=it['g'], f=it['f'], ok=r['ok'], epochs=r['epochs'], **summ(r['altc'].astype(float), r['samec'].astype(float), r['altl'].astype(float), r['samel'].astype(float), r['ev8'].astype(float)))), flush=True)
if part == 'M':
    cond = sys.argv[2]; seed = 101
    sys.argv = ['s3m21.py', cond, str(seed), '/dev/null']
    exec(open('v3/s3m21.py').read().split("if __name__ == '__main__':")[0])
    import copy
    def one(k):
        X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096])
        net = make(seed); f = train_fast(copy.deepcopy(net), X[tr], np.tile((y[tr] == k).astype(np.int64)[:, None], (1, 8)), cfg['E'], rmode=cfg['rmode'], order=1)
        return [f[x].astype(float) for x in ('altc', 'samec', 'altl', 'samel', 'ev8')]
    from multiprocessing import Pool
    with Pool(2) as p: R = p.map(one, range(10))
    for k, q in enumerate(R): print(json.dumps(dict(part='M', c=cond, cls=k, **summ(*q))), flush=True)

if part == 'D':
    cond = sys.argv[2]
    sys.argv = ['s3d21.py', cond, '/dev/null']
    exec(open('v3/s3d21.py').read().split("if __name__ == '__main__':")[0].replace('def job(s):', 'def _u(s):'))
    import copy
    def job(s):
        net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
        X = d.Xg(cfg['g']); f = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
        return [f[x].astype(float) for x in ('altc', 'samec', 'altl', 'samel', 'ev8')]
    from multiprocessing import Pool
    with Pool(2) as p: R = p.map(job, range(101, 106))
    for k, q in enumerate(R): print(json.dumps(dict(part='D', c=cond, seed=101 + k, **summ(*q))), flush=True)
