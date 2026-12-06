"""3-5 local-term pre-check: record per-cell cumulative update counts n_c(t) and compute counterfactual
k_loc(t,c) = clip(Kg(t) - floor(0.5*log2(1 + n_c/N)), 0, 5), Kg = 5 + ceil(log2 r) (global log mapping, ticks, K=5).
Part D: digits (dfin, dk5_s0; seeds 101-105). Output jsonl rows with per-snapshot stats."""
import sys, os, json, copy, math
part, cond, OUTF = sys.argv[1], sys.argv[2], sys.argv[3]
import numpy as np
def kg(r): return 0 if r <= 0 else int(min(5, max(1, 5 + math.ceil(math.log2(r)))))
def kloc(r, n, N): return np.clip(kg(r) - np.floor(0.5 * np.log2(1 + n / N)), 0, 5)
if part == 'D':
    os.environ['SNAP'] = '25'
    sys.argv = ['s3d21.py', cond, '/dev/null']
    exec(open('v3/s3d21.py').read().split("if __name__ == '__main__':")[0].replace('def job(s):', 'def _u(s):'))
    def job(s):
        net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
        X = d.Xg(cfg['g']); N = len(d.tr)
        r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
        rows = []
        for i in range(len(r['usnaps'])):
            ep = i * 25
            if ep >= r['epochs']: break
            n = r['usnaps'][i].astype(float); rt = float(np.mean(r['th'][max(0, ep - 4):ep + 1]) / N)
            kl = kloc(rt, n, N)
            rows.append(dict(ep=ep, k=int(r['kh'][ep]), rate=rt, kg=kg(rt), kloc_mean=float(kl.mean()), kloc_p10=float(np.percentile(kl, 10)), kloc_p90=float(np.percentile(kl, 90)),
                             n_med_perN=float(np.median(n) / N), n_p90_perN=float(np.percentile(n, 90) / N)))
        return dict(part='D', c=cond, seed=s, rows=rows)
    from multiprocessing import Pool
    with Pool(2) as p, open(OUTF, 'a') as fo:
        for r in p.imap_unordered(job, range(101, 106)): fo.write(json.dumps(r) + '\n'); fo.flush()
if part == 'M':
    seed = int(cond.split(':')[1]); cond = cond.split(':')[0]
    os.environ['SNAP'] = '25'
    sys.argv = ['s3m21.py', cond, str(seed), '/dev/null']
    exec(open('v3/s3m21.py').read().split("if __name__ == '__main__':")[0])
    def one(k):
        X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); N = len(tr)
        net = make(seed); f = train_fast(copy.deepcopy(net), X[tr], np.tile((y[tr] == k).astype(np.int64)[:, None], (1, 8)), cfg['E'], rmode=cfg['rmode'], order=1)
        rows = []
        for i in range(len(f['usnaps'])):
            ep = i * 25
            if ep >= f['epochs']: break
            n = f['usnaps'][i].astype(float); rt = float(np.mean(f['th'][max(0, ep - 4):ep + 1]) / N); kl = kloc(rt, n, N)
            rows.append(dict(ep=ep, k=int(f['kh'][ep]), rate=rt, kg=kg(rt), kloc_mean=float(kl.mean()), kloc_p10=float(np.percentile(kl, 10)), kloc_p90=float(np.percentile(kl, 90)), n_med_perN=float(np.median(n) / N)))
        return dict(part='M', c=cond, seed=seed, cls=k, rows=rows)
    from multiprocessing import Pool
    with Pool(2) as p, open(OUTF, 'a') as fo:
        for r in p.map(one, range(10)): fo.write(json.dumps(r) + '\n')
