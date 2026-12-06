"""Audit follow-up (12-06): N-MNIST input statistics and unfired first-layer cells (E1 vs E4), all classes, seeds 101-103, validation."""
import sys, os, json
os.environ.update(dict(SIG0='8', SIG1='0.5', GMAX='3', THETA='3', NMAX='127', NMIN='2', EVM='2'))
sys.path.insert(0, '.'); sys.path.insert(0, './nm')
import numpy as np, importlib
from race_judge import _times
out = {}
for nm in ('train', 'test'):
    F = np.load(f'nm/nm_{nm}.npz')['F']; a = F < 65535; t = F[a].astype(float) * 8 / 1000
    out['input_' + nm] = dict(n=int(len(F)), active_frac=round(float(a.mean()), 4), median_ms=round(float(np.median(t)), 2), p95_ms=round(float(np.percentile(t, 95)), 2))
def cell_times(net, final, X, nodes):
    ncell = net.n_cells; Fm = max(len(s) for s in net.src)
    src = np.zeros((ncell, Fm), np.int64); dly = np.zeros((ncell, Fm), np.int64); fan = np.array([len(s) for s in net.src], np.int64); off = 0
    for c in range(ncell):
        src[c, :fan[c]] = net.src[c]; dly[c, :fan[c]] = final[off:off + fan[c]]; off += fan[c]
    return _times(np.asarray(X, np.int64), net.n_bits_in, net.n_src, ncell, src, fan, np.array(net.theta, np.int64), dly, np.array(nodes, np.int64))
U = {}
for enc in ('E1', 'E4'):
    for seed in (101, 102, 103):
        sys.argv = ['nm_run.py', enc, str(seed), '/dev/null']
        if 'nm_run' in sys.modules: del sys.modules['nm_run']
        R = importlib.import_module('nm_run')
        X, y, itr, iva = R.load(); net = R.make(); fin = np.load(f'nm/fin_{enc}_{seed}.npz')
        L0 = list(net.layer_nodes[0]); r = []
        for k in range(10):
            T = cell_times(net, fin[f'c{k}'], X[iva], L0); nf = T >= (1 << 39)          # never-fired sentinel ~2^40
            r.append(dict(cls=k, never_on_any=float(nf.all(0).mean()), unfired_cell_image=float(nf.mean())))
        out.setdefault('unfired', {})[f'{enc}_{seed}'] = dict(per_class=r, never_on_any_mean=float(np.mean([q['never_on_any'] for q in r])),
                                                              unfired_cell_image_mean=float(np.mean([q['unfired_cell_image'] for q in r])))
for m in ('never_on_any_mean', 'unfired_cell_image_mean'):
    out['summary_' + m] = {enc: float(np.mean([out['unfired'][f'{enc}_{s}'][m] for s in (101, 102, 103)])) for enc in ('E1', 'E4')}
json.dump(out, open('nm/nm_stats.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'unfired'}, indent=1))
print({k: (round(v['never_on_any_mean'], 4), round(v['unfired_cell_image_mean'], 4), round(v['per_class'][0]['unfired_cell_image'], 4), round(v['per_class'][0]['never_on_any'], 4)) for k, v in out['unfired'].items()})
