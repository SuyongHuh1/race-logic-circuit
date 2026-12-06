"""Multi-board translation invariance under v3.0 (digits dH_base): uniform latency k on every edge crossing a layer cut must leave learning
(final delays, epochs) bit-identical, sleep included. Skewed (0/1 per wire) latency as contrast. Seeds 101-103."""
import sys, os, json, copy
sys.argv = [sys.argv[0], 'dH_base', '/dev/null']
import importlib.util
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg = m.C['dH_base']; d = m.d; np = m.np
from digits import onehot
from fasthw_q15 import train_fast
from golden import GoldenNet
from multiprocessing import Pool
def xl_for(net, cuts, k, skew=None):
    lay = np.zeros(net.n_src + net.n_cells, int)
    for li, nodes in enumerate(net.layer_nodes):
        for nd in nodes: lay[nd] = li + 1
    F = max(len(s) for s in net.src); xl = np.zeros((net.n_cells, F), np.int64); rng = np.random.default_rng(skew) if skew is not None else None
    for c in range(net.n_cells):
        dst = lay[net.n_src + c]
        for e, s in enumerate(net.src[c]):
            n = sum(1 for cut in cuts if lay[s] <= cut < dst)
            if n: xl[c, e] = n * k + (int(rng.integers(0, 2)) if rng is not None else 0)
    return xl
def job(a):
    s, name, cuts, k, skew = a
    net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g']); xl = None if name == 'ref' else xl_for(net, cuts, k, skew)
    r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'], xl=xl)
    return dict(seed=s, case=name, final=[int(v) for v in r['final']], epochs=r['epochs'], sf=r.get('sleep_frames', 0))
if __name__ == '__main__':
    CASES = [('ref', [], 0, None), ('k2_cut1', [1], 2, None), ('k5_cut1+2', [1, 2], 5, None), ('skew_cut1', [1], 2, 7)]
    with Pool(2) as p: R = p.map(job, [(s,) + c for s in (101, 102, 103) for c in CASES])
    ref = {r['seed']: r for r in R if r['case'] == 'ref'}; out = []
    for r in R:
        if r['case'] == 'ref': continue
        f0 = ref[r['seed']]; same = sum(a == b for a, b in zip(r['final'], f0['final']))
        out.append(dict(seed=r['seed'], case=r['case'], same=same, E=len(f0['final']), ep_same=r['epochs'] == f0['epochs'], sf_same=r['sf'] == f0['sf']))
        print(json.dumps(out[-1]), flush=True)
    json.dump(out, open('./v3/mbv3.json', 'w'))
