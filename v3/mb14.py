"""v1.4 (S2-e) multi-board check, v1.4 spec (env THETA RSHARED-free fasthw rmode=1 order via env ORDER, SIG1 GMAX NMAX): uniform latency k on every edge crossing a layer cut must leave learning bit-identical."""
import numpy as np, json, math, copy
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
import sys; sys.path.insert(0, 'v2'); from v12test import tables
def layer_of(net):
    lay = np.zeros(net.n_src + net.n_cells, int)
    for li, nodes in enumerate(net.layer_nodes):
        for nd in nodes: lay[nd] = li + 1
    return lay
def xl_for(net, cuts, k, skew_seed=None):
    lay = layer_of(net); F = max(len(s) for s in net.src)
    xl = np.zeros((net.n_cells, F), int); rng = np.random.default_rng(skew_seed) if skew_seed is not None else None
    ncross = 0
    for c in range(net.n_cells):
        dst = lay[net.n_src + c]
        for e, s in enumerate(net.src[c]):
            n = sum(1 for cut in cuts if lay[s] <= cut < dst)   # number of board boundaries this wire crosses
            if n:
                ncross += 1
                xl[c, e] = n * k + (int(rng.integers(0, 2)) if rng is not None else 0)
    return xl, ncross
CASES = [('k1_cut1', [1], 1, None), ('k2_cut1', [1], 2, None), ('k5_cut1', [1], 5, None),
         ('k2_cut1+2', [1, 2], 2, None), ('skew_cut1', [1], 2, 1), ('skew_cut1+2', [1, 2], 2, 2)]
def run(it):
    out = []
    for skip in (False,):
        L = [24 + 12 * (it['nout'] - 1)] * (math.ceil(math.log2(it['nin'])) + 1)
        net = GoldenNet(it['nin'], it['nout'], L, seed=it['seed'], skip=False, disjoint_out=True)
        ref = train_fast(copy.deepcopy(net), it['X'], it['Y'], 6000, rmode=1)
        for name, cuts, k, sk in CASES:
            if skip and name not in ('k2_cut2',): continue
            xl, nc = xl_for(net, cuts, k, None if sk is None else it['seed'] * 10 + sk)
            r = train_fast(copy.deepcopy(net), it['X'], it['Y'], 6000, xl=xl, rmode=1)
            out.append(dict(g=it['g'], f=it['f'], skip=skip, case=name, ncross=nc,
                            identical=bool(np.array_equal(r['final'], ref['final']) and r['epochs'] == ref['epochs']),
                            ok_ref=ref['ok'], ok=r['ok']))
    return out
if __name__ == '__main__':
    T = [t for t in tables(seed=20261203, groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2)), base=3000) if t['g'] in ('4x1', '5x1', '5x2') and t['f'] < 10]
    with Pool(2) as p:
        R = [x for chunk in p.imap_unordered(run, T) for x in chunk]
    json.dump(R, open('v3/mb14.json', 'w'))
    from collections import defaultdict
    by = defaultdict(list)
    for r in R: by[(r['skip'], r['case'])].append(r)
    for (skip, case), L in sorted(by.items()):
        print(f"{'skip ' if skip else 'layer'} {case:12s} identical {sum(r['identical'] for r in L)}/{len(L)}  "
              f"solved ref {sum(r['ok_ref'] for r in L)} -> with links {sum(r['ok'] for r in L)}  crossing wires/net {np.mean([r['ncross'] for r in L]):.0f}")
