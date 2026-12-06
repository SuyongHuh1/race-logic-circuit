"""R6: circuit emergence on the board digits net (d1s1: [96,60], g=4, seed 1, 1000 epochs).
For each snapshot, run the jitter-free forward pass on every training image and follow each class's
'yes' rail back through the cause latches (the token path) to an input rail. Outputs r6_data.json."""
import json, copy, numpy as np
from numba import njit
import d1rtl, dgray as d
from fasthw_f import train_fast, _forward, predict_f

EPS = [0, 2, 9, 29, 99, 299, 999]          # snapshot after these epochs (0-based); plus the initial delays

@njit(cache=False)
def trace(X, nin, nsrc, ncell, src, fan, theta, dly, outn, nout):
    """chains[i, k, h] = (cell, slot) per hop from output k's yes rail; root[i, k] = input rail id."""
    N = X.shape[0]; F = src.shape[1]
    t = np.zeros(nsrc + ncell, np.int64); cause = np.zeros(ncell, np.int64)
    a = np.zeros(F, np.int64); arr = np.zeros((ncell, F), np.int64)
    xs = np.ones(ncell, np.uint64); xs2 = np.ones(ncell, np.uint64); xl = np.zeros((ncell, F), np.int64)
    dead = np.zeros(ncell, np.int64)
    edge = np.full((N, nout, 8), -1, np.int64); root = np.zeros((N, nout), np.int64)
    for i in range(N):
        _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, 0, 0, t, cause, a, arr, xl, xs2, dead)
        for k in range(nout):
            nd = outn[2 * k]; h = 0
            while nd >= nsrc:
                c = nd - nsrc; e = cause[c]
                edge[i, k, h] = c * F + e; h += 1
                nd = src[c, e]
            root[i, k] = nd
    return edge, root

def mats(net, flat):
    nc = net.n_cells; F = max(len(s) for s in net.src)
    src = np.zeros((nc, F), np.int64); dly = np.zeros((nc, F), np.int64); fan = np.array([len(s) for s in net.src])
    off = 0
    for c in range(nc):
        src[c, :fan[c]] = net.src[c]; dly[c, :fan[c]] = flat[off:off + fan[c]]; off += fan[c]
    return src, dly, fan, F

if __name__ == '__main__':
    X, Y = d1rtl.data(); net = d1rtl.make_net(); Xv = d.Xg(4)[d.va]; yv = d.y[d.va]
    init = np.concatenate([np.asarray(x) for x in net.dly])
    r = train_fast(copy.deepcopy(net), X, Y, 1000, snap_eps=EPS)
    board = json.load(open('fpga_runs/d1s1b/expected.json'))['final']
    assert list(r['snaps'][-1]) == list(r['final']) == board, 'final snapshot must equal the board-verified delays'
    snaps = [('init', init)] + [(f'ep{e + 1}', s) for e, s in zip(EPS, r['snaps'])]
    nin = net.n_bits_in; out = dict(epochs=[0] + [e + 1 for e in EPS], val=[], maps=[], top90=[], jacc=[], used=[],
                                     layer_sizes=[len(l) for l in net.layer_nodes], nsrc=net.n_src)
    for name, flat in snaps:
        src, dly, fan, F = mats(net, flat)
        edge, root = trace(X, nin, net.n_src, net.n_cells, src, fan, np.array(net.theta, np.int64), dly,
                           np.array(net.out_nodes, np.int64), net.n_bits_out)
        p, _ = predict_f(net, flat, Xv); out['val'].append(float((p == yv).mean()))
        # pixel map per class detector: bright-rail roots minus dark-rail roots, over all training images
        M = np.zeros((10, 64))
        for k in range(10):
            rk = root[:, k]
            for px in range(64):
                M[k, px] = ((rk == 2 * px).sum() - (rk == 2 * px + 1).sum()) / len(rk)
        out['maps'].append((M - M.mean(0)).tolist())          # what makes detector k different from the others
        # causal traffic per edge (all detectors, all images)
        cnt = np.bincount(edge[edge >= 0].ravel(), minlength=net.n_cells * F)
        srt = np.sort(cnt)[::-1]; cum = np.cumsum(srt) / srt.sum()
        out['top90'].append(int(np.searchsorted(cum, 0.9) + 1)); out['used'].append(int((cnt > 0).sum()))
        sets = [set(edge[:, k][edge[:, k] >= 0].ravel()) for k in range(10)]
        J = [len(sets[a] & sets[b]) / len(sets[a] | sets[b]) for a in range(10) for b in range(a + 1, 10)]
        out['jacc'].append(float(np.mean(J)))
        if name in ('init', 'ep1000'):
            # per-edge traffic for the graph panel: (src node, dst node, count)
            E = []
            for c in range(net.n_cells):
                for e in range(fan[c]):
                    E.append([int(src[c, e]), int(net.n_src + c), int(cnt[c * F + e])])
            out['graph_' + name] = E
        print(name, 'val %.3f' % out['val'][-1], 'edges for 90%% traffic %d' % out['top90'][-1], 'used', out['used'][-1],
              'jaccard %.3f' % out['jacc'][-1], flush=True)
    out['out_nodes'] = [int(x) for x in net.out_nodes]; out['total_edges'] = int(sum(fan))
    json.dump(out, open('r6_data.json', 'w'))
