"""Firing-set trees: for a cell, its theta earliest arrivals made it fire; recurse to input rails.
Map for detector k = mean over training images of [roots(yes rail) - roots(no rail)], bright minus dark rail."""
import json, copy, numpy as np
from numba import njit
import d1rtl, dgray as d
from fasthw_f import train_fast, _forward
from r6_emerge import mats, EPS

@njit(cache=False)
def tree_maps(X, nin, nsrc, ncell, src, fan, theta, dly, outn, nout):
    N = X.shape[0]; F = src.shape[1]
    t = np.zeros(nsrc + ncell, np.int64); cause = np.zeros(ncell, np.int64)
    a = np.zeros(F, np.int64); arr = np.zeros((ncell, F), np.int64)
    xs = np.ones(ncell, np.uint64); xs2 = np.ones(ncell, np.uint64); xl = np.zeros((ncell, F), np.int64)
    dead = np.zeros(ncell, np.int64)
    R = np.zeros((nout, 2, nsrc))           # rail weight per input rail, yes / no
    stack = np.zeros(4096, np.int64); wst = np.zeros(4096)
    for i in range(N):
        _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, 0, 0, t, cause, a, arr, xl, xs2, dead)
        for k in range(nout):
            for side in range(2):
                sp = 0; stack[0] = outn[2 * k + side]; wst[0] = 1.0; sp = 1
                while sp > 0:
                    sp -= 1; nd = stack[sp]; w = wst[sp]
                    if nd < nsrc:
                        R[k, side, nd] += w; continue
                    c = nd - nsrc; th = theta[c]; tf = t[nd]
                    # the theta earliest arrivals (ties by slot) = arrivals <= fire time, first th of them
                    cnt = 0
                    for e in range(fan[c]):
                        if arr[c, e] <= tf and cnt < th:
                            cnt += 1
                    used = 0
                    for e in range(fan[c]):
                        if arr[c, e] <= tf and used < th:
                            used += 1; stack[sp] = src[c, e]; wst[sp] = w / cnt; sp += 1
    return R / N

if __name__ == '__main__':
    X, Y = d1rtl.data(); net = d1rtl.make_net()
    init = np.concatenate([np.asarray(x) for x in net.dly])
    r = train_fast(copy.deepcopy(net), X, Y, 1000, snap_eps=EPS)
    I = d.I[d.tr].astype(float); y = d.y[d.tr]
    P = np.array([I[y == k].mean(0) for k in range(10)]); P -= P.mean(0)
    out = []
    for name, flat in [('init', init)] + [(f'ep{e+1}', s) for e, s in zip(EPS, r['snaps'])]:
        src, dly, fan, F = mats(net, flat)
        R = tree_maps(X, 64, net.n_src, net.n_cells, src, fan, np.array(net.theta, np.int64), dly, np.array(net.out_nodes, np.int64), 10)
        M = (R[:, 0, 0:128:2] - R[:, 0, 1:128:2]) - (R[:, 1, 0:128:2] - R[:, 1, 1:128:2])
        c = [np.corrcoef(M[k], P[k])[0, 1] for k in range(10)]
        print(name, 'corr %.2f min %.2f' % (np.mean(c), min(c)))
        out.append(M.tolist())
    json.dump(out, open('r6_tree.json', 'w'))
