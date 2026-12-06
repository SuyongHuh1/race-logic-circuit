"""Race decision rules for MNIST one-vs-rest. Board k raises its 'yes' wire when the m-th of its P 'yes' rails fires;
the judge picks the board whose wire rises first (ties: lowest class index, as a priority encoder would)."""
import json, sys, copy, numpy as np
from numba import njit
from fasthw import _forward
import mnist_size as M, mn_rtl, mnist_ovr2 as O
from digits import predict

@njit(cache=False)
def _times(X, nin, nsrc, ncell, src, fan, theta, dly, outn):
    t = np.zeros(nsrc + ncell, np.int64); cause = np.zeros(ncell, np.int64)
    a = np.zeros(src.shape[1], np.int64); arr = np.zeros((ncell, src.shape[1]), np.int64)
    xs = np.ones(ncell, np.uint64); xs2 = np.ones(ncell, np.uint64); xl = np.zeros((ncell, src.shape[1]), np.int64)
    T = np.zeros((X.shape[0], outn.shape[0]), np.int64)
    for i in range(X.shape[0]):
        _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, 0, 0, t, cause, a, arr, xl, xs2)
        for j in range(outn.shape[0]): T[i, j] = t[outn[j]]
    return T
def out_times(net, final, X):
    ncell = net.n_cells; F = max(len(s) for s in net.src)
    src = np.zeros((ncell, F), np.int64); dly = np.zeros((ncell, F), np.int64); fan = np.array([len(s) for s in net.src], np.int64); off = 0
    for c in range(ncell):
        src[c, :fan[c]] = net.src[c]; dly[c, :fan[c]] = final[off:off + fan[c]]; off += fan[c]
    return _times(np.asarray(X, np.int64), net.n_bits_in, net.n_src, ncell, src, fan, np.array(net.theta, np.int64), dly, np.array(net.out_nodes, np.int64))
def judge(Tyes, y, P):
    """Tyes: list over classes of (n, P) yes-rail times. returns accuracy for m = 1..P"""
    res = {}
    for m in range(1, P + 1):
        Tk = np.stack([np.sort(T, 1)[:, m - 1] for T in Tyes], 1)     # (n, 10)
        res[m] = round(float((Tk.argmin(1) == y).mean()), 4)          # argmin = lowest index on ties
    return res
if __name__ == '__main__':
    # board-learned delays from mn1b
    e = json.load(open('fpga_runs/mn1b/expected.json'))
    net = mn_rtl.make_net(); X, y = M.load(); va = np.arange(50000, 60000); P = 8
    Tyes = []; S = []
    for k in range(10):
        fin = np.array(e['classes'][str(k)]['final'])
        T = out_times(net, fin, X[va]); Tyes.append(T[:, 0::2]); S.append((T[:, 1::2] - T[:, 0::2]).sum(1))
    print('margin-sum decision (reference):', round(float((np.stack(S, 1).argmax(1) == y[va]).mean()), 4))
    r = judge(Tyes, y[va], P); print('race: m-th yes rail ->', r)
    # tie statistics for the best m
    m = max(r, key=r.get); Tk = np.stack([np.sort(T, 1)[:, m - 1] for T in Tyes], 1); srt = np.sort(Tk, 1)
    print('m', m, 'fraction of images with a tie at the winning time', round(float((srt[:, 0] == srt[:, 1]).mean()), 4),
          '| median lead of winner (cycles)', float(np.median(srt[:, 1] - srt[:, 0])))
