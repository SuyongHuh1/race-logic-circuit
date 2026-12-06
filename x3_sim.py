"""X-3 simulation: learning on the 8 measured FPGA tap tables (tap index learned, physical ps delays unknown to the learner)."""
import json, copy, numpy as np
from multiprocessing import Pool
import dgray as d
from golden import GoldenNet
from digits import onehot
from fasthw_lut import train_fast, predict_f, TS
A = np.load('dl_taps.npy') * 1000.0          # (8 lines, 64 taps) ps
X = d.Xg(4); Ytr = onehot(d.y[d.tr]); yv = d.y[d.va]
def luts(net, kind, s):
    nc = net.n_cells; F = max(len(q) for q in net.src); L = np.zeros((nc, F, 64), np.int64)
    rs = np.random.default_rng(500 + s)
    for c in range(nc):
        for e in range(len(net.src[c])):
            if kind == 'ideal': L[c, e] = np.round(A[:, 0].mean() + TS * np.arange(64))
            else: L[c, e] = np.round(A[rs.integers(8)])
    return L
def job(s):
    net = GoldenNet(64, 10, [96, 60], seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    d0 = np.concatenate([(np.asarray(q) - 20) // 2 for q in net.dly]).astype(np.int64)
    Li, Lm = luts(net, 'ideal', s), luts(net, 'measured', s)
    def acc(f, L): p, _ = predict_f(net, f, X[d.va], lut=L); return float((p == yv).mean())
    ri = train_fast(copy.deepcopy(net), X[d.tr], Ytr, 1000, margin=6 * TS, dly0=d0, lut=Li)
    rm = train_fast(copy.deepcopy(net), X[d.tr], Ytr, 1000, margin=6 * TS, dly0=d0, lut=Lm)
    return dict(seed=s, ideal=acc(ri['final'], Li), measured_insitu=acc(rm['final'], Lm),
                offline_transfer=acc(ri['final'], Lm), train_ideal=ri['hits'] / 1024, train_measured=rm['hits'] / 1024,
                taps_used_max=int(rm['final'].max()), taps_at_top=float((rm['final'] == 63).mean()))
if __name__ == '__main__':
    with Pool(2) as p: R = p.map(job, range(101, 106))
    json.dump(R, open('x3_sim.json', 'w'), indent=1)
    for k in ('ideal', 'measured_insitu', 'offline_transfer', 'train_ideal', 'train_measured', 'taps_at_top'):
        v = [r[k] for r in R]; print(f'{k:18s} {100*np.mean(v):5.1f} ± {100*np.std(v):.1f}   {[round(100*x,1) for x in v]}')
