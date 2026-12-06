"""Audit follow-up (12-06): training-loss trace of the selected SPSA setting (batch 128, p=1) on the v3.0 digits net, and the same hinge loss
(margin 6, full training set) for v3.0 (dH_base) after training. Seeds 101-103. Reuses v3/k2_b6.py functions unchanged except for chunked logging."""
import sys, json
sys.argv = ['k2_b6.py', 'spsa']
sys.path.insert(0, './v3'); sys.path.insert(0, '.')
import k2_b6 as K
import numpy as np, copy
from numba import njit
from fasthw_q15 import train_fast
from digits import onehot
cfg, d = K.cfg, K.d
@njit(cache=False)
def spsa_chunk(X, Y, nin, nsrc, ncell, src, fan, theta, dly, outn, mg, steps, B, pu, nmin, nmax):
    N = X.shape[0]   # same body as k2_b6.spsa without the per-call reseed, so chunks continue one random stream
    for st in range(steps):
        idx = np.random.randint(0, N, B)
        D = np.zeros(dly.shape, np.int64)
        for c in range(ncell):
            for e in range(fan[c]): D[c, e] = 1 if np.random.random() < 0.5 else -1
        Lp = K.loss(X, Y, idx, nin, nsrc, ncell, src, fan, theta, dly + D, outn, mg)
        Lm = K.loss(X, Y, idx, nin, nsrc, ncell, src, fan, theta, dly - D, outn, mg)
        if Lp == Lm: continue
        sg = 1 if Lp > Lm else -1
        for c in range(ncell):
            for e in range(fan[c]):
                if pu >= 1.0 or np.random.random() < pu:
                    v = dly[c, e] - sg * D[c, e]
                    dly[c, e] = min(max(v, nmin), nmax)
    return dly
@njit(cache=False)
def seed_nb(s): np.random.seed(s)
out = {}
X = np.asarray(d.Xg(cfg['g']), np.int64); Ytr = onehot(d.y[d.tr]).astype(np.int64); Xtr = X[d.tr]; allidx = np.arange(len(Xtr)); B = 128
for s in (101, 102, 103):
    net = K.mk(s); src, dly, fan = K.arrays(net); th = np.array(net.theta, np.int64); outn = np.array(net.out_nodes, np.int64); mg = cfg['margin']
    args = (net.n_bits_in, net.n_src, net.n_cells, src, fan, th)
    steps = 1000 * len(Xtr) // (2 * B); chunks = 50; trace = [float(K.loss(Xtr, Ytr, allidx, *args, dly, outn, mg))]
    seed_nb(s)
    for k in range(chunks):
        dly = spsa_chunk(Xtr, Ytr, *args, dly, outn, mg, steps // chunks, B, 1.0, 2, 127)
        trace.append(float(K.loss(Xtr, Ytr, allidx, *args, dly, outn, mg)))
    r = train_fast(copy.deepcopy(K.mk(s)), Xtr, Ytr, cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    net2 = K.mk(s); src2, d2, fan2 = K.arrays(net2); off = 0; fin = np.asarray(r['final'])
    for c in range(net2.n_cells): d2[c, :fan2[c]] = fin[off:off + fan2[c]]; off += fan2[c]
    out[s] = dict(spsa_trace=trace, spsa_start=trace[0], spsa_end=trace[-1], v3_end=float(K.loss(Xtr, Ytr, allidx, net2.n_bits_in, net2.n_src, net2.n_cells, src2, fan2, th, d2, outn, mg)))
    print(s, round(trace[0], 2), round(min(trace), 2), round(trace[-1], 2), 'v3', round(out[s]['v3_end'], 3), flush=True)
json.dump(out, open('v3/spsa_loss.json', 'w'), indent=1)
