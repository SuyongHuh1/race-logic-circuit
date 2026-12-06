"""Fault tolerance on the board digits net ([96,60], g=4, out fan-in 12 theta 4), seeds 1-5.
Pre-registered fault models (fixed before any result):
  dead  : hidden cell stuck-late: output fires only at the frame ceiling T_DEAD=1023 cycles, no update, passes no token
          (v2, 2026-11-30; v1 used +2^30 which the RTL frame FSM cannot realise). Output cells excluded (reported separately).
  stuck : edge delay register stuck at a uniform random value in [2,200], updates ignored (token still passes).
  drift : post-training only, every edge delay += round(N(0, sigma)), clipped to [2,200]  (sigma in ticks).
Protocols:
  A  train clean 1000 ep -> inject -> evaluate (no retraining)
  B  A then continue on-substrate training 200 ep with the fault present (self-repair)
  C  fault present from power-on, train 1000 ep
Fractions 0, 5, 10, 20, 30 %. Validation split only (test untouched)."""
import json, sys, copy, time, numpy as np
from multiprocessing import Pool
import dgray as d
from golden import GoldenNet
from digits import onehot
from fasthw_f import train_fast, predict_f

L = [96, 60]; BIG = 1 << 30
def mk(s): return GoldenNet(64, 10, L, seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
X = d.Xg(4); Ytr = onehot(d.y[d.tr])

def masks(net, kind, frac, rs, final=None):
    nc = net.n_cells; F = max(len(s) for s in net.src); fan = [len(s) for s in net.src]
    xl = np.zeros((nc, F), np.int64); frz = np.zeros((nc, F), np.int64); dead = np.zeros(nc, np.int64)
    masks.dead = dead
    out = set(int(o) - net.n_src for o in net.out_nodes)
    if kind == 'dead':
        hid = [c for c in range(nc) if c not in out]
        for c in rs.choice(hid, int(round(frac * len(hid))), replace=False):
            dead[c] = 1
        return xl, frz, None
    if kind == 'stuck':
        E = [(c, e) for c in range(nc) for e in range(fan[c])]
        sel = rs.choice(len(E), int(round(frac * len(E))), replace=False)
        vals = {}
        for k in sel:
            c, e = E[k]; frz[c, e] = 1; vals[(c, e)] = int(rs.integers(2, 201))
        return xl, frz, vals

def apply_vals(net, final, vals):
    f = final.copy(); off = 0
    for c in range(net.n_cells):
        n = len(net.src[c])
        for e in range(n):
            if (c, e) in vals: f[off + e] = vals[(c, e)]
        off += n
    return f

def acc(net, f, xl=None, dead=None):
    p, M = predict_f(net, f, X[d.va], xl, dead); yv = d.y[d.va]
    o = M.astype(float).copy(); tr = o[np.arange(len(yv)), yv].copy(); o[np.arange(len(yv)), yv] = -1e9; G = tr - o.max(1)
    return [float((p == yv).mean()), float((G >= 2).mean())]   # v2: [accuracy, margin-qualified accuracy]

def job(a):
    s, kind, frac = a; t0 = time.time(); rs = np.random.default_rng(1000 * s + int(frac * 100) + (0 if kind == 'dead' else 7))
    net = mk(s); clean = train_fast(copy.deepcopy(net), X[d.tr], Ytr, 1000)['final']
    res = dict(seed=s, kind=kind, frac=frac, clean=acc(net, clean))
    if kind == 'drift':
        for sg in [1, 2, 4, 8, 16]:
            f = np.clip(clean + np.round(rs.normal(0, sg, clean.shape)).astype(np.int64), 2, 200)
            res['A_s%d' % sg] = acc(net, f)
            res['B_s%d' % sg] = acc(net, train_fast(copy.deepcopy(net), X[d.tr], Ytr, 200, dly0=f)['final'])
        res['sec'] = time.time() - t0; return res
    xl, frz, vals = masks(net, kind, frac, rs); dead = masks.dead
    fA = clean if vals is None else apply_vals(net, clean, vals)
    res['A'] = acc(net, fA, xl, dead)
    rB = train_fast(copy.deepcopy(net), X[d.tr], Ytr, 200, xl=xl, frz=frz, dly0=fA, dead=dead)
    res['B200'] = acc(net, rB['final'], xl, dead)
    d0 = None
    if vals is not None:
        n0 = np.concatenate([np.asarray(net.dly[c]) for c in range(net.n_cells)]); d0 = apply_vals(net, n0, vals)
    rC = train_fast(copy.deepcopy(net), X[d.tr], Ytr, 1000, xl=xl, frz=frz, dly0=d0, dead=dead)
    res['C'] = acc(net, rC['final'], xl, dead); res['sec'] = time.time() - t0
    return res

if __name__ == '__main__':
    seeds = json.loads(sys.argv[1]); kinds = json.loads(sys.argv[2]); fracs = json.loads(sys.argv[3])
    jobs = [(s, k, f) for k in kinds for f in (fracs if k != 'drift' else [0]) for s in seeds]
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs): print(json.dumps(r), flush=True)
