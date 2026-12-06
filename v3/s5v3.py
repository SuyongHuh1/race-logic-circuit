"""Stage 5 (v3.0 flow, pre-registered 12-04): downstream analyses on the final digits configs.
cond: dH_base (v3.0) or dfin (v1.5), configs from s3d21.py. Seeds 101-115 unless noted. Validation split only.
modes:
  r1    : ablations of v3.0 (A1 no jitter, A2 fixed k=5 no sleep, A4 stride order, A5 margin 0, A6 skip, A7 shared rail parents,
          A8 binary input, A9 original output layer)            -> python v3/s5v3.py r1 <abl> out
  fault : dead (hidden cell stuck late = +1023 cycles on all its inputs), stuck (edge register frozen at U[2,127]),
          drift (post-training N(0,sigma) per edge, clipped [2,127]); fractions 5/10/20/30 %; protocols A (inject, no retrain),
          B (+200 ep on-substrate retraining with the fault), C (fault from power-on, 1000 ep); B curve every 10 ep (SNAP).
          seeds 101-105                                          -> python v3/s5v3.py fault <cond> out
  loc   : locality-constrained hidden connectivity, window fraction w (1 = global)   -> python v3/s5v3.py loc <cond> <w> out
  x3    : measured FPGA tap tables (dl_taps.npy, 64 taps) vs ideal linear taps, in-situ learning; seeds 101-105
                                                                 -> python v3/s5v3.py x3 <cond> out
  r10   : error diversity (pairwise Jaccard of error sets, vote ensemble) of 7 race nets, seeds 101-107 -> python v3/s5v3.py r10 <cond> out"""
import sys, os, json, copy
mode = sys.argv[1]
import importlib.util
cond = sys.argv[2] if mode != 'r1' else {'A1_nojitter': 'dH_A1', 'A2_fixed_k5': 'dH_A2'}.get(sys.argv[2], 'dH_base')
_argv = sys.argv; sys.argv = [_argv[0], cond, '/dev/null']
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec)
if mode == 'fault': os.environ['SNAP'] = '10'
ab = _argv[2] if mode == 'r1' else None
spec.loader.exec_module(m)   # sets os.environ from cfg
sys.argv = _argv
cfg = m.C[cond]; d = m.d; np = m.np
from digits import onehot, predict
from golden import GoldenNet
from multiprocessing import Pool
NMAX = int(os.environ.get('NMAX', 127))
def mk(s, **kw):
    a = dict(fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4)); a.update(kw)
    return GoldenNet(64, 10, cfg['L'], **a)
def T(net, X, ep=None, **kw):
    from fasthw_q15 import train_fast
    a = dict(rmode=cfg['rmode'], order=1, margin=cfg['margin']); a.update(kw)
    return train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), ep or cfg.get('E', 1000), **a)
def acc(net, f, X, xl=None):
    from fasthw_f import predict_f
    p, _ = predict_f(net, f, X[d.va], xl); return float((p == d.y[d.va]).mean())

def r1(s):
    X = d.Xg(cfg['g']); kw = {}; nk = {}
    if ab == 'A4_stride_order': kw['order'] = 0
    if ab == 'A5_margin0': kw['margin'] = 0
    if ab == 'A6_skip': nk['skip'] = True
    if ab == 'A7_shared_rail_parents': nk['disjoint_out'] = False
    if ab == 'A9_orig_output': nk.update(out_fan_in=None, out_theta=None)
    if ab == 'A8_binary_input':
        from sklearn.datasets import load_digits
        XB = (load_digits().data > 7).astype(np.int64); X = XB
    net = mk(s, **nk); r = T(net, X, **kw)
    return dict(mode='r1', abl=ab, seed=s, val=acc(net, r['final'], X), sframes=r.get('sleep_frames', 0))

def fault_job(s):
    X = d.Xg(cfg['g']); net = mk(s); nc = net.n_cells; F = max(len(q) for q in net.src); fan = [len(q) for q in net.src]
    rc = T(net, X); clean = rc['final']; out = []
    outc = set(int(o) - net.n_src for o in net.out_nodes); hid = [c for c in range(nc) if c not in outc]
    E = [(c, e) for c in range(nc) for e in range(fan[c])]
    def curve(r, xl): return [acc(net, np.concatenate([r['snaps'][q][c, :fan[c]] for c in range(nc)]), X, xl) for q in range(len(r['snaps']))]
    for kind in ('dead', 'stuck'):
        for frac in (0.05, 0.1, 0.2, 0.3):
            rs = np.random.default_rng(1000 * s + int(frac * 100) + (0 if kind == 'dead' else 7))
            xl = np.zeros((nc, F), np.int64); frz = np.zeros((nc, F), np.int64); f = clean.copy(); f0 = None
            if kind == 'dead':
                for c in rs.choice(hid, int(round(frac * len(hid))), replace=False): xl[c, :] = 1023
            else:
                off = np.concatenate([[0], np.cumsum(fan)])
                vals = {}
                for k in rs.choice(len(E), int(round(frac * len(E))), replace=False):
                    c, e = E[k]; frz[c, e] = 1; vals[off[c] + e] = int(rs.integers(2, NMAX + 1))
                for k, v in vals.items(): f[k] = v
                f0 = np.concatenate([(np.asarray(q)) for q in net.dly]).astype(np.int64)
                for k, v in vals.items(): f0[k] = v
            A = acc(net, f, X, xl)
            rB = T(net, X, 200, xl=xl, frz=frz, dly0=f)
            rC = T(net, X, None, xl=xl, frz=frz, dly0=f0)
            out.append(dict(mode='fault', c=cond, seed=s, kind=kind, frac=frac, clean=acc(net, clean, X), A=A, B=acc(net, rB['final'], X, xl), C=acc(net, rC['final'], X, xl), Bcurve=curve(rB, xl)))
    for sg in (1, 2, 4, 8, 16):
        rs = np.random.default_rng(1000 * s + sg)
        f = np.clip(clean + np.round(rs.normal(0, sg, clean.shape)).astype(np.int64), 2, NMAX)
        rB = T(net, X, 200, dly0=f)
        out.append(dict(mode='fault', c=cond, seed=s, kind='drift', frac=sg, clean=acc(net, clean, X), A=acc(net, f, X), B=acc(net, rB['final'], X), Bcurve=curve(rB, None)))
    return out

def loc_job(a):
    s, w = a; X = d.Xg(cfg['g']); net = mk(s)
    if w < 1:
        r_ = np.random.default_rng(s + 77); prev = list(range(2 * 64))
        for L, nodes in enumerate(net.layer_nodes[:-1]):
            Np = len(prev); ww = max(cfg['fan'], int(round(w * Np)))
            for i, nd in enumerate(nodes):
                c = nd - net.n_src; k = len(net.src[c]); ctr = int((i + 0.5) * Np / len(nodes)); lo = min(max(0, ctr - ww // 2), Np - ww)
                net.src[c] = np.array(sorted(prev[lo + j] for j in r_.choice(ww, size=k, replace=False))).astype(int)
            prev = list(nodes)
    r = T(net, X); return dict(mode='loc', c=cond, w=w, seed=s, val=acc(net, r['final'], X))

def x3_job(s):
    from fasthw_lut import train_fast as TL, predict_f as PL, TS
    A_ = np.load('./dl_taps.npy') * 1000.0
    X = d.Xg(cfg['g']); Ytr = onehot(d.y[d.tr]); yv = d.y[d.va]; net = mk(s); nc = net.n_cells; F = max(len(q) for q in net.src)
    rs = np.random.default_rng(500 + s); Li = np.zeros((nc, F, 64), np.int64); Lm = np.zeros((nc, F, 64), np.int64)
    for c in range(nc):
        for e in range(len(net.src[c])):
            Li[c, e] = np.round(A_[:, 0].mean() + TS * np.arange(64)); Lm[c, e] = np.round(A_[rs.integers(8)])
    d0 = np.clip(np.concatenate([(np.asarray(q) - 20) // 2 for q in net.dly]), 0, 63).astype(np.int64)
    kw = dict(kmode=3, kconst=1) if cond == 'dH_base' else {}
    def a_(f, L): p, _ = PL(net, f, X[d.va], lut=L); return float((p == yv).mean())
    ri = TL(copy.deepcopy(net), X[d.tr], Ytr, 1000, margin=cfg['margin'] * TS, dly0=d0, lut=Li, rmode=cfg['rmode'], order=1, **kw)
    rm = TL(copy.deepcopy(net), X[d.tr], Ytr, 1000, margin=cfg['margin'] * TS, dly0=d0, lut=Lm, rmode=cfg['rmode'], order=1, **kw)
    return dict(mode='x3', c=cond, seed=s, ideal=a_(ri['final'], Li), measured_insitu=a_(rm['final'], Lm), offline_transfer=a_(ri['final'], Lm),
                taps_at_top=float((rm['final'] == 63).mean()), sf=rm.get('sleep_frames', 0))

def r10_job(s):
    X = d.Xg(cfg['g']); net = mk(s); r = T(net, X)
    from fasthw_f import predict_f
    p, M = predict_f(net, r['final'], X[d.va]); return dict(seed=s, p=p.tolist())

if __name__ == '__main__':
    outp = _argv[-1]
    with Pool(2) as P, open(outp, 'a') as fo:
        if mode == 'r1': R = P.imap_unordered(r1, range(101, 116))
        elif mode == 'fault': R = (x for L in P.imap_unordered(fault_job, range(101, 106)) for x in L)
        elif mode == 'loc': R = P.imap_unordered(loc_job, [(s, float(_argv[3])) for s in range(101, 116)])
        elif mode == 'x3':
            if cond == 'dH_base': os.environ.update(dict(SLEEP='3', KS='4', SLEND='50'))
            R = P.imap_unordered(x3_job, range(101, 106))
        elif mode == 'r10':
            import itertools
            res = sorted(P.map(r10_job, range(101, 108)), key=lambda r: r['seed']); yv = d.y[d.va]
            W = [np.array(r['p']) != yv for r in res]
            jac = [float((W[i] & W[j]).sum() / max((W[i] | W[j]).sum(), 1)) for i, j in itertools.combinations(range(7), 2)]
            vote = np.array([np.bincount(col, minlength=10) for col in np.stack([np.array(r['p']) for r in res], 1)]).argmax(1)
            R = [dict(mode='r10', c=cond, acc=[float(1 - w.mean()) for w in W], jaccard_mean=float(np.mean(jac)), vote_acc=float((vote == yv).mean()))]
        for r in R: fo.write(json.dumps(r) + '\n'); fo.flush()
