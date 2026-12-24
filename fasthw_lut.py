"""Numba re-implementation of golden.train_hw (bit-exact), with ablation options.

opts (all ints, so numba can take them):
  kmode   0 = annealed schedule (frozen), 1 = no jitter (k=0), 2 = constant k = ks[0]
  rmode   0 = per-edge random slice (frozen), 1 = one slice shared by all edges of a cell
  order   0 = random start + odd stride (frozen), 1 = sequential
  margin  decision margin in cycles (frozen 6)
  reheat  0 = off (frozen); P>0 = restart the k schedule after P evals without a new best
"""
import numpy as np
import os as _os
EVM = int(_os.environ.get('EVM', '0'))   # v2 eval margin (cycles, or ps in fasthw_lut); 0 = legacy strict t_r < t_w
from numba import njit
from golden import GoldenNet, k_table, GSEED, T_LATE, G_MAX
import os
SLEEP = int(os.environ.get('SLEEP', '0')); KS = int(os.environ.get('KS', '4')); SLEND = int(os.environ.get('SLEND', '0'))
N_MIN = 0; N_MAX = int(os.environ.get('NTAP', '64')) - 1; TS = 308; ACCW = int(os.environ.get('ACCW', '0')); KSUB = int(os.environ.get('KSUB', '0')); KCAP = int(os.environ.get('KCAP', '99')); ESC = int(os.environ.get('ESC', '0')); WIN = int(os.environ.get('WIN', '0')); TLATE = int(os.environ.get('TLATE', str(T_LATE)))   # tap indices; times in ps (1 tick = 308 ps = mean measured tap step)

M32 = np.uint64(0xFFFFFFFF)


T_DEAD = 1023

@njit(cache=False)
def _xs(x):
    x = x ^ ((x << np.uint64(13)) & M32)
    x = x ^ (x >> np.uint64(17))
    x = x ^ ((x << np.uint64(5)) & M32)
    return x & M32


@njit(cache=False)
def _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, mask, rmode, t, cause, a, arr, xl, xs2, dead, lut):
    for c in range(ncell):
        xs[c] = _xs(xs[c])
        xs2[c] = _xs(xs2[c])
    for q in range(nsrc + ncell):
        t[q] = 1 << 40
    for b in range(nin):
        v = X[i, b]
        if v >= 100000:          # graded input: code = 100000 + g*100 + L, L in 0..15
            g = (v - 100000) // 100; L = (v - 100000) % 100
            t[2 * b] = TS * g * (15 - L); t[2 * b + 1] = TS * g * L
        elif v:
            t[2 * b] = 0; t[2 * b + 1] = TS * TLATE
        else:
            t[2 * b] = TS * TLATE; t[2 * b + 1] = 0
    t[2 * nin] = 0
    for c in range(ncell):
        f = fan[c]
        for e in range(f):
            if rmode == 2:
                hh = (xs[c] * np.uint64(2654435761 + 40503 * e)) & M32
                r = np.int64(hh >> np.uint64(27)) & mask
            elif rmode == 1:
                r = np.int64(xs[c] & np.uint64(31)) & mask
            elif e < 6:
                r = np.int64((xs[c] >> np.uint64(5 * e)) & np.uint64(31)) & mask
            else:
                r = np.int64((xs2[c] >> np.uint64(5 * (e - 6))) & np.uint64(31)) & mask
            a[e] = t[src[c, e]] + lut[c, e, min(dly[c, e] + r, N_MAX)] + xl[c, e]
            arr[c, e] = a[e]
        # theta-th smallest, ties by lower slot index
        th = theta[c]
        used = 0
        best_e = 0
        for k in range(th):
            bv = 1 << 62; be = -1
            for e in range(f):
                if (used >> e) & 1:
                    continue
                if a[e] < bv:
                    bv = a[e]; be = e
            used |= (1 << be)
            best_e = be
        cause[c] = best_e
        t[nsrc + c] = a[best_e]
        if WIN > 0:             # physical cause latch: lowest-index input that rose within WIN ps before the fire
            for e in range(f):
                if a[e] <= a[best_e] and a[e] > a[best_e] - WIN:
                    cause[c] = e
                    break
        if dead[c]:
            cause[c] = 0
            t[nsrc + c] = T_DEAD


@njit(cache=False)
def _train(X, Y, nin, nout, nsrc, ncell, src, fan, theta, dly, xs, outn, ks, epochs,
           kmode, rmode, order, margin, reheat, eval_every, gseed, kconst, upd, hist, clipc, tokc, credit, W, xl, xs2, frz, dead, snap, snapbuf, lut, evm):
    N = X.shape[0]
    t = np.zeros(nsrc + ncell, np.int64)
    cause = np.zeros(ncell, np.int64)
    a = np.zeros(src.shape[1], np.int64)
    arr = np.zeros((ncell, src.shape[1]), np.int64)
    g = np.zeros(nsrc + ncell, np.int64)
    gx = np.uint64(gseed)
    best = -1; since = 0; kpos = 0
    hits = 0; ep_done = epochs - 1
    nreheat = 0
    escd = False
    petok = 0; sptr = 0; slf = 0
    smask = (1 << KS) - 1
    for ep in range(epochs):
        gx = _xs(gx)
        st = np.int64(gx & np.uint64(N - 1))
        if N > 1:
            sd = 2 * np.int64((gx >> np.uint64(8)) & np.uint64(N // 2 - 1)) + 1
        else:
            sd = 1
        if kmode == 0:
            k = ks[kpos]
            if not escd and k > KCAP:
                k = KCAP
        elif kmode == 1:
            k = 0
        elif kmode == 2:
            k = ks[0]
        else:
            k = kconst
        mask = (1 << k) - 1
        nsf = 0
        if SLEEP == 3 and (SLEND == 0 or ep < epochs - SLEND):
            nsf = petok
            if nsf > 0:
                tokc[2] += 1
        etok = 0
        for j in range(N + nsf):
            if j >= N:
                i = sptr; sptr = (sptr + 1) % N; slf += 1
                _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, smask, rmode, t, cause, a, arr, xl, xs2, dead, lut)
            else:
                i = (st + sd * j) % N if order == 0 else j
                _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, mask, rmode, t, cause, a, arr, xl, xs2, dead, lut)
            any_tok = False
            for q in range(nsrc + ncell):
                g[q] = 0
            for b in range(nout):
                n1 = outn[2 * b]; n0 = outn[2 * b + 1]
                if Y[i, b]:
                    r = n1; w = n0
                else:
                    r = n0; w = n1
                if t[w] - t[r] < margin:
                    g[r] += 1; g[w] -= 1; any_tok = True
                    if ACCW > 0:
                        lim = 1 << (ACCW - 1)
                        g[r] = min(max(g[r], -lim), lim - 1); g[w] = min(max(g[w], -lim), lim - 1)
            if any_tok:
                tokc[0] += 1
                if j < N:
                    etok += 1
                for c in range(ncell - 1, -1, -1):
                    gv = g[nsrc + c]
                    gc = min(max(gv, -G_MAX), G_MAX)
                    if gc != 0 and dead[c]:
                        tokc[0] += 1 << 32      # coverage: token reached a dead cell
                    if gc == 0 or dead[c]:
                        continue
                    jj = cause[c]
                    upd[c] += 1
                    if credit == 0:
                        nv = dly[c, jj] - gc
                        if nv < N_MIN:
                            clipc[0] += 1
                        if nv > N_MAX:
                            clipc[1] += 1
                        if frz[c, jj] == 0:
                            dly[c, jj] = min(max(nv, N_MIN), N_MAX)
                        g[src[c, jj]] += gc
                        if ACCW > 0:
                            lim = 1 << (ACCW - 1)
                            g[src[c, jj]] = min(max(g[src[c, jj]], -lim), lim - 1)
                    else:
                        tf = t[nsrc + c]
                        for e in range(fan[c]):
                            if abs(arr[c, e] - tf) <= W:
                                nv = dly[c, e] - gc
                                dly[c, e] = min(max(nv, N_MIN), N_MAX)
                                if credit == 2:
                                    g[src[c, e]] += gc
                        if credit == 1:
                            g[src[c, jj]] += gc
        petok = etok
        if snap[ep] >= 0:
            snapbuf[snap[ep]] = dly
        kpos += 1
        if kpos >= epochs:
            kpos = epochs - 1
        if ep % eval_every == 0 or ep == epochs - 1:
            hits = 0
            for i in range(N):
                _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, 0, rmode, t, cause, a, arr, xl, xs2, dead, lut)
                ok = True
                for b in range(nout):
                    n1 = outn[2 * b]; n0 = outn[2 * b + 1]
                    if Y[i, b]:
                        r = n1; w = n0
                    else:
                        r = n0; w = n1
                    if (evm == 0 and not (t[r] < t[w])) or (evm > 0 and t[w] - t[r] < evm):
                        ok = False
                if ok:
                    hits += 1
            hist[ep // eval_every] = hits
            if hits == N:
                ep_done = ep
                break
            if hits > best:
                best = hits; since = 0
            else:
                since += 1
                if ESC > 0 and since >= ESC:
                    escd = True
                if reheat > 0 and since >= reheat:
                    kpos = 0; since = 0; best = -1; nreheat += 1
    tokc[1] = slf
    return hits, ep_done, nreheat


def train_fast(net, X, Y, epochs=1500, kmode=0, rmode=0, order=None, margin=6, reheat=0, eval_every=5, kconst=0, credit=0, W=0, xl=None, frz=None, dly0=None, dead=None, snap_eps=(), lut=None):
    if order is None: order = int(_os.environ.get('ORDER', 0)) if '_os' in globals() else int(__import__('os').environ.get('ORDER', 0))   # v3/S5 default override
    X = np.asarray(X, np.int64); Y = np.asarray(Y, np.int64)
    if __import__('os').environ.get('ORDPAD') == '1':   # v3.1: RTL stride order, ROM padded cyclically to the next power of two
        order = 0; n0 = len(X); n2 = 1 << max(0, int(n0 - 1).bit_length())
        if n2 != n0: rep = np.arange(n2) % n0; X = X[rep]; Y = Y[rep]
    ncell = net.n_cells
    F = max(len(s) for s in net.src)
    src = np.zeros((ncell, F), np.int64); dly = np.zeros((ncell, F), np.int64)
    fan = np.array([len(s) for s in net.src], np.int64)
    for c in range(ncell):
        src[c, :fan[c]] = net.src[c]; dly[c, :fan[c]] = net.dly[c]
    if dly0 is not None:
        off = 0
        for c in range(ncell):
            dly[c, :fan[c]] = dly0[off:off + fan[c]]; off += fan[c]
    xs = np.array(net.xs, np.uint64)
    ks = np.maximum(np.array(k_table(epochs), np.int64) - KSUB, 0)   # cap applied inside _train (ESC can lift it)
    upd = np.zeros(ncell, np.int64); hist = np.full(epochs // eval_every + 2, -1, np.int64)
    clipc = np.zeros(2, np.int64); tokc = np.zeros(3, np.int64)
    snap = np.full(epochs, -1, np.int64)
    for q, e_ in enumerate(snap_eps): snap[e_] = q
    snapbuf = np.zeros((max(1, len(snap_eps)), ncell, F), np.int64)
    hits, ep, nre = _train(X, Y, net.n_bits_in, net.n_bits_out, net.n_src, ncell, src, fan,
                           np.array(net.theta, np.int64), dly, xs, np.array(net.out_nodes, np.int64),
                           ks, epochs, kmode, rmode, order, margin, reheat, eval_every, GSEED, kconst,
                           upd, hist, clipc, tokc, credit, W,
                           np.zeros((ncell, F), np.int64) if xl is None else np.asarray(xl, np.int64),
                           np.array(net.xs2, np.uint64),
                           np.zeros((ncell, F), np.int64) if frz is None else np.asarray(frz, np.int64),
                           np.zeros(ncell, np.int64) if dead is None else np.asarray(dead, np.int64),
                           snap, snapbuf, lut, EVM)
    final = np.concatenate([dly[c, :fan[c]] for c in range(ncell)])
    return dict(hits=int(hits), N=len(X), ok=int(hits) == len(X), epochs=int(ep) + 1, final=final, reheats=int(nre),
                upd=upd, hist=hist[hist >= 0], snaps=[np.concatenate([snapbuf[q, c, :fan[c]] for c in range(ncell)]) for q in range(len(snap_eps))], clip=clipc.copy(), tok_frames=int(tokc[0]), sleep_frames=int(tokc[1]), sleep_eps=int(tokc[2]), dly=dly, fan=fan)


@njit(cache=False)
def _margins_f(X, nin, nsrc, ncell, src, fan, theta, dly, outn, nout, xl, dead, lut):
    t = np.zeros(nsrc + ncell, np.int64); cause = np.zeros(ncell, np.int64)
    a = np.zeros(src.shape[1], np.int64); arr = np.zeros((ncell, src.shape[1]), np.int64)
    xs = np.ones(ncell, np.uint64); xs2 = np.ones(ncell, np.uint64)
    M = np.zeros((X.shape[0], nout), np.int64)
    for i in range(X.shape[0]):
        _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, 0, 0, t, cause, a, arr, xl, xs2, dead, lut)
        for b in range(nout):
            M[i, b] = t[outn[2 * b + 1]] - t[outn[2 * b]]
    return M

def predict_f(net, final, X, xl=None, dead=None, lut=None):
    ncell = net.n_cells; F = max(len(s) for s in net.src)
    src = np.zeros((ncell, F), np.int64); dly = np.zeros((ncell, F), np.int64)
    fan = np.array([len(s) for s in net.src], np.int64); off = 0
    for c in range(ncell):
        src[c, :fan[c]] = net.src[c]; dly[c, :fan[c]] = final[off:off + fan[c]]; off += fan[c]
    xl = np.zeros((ncell, F), np.int64) if xl is None else np.asarray(xl, np.int64)
    M = _margins_f(np.asarray(X, np.int64), net.n_bits_in, net.n_src, ncell, src, fan,
                   np.array(net.theta, np.int64), dly, np.array(net.out_nodes, np.int64), net.n_bits_out, xl,
                   np.zeros(ncell, np.int64) if dead is None else np.asarray(dead, np.int64), lut)
    return M.argmax(1), M
