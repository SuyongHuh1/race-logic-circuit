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
from golden import GoldenNet, k_table, GSEED, N_MIN, N_MAX, T_LATE, G_MAX
N_MIN = int(_os.environ.get('NMIN', N_MIN)); ACCW = int(_os.environ.get('ACCW', 0)); KSUB = int(_os.environ.get('KSUB', 0)); KCAP = int(_os.environ.get('KCAP', 99)); ESC = int(_os.environ.get('ESC', 0)); TOKMODE = int(_os.environ.get('TOKMODE', 0)); TOKK = int(_os.environ.get('TOKK', 2)); TOKA = float(_os.environ.get('TOKA', 0.2)); TOKMIN = int(_os.environ.get('TOKMIN', 0)); EMAB = int(_os.environ.get('EMAB', 0)); EMAS = int(_os.environ.get('EMAS', 2)); TSTALL = int(_os.environ.get('TSTALL', 0)); TBOOST = int(_os.environ.get('TBOOST', 0)); SNAP = int(_os.environ.get('SNAP', 0)); TOKM = int(_os.environ.get('TOKM', 0)); TBG = int(_os.environ.get('TBG', 0)); TBLEN = int(_os.environ.get('TBLEN', 0)); LOCAL = int(_os.environ.get('LOCAL', 0)); CSTRK = int(_os.environ.get('CSTRK', 32)); ROBUST = int(_os.environ.get('ROBUST', 0)); ROBM = int(_os.environ.get('ROBM', 1)); SOFT = int(_os.environ.get('SOFT', 0)); ROT = int(_os.environ.get('ROT', 0)); SLEEP = int(_os.environ.get('SLEEP', 0)); SLP = int(_os.environ.get('SLP', 4)); KS = int(_os.environ.get('KS', 5)); SLEND = int(_os.environ.get('SLEND', 0)); LFREE = int(_os.environ.get('LFREE', 0)); GMODE = int(_os.environ.get('GMODE', 0)); TIE = int(_os.environ.get('TIE', 0)); SQB = int(_os.environ.get('SQB', 0)); SCAP = int(_os.environ.get('SCAP', 0)); CRED = int(_os.environ.get('CRED', 0)); HB = int(_os.environ.get('HB', 0)); HM = int(_os.environ.get('HM', 0))   # TOKMODE: jitter bits from EMA of token-frame rate (1 round, 2 ceil)   # ESC>0: lift the jitter cap after ESC evals without a new best

M32 = np.uint64(0xFFFFFFFF)
NE_T = int(_os.environ.get('NE_T', 0))   # V10 (12-06): raw event input without event fires at NE_T ticks (board encoding); 0 = never (unchanged)
RRES = int(_os.environ.get('RRES', 1))   # V10 (12-06): real-valued-delay limit; RRES>1 scales time by RRES (jitter at 1/RRES tick, step 1 tick). 1 = unchanged


@njit(cache=False)
def _xs(x):
    x = x ^ ((x << np.uint64(13)) & M32)
    x = x ^ (x >> np.uint64(17))
    x = x ^ ((x << np.uint64(5)) & M32)
    return x & M32


@njit(cache=False)
def _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, maskv, rmode, t, cause, a, arr, xl, xs2, ordv):
    for c in range(ncell):
        xs[c] = _xs(xs[c])
        xs2[c] = _xs(xs2[c])
    for q in range(nsrc + ncell):
        t[q] = 1 << 40
    for b in range(nin):
        v = X[i, b]
        if v >= 300000:          # raw two-rail event input (N-MNIST): code = 300000 + tA*256 + tB, 255 = no event
            tA = (v - 300000) // 256; tB = (v - 300000) % 256
            if tA != 255:
                t[2 * b] = tA
            elif NE_T > 0:
                t[2 * b] = NE_T
            if tB != 255:
                t[2 * b + 1] = tB
            elif NE_T > 0:
                t[2 * b + 1] = NE_T
        elif v >= 100000:          # graded input: code = 100000 + g*100 + L, L in 0..15
            g = (v - 100000) // 100; L = (v - 100000) % 100
            t[2 * b] = g * (15 - L); t[2 * b + 1] = g * L
        elif v:
            t[2 * b] = 0; t[2 * b + 1] = T_LATE
        else:
            t[2 * b] = T_LATE; t[2 * b + 1] = 0
    t[2 * nin] = 0
    for c in range(ncell):
        f = fan[c]
        mask = maskv[c]
        for e in range(f):
            if GMODE == 1:
                r = 0
                if mask > 0:
                    gsd = np.sqrt(((mask + 1.0) ** 2 - 1.0) / 12.0)
                    r = max(np.int64(0), np.int64(np.round(np.random.normal(mask / 2.0, gsd))))
            elif rmode == 2:
                hh = (xs[c] * np.uint64(2654435761 + 40503 * e)) & M32
                r = np.int64(hh >> np.uint64(27)) & mask
            elif rmode == 1:
                r = np.int64(xs[c] & np.uint64(31)) & mask
            elif e < 6:
                r = np.int64((xs[c] >> np.uint64(5 * e)) & np.uint64(31)) & mask
            else:
                r = np.int64((xs2[c] >> np.uint64(5 * (e - 6))) & np.uint64(31)) & mask
            if RRES > 1:
                r = r * RRES + (np.int64(np.random.random() * RRES) if mask > 0 else 0)
            a[e] = t[src[c, e]] + dly[c, e] + r + xl[c, e]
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
                if a[e] < bv or (TIE > 0 and a[e] == bv and np.random.random() < 0.5):
                    bv = a[e]; be = e
            used |= (1 << be)
            best_e = be
        cause[c] = best_e
        if ROT > 9 or CRED > 0:
            used2 = 0
            for k2 in range(f):
                bv2 = 1 << 62; be2 = 0
                for e in range(f):
                    if (used2 >> e) & 1:
                        continue
                    if a[e] < bv2:
                        bv2 = a[e]; be2 = e
                used2 |= (1 << be2); ordv[c, k2] = be2
        t[nsrc + c] = a[best_e]


@njit(cache=False)
def _train(X, Y, nin, nout, nsrc, ncell, src, fan, theta, dly, xs, outn, ks, epochs,
           kmode, rmode, order, margin, reheat, eval_every, gseed, kconst, upd, hist, clipc, tokc, credit, W, xl, xs2, evm, kh, th, snaps, snapev, usnaps, lastsg, altc, samec, altl, samel, strk, ev8, ncons, kcs, ordv, rot, frz):
    N = X.shape[0]
    if GMODE > 0 or TIE > 0 or CRED > 0 or HM > 0 or RRES > 1:
        np.random.seed(1)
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
    maskv = np.zeros(ncell, np.int64); zmask = np.zeros(ncell, np.int64); yl = np.zeros(nout, np.int64); smask = np.zeros(ncell, np.int64)
    petok = 0; sptr = 0; slf = 0
    sx = np.uint64(gseed) ^ np.uint64(0x5bd1e995)
    ema = 1.0; emai = np.int64(1) << EMAB
    tmin = N + 1; tsince = 0; boost = False; ptok = True; curS = TSTALL; blen = 0
    hacc = np.zeros(dly.shape, np.int64)
    for ep in range(epochs):
        if HM == 2 and ep > 0:                    # periodic transfer (Tiki-Taka-like): move whole steps from the hidden counter
            HT = 1 << HB
            for c2 in range(ncell):
                for e2 in range(fan[c2]):
                    kq = hacc[c2, e2] // HT if hacc[c2, e2] >= 0 else -((-hacc[c2, e2]) // HT)
                    if kq != 0:
                        if frz[c2, e2] == 0:
                            dly[c2, e2] = min(max(dly[c2, e2] - kq, N_MIN), N_MAX)
                        hacc[c2, e2] -= kq * HT
        gx = _xs(gx)
        st = np.int64(gx & np.uint64(N - 1))
        if N > 1:
            sd = 2 * np.int64((gx >> np.uint64(8)) & np.uint64(N // 2 - 1)) + 1
        else:
            sd = 1
        if TOKMODE > 0:
            if TOKMODE == 1:
                k = np.int64(TOKK * ema + 0.5)
            elif TOKMODE == 4:
                k = np.int64(TOKK)
            elif TOKMODE == 3:
                if emai <= 0:
                    k = np.int64(0)
                else:
                    jj2 = 0; e2 = emai
                    while e2 < (np.int64(1) << EMAB):
                        e2 = e2 << 1; jj2 += 1
                    k = np.int64(TOKK - jj2)
                    if k < 0:
                        k = np.int64(0)
            else:
                if EMAB > 0:
                    k = np.int64(-((-TOKK * emai) >> EMAB))
                else:
                    k = np.int64(np.ceil(TOKK * ema - 1e-9))
            if k > TOKK:
                k = TOKK
            if k > 0 and k < TOKMIN:
                k = TOKMIN
            if boost and ptok and (TBG == 0 or emai >= ((np.int64(TBG) << EMAB) >> 4)):
                k = TOKK + TBOOST
                tokc[1] += 1
                blen += 1
                if TBLEN > 0 and blen >= TBLEN:
                    boost = False; tsince = 0; blen = 0; curS = curS * 2
        elif kmode == 0:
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
        for c in range(ncell):
            if LOCAL > 0 and k > 0:
                dd = 0
                sh2 = 2 if LOCAL == 1 else 1
                while N * (np.int64(1) << (sh2 * (dd + 1))) <= N + ncons[c]:
                    dd += 1
                kc = k - dd
                if kc < TOKMIN:
                    kc = TOKMIN
                if kc > k:
                    kc = k
                maskv[c] = (1 << kc) - 1
                kcs[ep] += kc
            else:
                maskv[c] = mask
                kcs[ep] += k
        etok = 0; ntok = 0; rtok = 0
        sleeping = SLEEP > 0 and SLEEP < 3 and ep % SLP == SLP - 1 and (SLEND == 0 or ep < epochs - SLEND)
        nsf = 0
        if SLEEP == 3 and (SLEND == 0 or ep < epochs - SLEND):
            nsf = petok
            if SQB > 0:
                nsf = (nsf >> SQB) << SQB
            if SCAP > 0 and nsf > (1 << SCAP) - 1:
                nsf = (1 << SCAP) - 1
            if nsf > 0:
                tokc[2] += 1
                for c in range(ncell):
                    smask[c] = (1 << KS) - 1
        if sleeping:
            tokc[2] += 1
            for c in range(ncell):
                smask[c] = (1 << KS) - 1
        for j in range(N + nsf):
            if j >= N:
                i = sptr; sptr = (sptr + 1) % N; slf += 1
                if LFREE > 0:
                    _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, zmask, rmode, t, cause, a, arr, xl, xs2, ordv)
                    for b in range(nout):
                        yl[b] = 1 if t[outn[2 * b]] < t[outn[2 * b + 1]] else 0
                else:
                    for b in range(nout):
                        yl[b] = Y[i, b]
                _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, smask, rmode, t, cause, a, arr, xl, xs2, ordv)
            else:
                i = (st + sd * j) % N if order == 0 else j
                for b in range(nout):
                    yl[b] = Y[i, b]
            if j >= N:
                pass
            elif sleeping:
                if SLEEP == 2:
                    _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, zmask, rmode, t, cause, a, arr, xl, xs2, ordv)
                    okc = True
                    for b in range(nout):
                        n1 = outn[2 * b]; n0 = outn[2 * b + 1]
                        if Y[i, b]:
                            rr0 = n1; ww0 = n0
                        else:
                            rr0 = n0; ww0 = n1
                        if t[ww0] - t[rr0] < evm:
                            okc = False
                    if not okc:
                        continue
                _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, smask, rmode, t, cause, a, arr, xl, xs2, ordv)
            else:
                _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, maskv, rmode, t, cause, a, arr, xl, xs2, ordv)
            any_tok = False; any_ntok = False; any_rtok = False
            for q in range(nsrc + ncell):
                g[q] = 0
            for b in range(nout):
                n1 = outn[2 * b]; n0 = outn[2 * b + 1]
                if yl[b]:
                    r = n1; w = n0
                else:
                    r = n0; w = n1
                if TOKM > 0 and t[w] - t[r] < TOKM:
                    any_ntok = True
                if ROBUST > 0 and t[w] - t[r] < ROBM * margin - (mask + 1):
                    any_rtok = True
                sft = False
                if SOFT > 0 and t[w] - t[r] >= margin:
                    qq = (t[w] - t[r] - margin) // margin
                    if qq < 15:
                        sx = _xs(sx)
                        if np.int64(sx & np.uint64(65535)) < (np.int64(65536) >> (qq + 1)):
                            sft = True
                if t[w] - t[r] < margin or sft:
                    g[r] += 1; g[w] -= 1; any_tok = True
                    if ACCW > 0:
                        lim = 1 << (ACCW - 1)
                        g[r] = min(max(g[r], -lim), lim - 1); g[w] = min(max(g[w], -lim), lim - 1)
            if any_tok and j < N:
                etok += 1
            if any_tok or any_ntok:
                ntok += 1
            if any_rtok:
                rtok += 1
            if any_tok:
                tokc[0] += 1
                for c in range(ncell - 1, -1, -1):
                    gv = g[nsrc + c]
                    gc = min(max(gv, -G_MAX), G_MAX)
                    if gc == 0:
                        continue
                    jj = cause[c]
                    if ROT > 0 and rot[c] > 0:
                        rk = (theta[c] - 1 + rot[c]) % fan[c]; used3 = 0; be3 = 0
                        for k3 in range(rk + 1):
                            bv3 = 1 << 62; be3 = 0
                            for e3 in range(fan[c]):
                                if (used3 >> e3) & 1:
                                    continue
                                if arr[c, e3] < bv3:
                                    bv3 = arr[c, e3]; be3 = e3
                            used3 |= (1 << be3)
                        jj = be3
                    upd[c] += 1
                    ncons[c] += 1
                    if lastsg[c] != 0:
                        if (gc > 0) != (lastsg[c] > 0):
                            altc[c] += 1
                            strk[c] += 1
                            if CSTRK > 0 and strk[c] % CSTRK == 0:
                                ncons[c] = 0
                            if ROT > 0 and strk[c] % CSTRK == 0:
                                rot[c] += 1
                            if strk[c] == 8:
                                ev8[c] += 1
                            if strk[c] == 32:
                                ev8[c] += 1000
                            if ep >= epochs // 2:
                                altl[c] += 1
                        else:
                            samec[c] += 1
                            strk[c] = 0
                            rot[c] = 0
                            if ep >= epochs // 2:
                                samel[c] += 1
                    lastsg[c] = 1 if gc > 0 else -1
                    if credit == 0 and CRED > 0:
                        for kq in range(theta[c]):
                            eq = ordv[c, kq]
                            if CRED == 4 and np.random.random() * theta[c] >= 1.0:
                                continue
                            if CRED == 5 and kq != theta[c] - 1:
                                continue
                            nvq = dly[c, eq] - gc
                            if frz[c, eq] == 0:
                                dly[c, eq] = min(max(nvq, N_MIN), N_MAX)
                            g[src[c, eq]] += gc
                            if ACCW > 0:
                                limq = 1 << (ACCW - 1)
                                g[src[c, eq]] = min(max(g[src[c, eq]], -limq), limq - 1)
                    elif credit == 0:
                        stp = gc
                        if HM == 1:                    # mixed-precision threshold: hidden counter, pulse when it crosses 2^HB
                            hacc[c, jj] += gc; stp = 0
                            if hacc[c, jj] >= (1 << HB):
                                stp = 1; hacc[c, jj] -= (1 << HB)
                            elif hacc[c, jj] <= -(1 << HB):
                                stp = -1; hacc[c, jj] += (1 << HB)
                        elif HM == 2:
                            hacc[c, jj] += gc; stp = 0
                        elif HM == 3:                  # stochastic rounding, no hidden state
                            if np.random.random() * (1 << HB) >= 1.0:
                                stp = 0
                        nv = dly[c, jj] - stp * RRES
                        if nv < N_MIN * RRES:
                            clipc[0] += 1
                        if nv > N_MAX * RRES:
                            clipc[1] += 1
                        if frz[c, jj] == 0:
                            dly[c, jj] = min(max(nv, N_MIN * RRES), N_MAX * RRES)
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
        if TOKM > 0:
            etok = ntok
        if ROBUST > 0:
            etok = rtok
        kh[ep] = k; th[ep] = etok
        if snapev > 0 and ep % snapev == 0:
            snaps[ep // snapev] = dly
            usnaps[ep // snapev] = upd
        petok = etok
        ptok = etok > 0
        if TSTALL > 0:
            if etok < tmin:
                tmin = etok; tsince = 0; boost = False
            else:
                tsince += 1
                if tsince >= curS:
                    boost = True
        if EMAB > 0:
            ri = (np.int64(etok) << EMAB) // N
            emai = emai + ((ri - emai) >> EMAS) if ri >= emai else emai - ((emai - ri + (np.int64(1) << EMAS) - 1) >> EMAS)
        ema = (1.0 - TOKA) * ema + TOKA * etok / N
        kpos += 1
        if kpos >= epochs:
            kpos = epochs - 1
        if ep % eval_every == 0 or ep == epochs - 1:
            hits = 0
            for i in range(N):
                _forward(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, zmask, rmode, t, cause, a, arr, xl, xs2, ordv)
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
    tokc[3] = slf
    return hits, ep_done, nreheat


def train_fast(net, X, Y, epochs=1500, kmode=0, rmode=0, order=None, margin=6, reheat=0, eval_every=5, kconst=0, credit=0, W=0, xl=None, frz=None, dly0=None):
    if order is None: order = int(_os.environ.get('ORDER', 0)) if '_os' in globals() else int(__import__('os').environ.get('ORDER', 0))   # v3/S5 default override
    X = np.asarray(X, np.int64); Y = np.asarray(Y, np.int64)
    if _os.environ.get('ORDPAD') == '1':   # S8 (2026-12-24): RTL stride order (st + sd*j) & (N-1); ROM padded cyclically to the next power of two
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
    if RRES > 1:   # V10: fine time units; caller passes graded inputs with g*RRES, final delays come back in fine units
        assert credit == 0 and CRED == 0 and HM == 0 and xl is None and int(np.max(X)) >= 100000
        dly = dly * RRES; margin = margin * RRES
    xs = np.array(net.xs, np.uint64)
    ks = np.maximum(np.array(k_table(epochs), np.int64) - KSUB, 0)   # cap applied inside _train (ESC can lift it)
    upd = np.zeros(ncell, np.int64); hist = np.full(epochs // eval_every + 2, -1, np.int64)
    clipc = np.zeros(2, np.int64); tokc = np.zeros(4, np.int64)
    kh = np.zeros(epochs, np.int64); th = np.zeros(epochs, np.int64)
    snaps = np.zeros((epochs // SNAP + 1 if SNAP > 0 else 1, ncell, F), np.int64)
    altl = np.zeros(ncell, np.int64); samel = np.zeros(ncell, np.int64); strk = np.zeros(ncell, np.int64); ev8 = np.zeros(ncell, np.int64); ncons = np.zeros(ncell, np.int64); kcs = np.zeros(epochs, np.int64); ordv = np.zeros((ncell, F), np.int64); rot = np.zeros(ncell, np.int64)
    lastsg = np.zeros(ncell, np.int64); altc = np.zeros(ncell, np.int64); samec = np.zeros(ncell, np.int64)
    usnaps = np.zeros((epochs // SNAP + 1 if SNAP > 0 else 1, ncell), np.int64)
    hits, ep, nre = _train(X, Y, net.n_bits_in, net.n_bits_out, net.n_src, ncell, src, fan,
                           np.array(net.theta, np.int64), dly, xs, np.array(net.out_nodes, np.int64),
                           ks, epochs, kmode, rmode, order, margin, reheat, eval_every, GSEED, kconst,
                           upd, hist, clipc, tokc, credit, W,
                           np.zeros((ncell, F), np.int64) if xl is None else np.asarray(xl, np.int64),
                           np.array(net.xs2, np.uint64), EVM * RRES, kh, th, snaps, SNAP, usnaps, lastsg, altc, samec, altl, samel, strk, ev8, ncons, kcs, ordv, rot, np.zeros((ncell, F), np.int64) if frz is None else np.asarray(frz, np.int64))
    final = np.concatenate([dly[c, :fan[c]] for c in range(ncell)])
    return dict(hits=int(hits), N=len(X), ok=int(hits) == len(X), epochs=int(ep) + 1, final=final, reheats=int(nre),
                upd=upd, hist=hist[hist >= 0], clip=clipc.copy(), tok_frames=int(tokc[0]), boost_eps=int(tokc[1]), sleep_eps=int(tokc[2]), sleep_frames=int(tokc[3]), kh=kh, kcs=kcs, th=th, snaps=snaps, usnaps=usnaps, altc=altc, samec=samec, altl=altl, samel=samel, ev8=ev8, dly=dly, fan=fan)
