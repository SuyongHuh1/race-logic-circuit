"""S2 (v3): hardware-approximation variants on top of fasthw (same rule, order, eval, EVM).
nmode 0 = slot jitter from per-cell xorshift slices (= fasthw when R=1)
      1 = rounded Gaussian per edge, sigma schedule 8 -> 1 ticks (float model's schedule)
      2 = rounded Gaussian shared per receiving cell (neuron-shared phase)
      3 = B3 stochastic ticks per edge: arrival = d + NegBin(d, p), 1-p: 0.9 -> 0.025, train margin (tw-tr)*p < M
R     = time resolution multiplier (R=16 ~ continuous-time limit: delays/latencies/margins/steps scaled by R,
        noise drawn at 1/R tick resolution; ties become rare). Delay range and step size unchanged in tick units."""
import numpy as np, os as _os
from numba import njit
from golden import k_table, GSEED, N_MIN, N_MAX, T_LATE, G_MAX
EVM = int(_os.environ.get('EVM', '0'))
TOKMODE = int(_os.environ.get('TOKMODE', 0)); TOKK = int(_os.environ.get('TOKK', 3)); TOKA = float(_os.environ.get('TOKA', 0.2)); TOKMIN = int(_os.environ.get('TOKMIN', 2))
EMAB = int(_os.environ.get('EMAB', 0)); EMAS = int(_os.environ.get('EMAS', 2)); CELLTOK = int(_os.environ.get('CELLTOK', 0)); ESC = int(_os.environ.get('ESC', 0)); TSTALL = int(_os.environ.get('TSTALL', 0)); TRUP = int(_os.environ.get('TRUP', 0)); TBOOST = int(_os.environ.get('TBOOST', 0)); TOKMX = int(_os.environ.get('TOKMX', 0)); TBLEN = int(_os.environ.get('TBLEN', 0)); USNAP = int(_os.environ.get('USNAP', 0)); LOCAL = int(_os.environ.get('LOCAL', 0)); CSTRK = int(_os.environ.get('CSTRK', 32)); ROBUST = int(_os.environ.get('ROBUST', 0)); ROBM = int(_os.environ.get('ROBM', 1)); SOFT = int(_os.environ.get('SOFT', 0)); ROT = int(_os.environ.get('ROT', 0)); SLEEP = int(_os.environ.get('SLEEP', 0)); SLP = int(_os.environ.get('SLP', 4)); KS = int(_os.environ.get('KS', 5)); SLEND = int(_os.environ.get('SLEND', 0)); LFREE = int(_os.environ.get('LFREE', 0)); GMODE = int(_os.environ.get('GMODE', 0)); TIE = int(_os.environ.get('TIE', 0)); SQB = int(_os.environ.get('SQB', 0)); SCAP = int(_os.environ.get('SCAP', 0)); CRED = int(_os.environ.get('CRED', 0))   # EMAB>0: integer EMA with EMAB bits, alpha = 2^-EMAS
M32 = np.uint64(0xFFFFFFFF)

@njit(cache=False)
def _xs(x):
    x = x ^ ((x << np.uint64(13)) & M32); x = x ^ (x >> np.uint64(17)); x = x ^ ((x << np.uint64(5)) & M32)
    return x & M32

@njit(cache=False)
def _fwd(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, xs2, maskv, nmode, R, sig, p, t, cause, a, tl, rmode, ordv):
    for c in range(ncell):
        xs[c] = _xs(xs[c]); xs2[c] = _xs(xs2[c])
    for q in range(nsrc + ncell):
        t[q] = 1 << 50
    for b in range(nin):
        if X[i, b]:
            t[2 * b] = 0; t[2 * b + 1] = tl * R
        else:
            t[2 * b] = tl * R; t[2 * b + 1] = 0
    t[2 * nin] = 0
    for c in range(ncell):
        mask = maskv[c]
        f = fan[c]
        shared = 0
        if nmode == 2 and sig > 0:
            shared = np.int64(np.round(np.random.normal(0.0, sig) * R))
        if nmode == 3 and rmode == 1 and p < 1.0:
            shared = -1
        gsh = np.int64(0)
        if GMODE == 2 and mask > 0:
            gsd = np.sqrt(((mask + 1.0) ** 2 - 1.0) / 12.0)
            gsh = max(np.int64(0), np.int64(np.round((np.random.normal(mask / 2.0, gsd)) * R)))
        for e in range(f):
            r = 0
            if GMODE == 1 and nmode == 0:
                if mask > 0:
                    gsd = np.sqrt(((mask + 1.0) ** 2 - 1.0) / 12.0)
                    r = max(np.int64(0), np.int64(np.round(np.random.normal(mask / 2.0, gsd) * R)))
            elif GMODE == 2 and nmode == 0:
                r = gsh
            elif nmode == 0:
                if rmode == 2:
                    r = np.int64(np.floor(np.random.random() * (mask + 1) * R)) if mask > 0 else 0
                elif R == 1 and rmode == 1:
                    r = np.int64(xs[c] & np.uint64(31)) & mask
                elif R == 1:
                    if e < 6:
                        r = np.int64((xs[c] >> np.uint64(5 * e)) & np.uint64(31)) & mask
                    else:
                        r = np.int64((xs2[c] >> np.uint64(5 * (e - 6))) & np.uint64(31)) & mask
                elif mask > 0:
                    if rmode == 1:
                        if e == 0:
                            shared = np.int64(np.floor(np.random.random() * (mask + 1) * R))
                        r = shared
                    else:
                        r = np.int64(np.floor(np.random.random() * (mask + 1) * R))
            elif nmode == 1:
                if sig > 0:
                    r = np.int64(np.round(np.random.normal(0.0, sig) * R))
            elif nmode == 2:
                r = shared
            else:
                if p < 1.0:
                    dd = dly[c, e] // R
                    r = np.int64(np.random.negative_binomial(dd, p)) * R
            a[e] = t[src[c, e]] + dly[c, e] + r
        th = theta[c]; used = 0; best_e = 0
        for k in range(th):
            bv = 1 << 62; be = -1
            for e in range(f):
                if (used >> e) & 1:
                    continue
                if a[e] < bv or (TIE > 0 and a[e] == bv and np.random.random() < 0.5):
                    bv = a[e]; be = e
            used |= (1 << be); best_e = be
        cause[c] = best_e; t[nsrc + c] = a[best_e]
        if ROT > 0 or CRED > 0:
            used2 = 0
            for k2 in range(f):
                bv2 = 1 << 62; be2 = 0
                for e in range(f):
                    if (used2 >> e) & 1:
                        continue
                    if a[e] < bv2:
                        bv2 = a[e]; be2 = e
                used2 |= (1 << be2); ordv[c, k2] = be2

@njit(cache=False)
def _train(X, Y, nin, nout, nsrc, ncell, src, fan, theta, dly, xs, xs2, outn, ks, sigs, ps, epochs, nmode, R, margin, evm, eval_every, gseed, nseed, tl, nmin, nmax, gmax, rmode, order, accw, kshift, kcap, uh, kh, lastsg, altc, samec, altl, samel, strk, ev8, ncons, ordv, rot):
    np.random.seed(nseed)
    maskv = np.zeros(ncell, np.int64); zmask = np.zeros(ncell, np.int64); yl = np.zeros(nout, np.int64); emac = np.ones(ncell); ctok = np.zeros(ncell, np.int64); best = -1; since = 0; escd = False
    N = X.shape[0]
    t = np.zeros(nsrc + ncell, np.int64); cause = np.zeros(ncell, np.int64); a = np.zeros(src.shape[1], np.int64)
    g = np.zeros(nsrc + ncell, np.int64); gx = np.uint64(gseed); hits = 0; ep_done = epochs - 1
    perm = np.arange(N)
    ema = 1.0; emai = np.int64(1) << EMAB; nsh = 0
    tmin = N + 1; tsince = 0; boost = False; ptok = True; curS = TSTALL; blen = 0
    sx = np.uint64(gseed) ^ np.uint64(0x5bd1e995)
    smask = np.zeros(ncell, np.int64); nsl = 0; petok = 0; sptr = 0; slf = 0
    while (np.int64(1) << nsh) < N:
        nsh += 1
    kk = TOKK - kshift; kmin = TOKMIN - kshift
    if kmin < 1:
        kmin = 1
    for ep in range(epochs):
        gx = _xs(gx)
        st = np.int64(gx & np.uint64(N - 1))
        sd = 2 * np.int64((gx >> np.uint64(8)) & np.uint64(N // 2 - 1)) + 1 if N > 1 else 1
        k = ks[ep]
        if not escd and k > kcap:
            k = kcap
        if TOKMODE > 0:
            if TOKMODE == 4:
                k = np.int64(kk)
            elif TOKMODE == 3:
                if emai <= 0:
                    k = np.int64(0)
                else:
                    jj2 = 0; e2 = emai
                    while e2 < (np.int64(1) << EMAB):
                        e2 = e2 << 1; jj2 += 1
                    k = np.int64(kk - jj2)
                    if k < 0:
                        k = np.int64(0)
            elif EMAB > 0:
                k = np.int64(-((-kk * emai) >> EMAB))   # ceil(kk * emai / 2^EMAB)
                if TRUP > 0:
                    k = np.int64(((kk * emai) >> EMAB) + 1) if emai > 0 else np.int64(0)
            else:
                k = np.int64(np.ceil(kk * ema - 1e-9))
            if k > kk:
                k = kk
            if k > 0 and k < kmin:
                k = kmin
            if boost and ptok:
                k = kk + TBOOST
                blen += 1
                if TBLEN > 0 and blen >= TBLEN:
                    boost = False; tsince = 0; blen = 0; curS = curS * 2
        for c in range(ncell):
            if LOCAL > 0 and k > 0:
                dd = 0
                sh2 = 2 if LOCAL == 1 else 1
                while N * (np.int64(1) << (sh2 * (dd + 1))) <= N + ncons[c]:
                    dd += 1
                kc = k - dd
                if kc < kmin:
                    kc = kmin
                if kc > k:
                    kc = k
                maskv[c] = (1 << kc) - 1
            else:
                maskv[c] = (1 << k) - 1
        if CELLTOK > 0:
            for c in range(ncell):
                kc = np.int64(np.ceil(kk * emac[c] - 1e-9))
                if kc > kk:
                    kc = kk
                if kc > 0 and kc < kmin:
                    kc = kmin
                maskv[c] = (1 << kc) - 1
                ctok[c] = 0
        mask = (1 << k) - 1; sg = sigs[ep]; pp = ps[ep]
        etok = 0; ntok = 0; rtok = 0
        if order == 2:
            perm = np.random.permutation(N)
        sleeping = SLEEP > 0 and SLEEP < 3 and ep % SLP == SLP - 1 and (SLEND == 0 or ep < epochs - SLEND)
        nsf = 0
        if SLEEP == 3 and (SLEND == 0 or ep < epochs - SLEND):
            nsf = petok
            if SQB > 0:
                nsf = (nsf >> SQB) << SQB
            if SCAP > 0 and nsf > (1 << SCAP) - 1:
                nsf = (1 << SCAP) - 1
            if nsf > 0:
                nsl += 1
                ksb = KS - kshift
                if ksb < 0:
                    ksb = 0
                for c in range(ncell):
                    smask[c] = (1 << ksb) - 1
        if sleeping:
            nsl += 1
            ksb = KS - kshift
            if ksb < 0:
                ksb = 0
            for c in range(ncell):
                smask[c] = (1 << ksb) - 1
        for j in range(N + nsf):
            if j >= N:
                i = sptr; sptr = (sptr + 1) % N; slf += 1
                if LFREE > 0:
                    _fwd(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, xs2, zmask, 0 if nmode == 0 else 1, R, 0.0, 1.0, t, cause, a, tl, rmode, ordv)
                    for b in range(nout):
                        yl[b] = 1 if t[outn[2 * b]] < t[outn[2 * b + 1]] else 0
                else:
                    for b in range(nout):
                        yl[b] = Y[i, b]
                _fwd(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, xs2, smask, nmode, R, sg, pp, t, cause, a, tl, rmode, ordv)
            else:
                i = (st + sd * j) % N if order == 0 else (perm[j] if order == 2 else j)
                for b in range(nout):
                    yl[b] = Y[i, b]
            if j >= N:
                pass
            elif sleeping:
                if SLEEP == 2:
                    _fwd(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, xs2, zmask, nmode, R, sg, pp, t, cause, a, tl, rmode, ordv)
                    okc = True
                    for b in range(nout):
                        n1 = outn[2 * b]; n0 = outn[2 * b + 1]
                        if Y[i, b]:
                            rr0 = n1; ww0 = n0
                        else:
                            rr0 = n0; ww0 = n1
                        if t[ww0] - t[rr0] < evm * R:
                            okc = False
                    if not okc:
                        continue
                _fwd(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, xs2, smask, nmode, R, sg, pp, t, cause, a, tl, rmode, ordv)
            else:
                _fwd(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, xs2, maskv, nmode, R, sg, pp, t, cause, a, tl, rmode, ordv)
            any_tok = False; any_ntok = False; any_rtok = False
            for q in range(nsrc + ncell):
                g[q] = 0
            for b in range(nout):
                n1 = outn[2 * b]; n0 = outn[2 * b + 1]
                if yl[b]:
                    r = n1; w = n0
                else:
                    r = n0; w = n1
                gap = t[w] - t[r]
                if TOKMX > 0 and gap < TOKMX * margin * R:
                    any_ntok = True
                if ROBUST > 0 and gap < ROBM * margin * R - (mask + 1) * R:
                    any_rtok = True
                if nmode == 3:
                    bad = gap * pp < margin * R
                else:
                    bad = gap < margin * R
                if SOFT > 0 and not bad:
                    qq = (gap - margin * R) // (margin * R)
                    if qq < 15:
                        sx = _xs(sx)
                        if np.int64(sx & np.uint64(65535)) < (np.int64(65536) >> (qq + 1)):
                            bad = True
                if bad:
                    g[r] += 1; g[w] -= 1; any_tok = True
                    if accw > 0:
                        lim = 1 << (accw - 1)
                        g[r] = min(max(g[r], -lim), lim - 1); g[w] = min(max(g[w], -lim), lim - 1)
            if any_tok and j < N:
                etok += 1
            if any_tok or any_ntok:
                ntok += 1
            if any_rtok:
                rtok += 1
            if any_tok:
                for c in range(ncell - 1, -1, -1):
                    gc = min(max(g[nsrc + c], -gmax), gmax)
                    if gc == 0:
                        continue
                    ctok[c] += 1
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
                    if CRED > 0:
                        for kq in range(theta[c]):
                            eq = ordv[c, kq]
                            if CRED == 4 and np.random.random() * theta[c] >= 1.0:
                                continue
                            if CRED == 5 and kq != theta[c] - 1:
                                continue
                            nvq = dly[c, eq] - gc * R
                            dly[c, eq] = min(max(nvq, nmin * R), nmax * R)
                            g[src[c, eq]] += gc
                            if accw > 0:
                                limq = 1 << (accw - 1)
                                g[src[c, eq]] = min(max(g[src[c, eq]], -limq), limq - 1)
                        continue
                    jj = cause[c]
                    if ROT > 0 and rot[c] > 0:
                        jj = ordv[c, (theta[c] - 1 + rot[c]) % fan[c]]
                    nv = dly[c, jj] - gc * R
                    dly[c, jj] = min(max(nv, nmin * R), nmax * R)
                    g[src[c, jj]] += gc
                    if accw > 0:
                        lim = 1 << (accw - 1)
                        g[src[c, jj]] = min(max(g[src[c, jj]], -lim), lim - 1)
        if TOKMX > 0:
            etok = ntok
        if ROBUST > 0:
            etok = rtok
        kh[ep] = k
        if USNAP > 0 and ep % USNAP == 0:
            uh[ep // USNAP] = ctok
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
            ri = (np.int64(etok) << EMAB) >> nsh
            emai = emai + ((ri - emai) >> EMAS) if ri >= emai else emai - ((emai - ri + (np.int64(1) << EMAS) - 1) >> EMAS)
        else:
            ema = (1.0 - TOKA) * ema + TOKA * etok / N
        if CELLTOK > 0:
            for c in range(ncell):
                emac[c] = (1.0 - TOKA) * emac[c] + TOKA * ctok[c] / N
        if ep % eval_every == 0 or ep == epochs - 1:
            hits = 0
            for i in range(N):
                _fwd(X, i, nin, nsrc, ncell, src, fan, theta, dly, xs, xs2, zmask, 0 if nmode == 0 else 1, R, 0.0, 1.0, t, cause, a, tl, rmode, ordv)
                ok = True
                for b in range(nout):
                    n1 = outn[2 * b]; n0 = outn[2 * b + 1]
                    if Y[i, b]:
                        r = n1; w = n0
                    else:
                        r = n0; w = n1
                    if (evm == 0 and not (t[r] < t[w])) or (evm > 0 and t[w] - t[r] < evm * R):
                        ok = False
                if ok:
                    hits += 1
            if hits == N:
                ep_done = ep
                break
            if hits > best:
                best = hits; since = 0
            else:
                since += 1
                if ESC > 0 and since >= ESC:
                    escd = True
    kh[0] = nsl
    if epochs > 1:
        kh[1] = slf
    return hits, ep_done

def train_s2(net, X, Y, epochs, nmode=0, R=1, margin=6, eval_every=5, nseed=0, Q=1, nmax=None, rmode=0, order=0, accw=0, kcap=99):
    """Q = coarser time unit (1 unit = Q ticks): latencies, delay range, init, margins and jitter bits all divided by Q."""
    X = np.asarray(X, np.int64); Y = np.asarray(Y, np.int64)
    if __import__('os').environ.get('ORDPAD') == '1':   # S8: RTL stride order, ROM padded to a power of two
        order = 0; n0 = len(X); n2 = 1 << max(0, int(n0 - 1).bit_length())
        if n2 != n0: rep = np.arange(n2) % n0; X = X[rep]; Y = Y[rep]
    ncell = net.n_cells; F = max(len(s) for s in net.src)
    nmx = N_MAX if nmax is None else nmax
    lo, hi = max(1, int(round(N_MIN / Q))), int(nmx // Q)
    src = np.zeros((ncell, F), np.int64); dly = np.zeros((ncell, F), np.int64)
    fan = np.array([len(s) for s in net.src], np.int64)
    for c in range(ncell):
        src[c, :fan[c]] = net.src[c]
        dly[c, :fan[c]] = np.clip(np.round(np.asarray(net.dly[c]) / Q), lo, hi).astype(np.int64) * R
    sh = int(round(np.log2(Q)))
    ks = np.maximum(np.array(k_table(epochs), np.int64) - sh, 0)   # kcap applied in _train (ESC can lift it)
    f = np.arange(epochs) / max(1, epochs - 1)
    s0, s1 = float(_os.environ.get('SIG0', 8.0)), float(_os.environ.get('SIG1', 1.0))
    sigs = s0 * (s1 / s0) ** f / Q
    ps = 1.0 - 0.9 * (0.025 / 0.9) ** f
    mg = int(np.ceil(margin / Q)); ev = int(np.ceil(EVM / Q)) if EVM > 0 else 0
    altl = np.zeros(ncell, np.int64); samel = np.zeros(ncell, np.int64); strk = np.zeros(ncell, np.int64); ev8 = np.zeros(ncell, np.int64); ncons = np.zeros(ncell, np.int64); ordv = np.zeros((ncell, F), np.int64); rot = np.zeros(ncell, np.int64)
    lastsg = np.zeros(ncell, np.int64); altc = np.zeros(ncell, np.int64); samec = np.zeros(ncell, np.int64)
    uh = np.zeros((epochs // USNAP + 1 if USNAP > 0 else 1, ncell), np.int64); kh = np.zeros(epochs, np.int64)
    hits, ep = _train(X, Y, net.n_bits_in, net.n_bits_out, net.n_src, ncell, src, fan, np.array(net.theta, np.int64), dly,
                      np.array(net.xs, np.uint64), np.array(net.xs2, np.uint64), np.array(net.out_nodes, np.int64),
                      ks, sigs, ps, epochs, nmode, R, mg, ev, eval_every, GSEED, nseed, int(T_LATE // Q), lo, hi, G_MAX, rmode, order, accw, sh, kcap, uh, kh, lastsg, altc, samec, altl, samel, strk, ev8, ncons, ordv, rot)
    return dict(hits=int(hits), N=len(X), ok=int(hits) == len(X), epochs=int(ep) + 1, uh=uh, kh=kh, altc=altc, samec=samec, altl=altl, samel=samel, ev8=ev8)
