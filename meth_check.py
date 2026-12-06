"""Methodology check: does 'stop at the first eval that reads 100% (margin 0)' select states whose
worst pattern margin is near zero, so physical timing noise later flips them? Compare with a
margin-qualified stop rule. Measured tap tables (dl_taps.npy), per-frame Gaussian timing noise per edge."""
import numpy as np, json, sys
from golden import k_table, GSEED, xorshift32 as xs32
from gen_phys import build, gen
A = np.load('dl_taps.npy') * 1000.0        # ps, [line, tap]
def run(name, l1, l2, seed, seed_in, sigma, rule, mq=1800, epochs=1500, late=20000, margin=1800, reps=200):
    net, X, Y = build(name, l1, l2, seed); _, m = gen(name, l1, l2, seed, epochs)
    nin, nsrc, nc = net.n_bits_in, net.n_src, net.n_cells; N = len(X); ks = k_table(epochs)
    fan = m['fan']; off = np.concatenate([[0], np.cumsum(fan)]).astype(int); E = off[-1]
    rl = np.random.default_rng(900 + seed); lut = np.array([A[rl.integers(8)] for _ in range(E)])
    d = np.array(m['d0']); xs = [(seed_in ^ x) & 0xffffffff for x in net.xs]; ON = net.out_nodes
    rn = np.random.default_rng(12345 + seed_in); gx = GSEED
    def fwd(i, mask, noise=True):
        for c in range(nc): xs[c] = xs32(xs[c])
        t = np.zeros(nsrc + nc)
        for b in range(nin): t[2*b], t[2*b+1] = (0, late) if X[i][b] else (late, 0)
        cause = np.zeros(nc, int)
        for c in range(nc):
            k = np.arange(off[c], off[c+1]); r = np.array([(xs[c] >> (5*e)) & mask for e in range(fan[c])])
            a = t[net.src[c]] + lut[k, np.minimum(d[k] + r, 63)] + (rn.normal(0, sigma, len(k)) if sigma > 0 and noise else 0)
            o = np.argsort(a, kind='stable'); j = o[net.theta[c] - 1]; cause[c] = j; t[nsrc + c] = a[j]
        return t, cause
    def margins():   # t_wrong - t_right per pattern (noise-free) and the noisy correctness
        M = []
        for i in range(N):
            t, _ = fwd(i, 0, noise=False)
            M.append(min((t[ON[2*b+1]] - t[ON[2*b]]) if Y[i][b] else (t[ON[2*b]] - t[ON[2*b+1]]) for b in range(len(Y[0]))))
        return np.array(M)
    stop = None
    for ep in range(epochs):
        gx = xs32(gx); st = gx & (N - 1); sd = 2 * ((gx >> 8) & (N // 2 - 1)) + 1; mask = (1 << ks[ep]) - 1
        for jj in range(N):
            i = (st + sd * jj) % N; t, cause = fwd(i, mask)
            g = np.zeros(nsrc + nc, int); any_ = False
            for b in range(len(Y[0])):
                r, w = (ON[2*b], ON[2*b+1]) if Y[i][b] else (ON[2*b+1], ON[2*b])
                if t[w] - t[r] < margin: g[r] += 1; g[w] -= 1; any_ = True
            if any_:
                for c in range(nc - 1, -1, -1):
                    gc = int(np.clip(g[nsrc + c], -7, 7))
                    if gc == 0: continue
                    k = off[c] + cause[c]; d[k] = int(np.clip(d[k] - gc, 0, 63)); g[net.src[c][cause[c]]] += gc
        if ep % 5 == 0 or ep == epochs - 1:
            h = 0
            for i in range(N):
                t, _ = fwd(i, 0); ok = True
                for b in range(len(Y[0])):
                    r, w = (ON[2*b], ON[2*b+1]) if Y[i][b] else (ON[2*b+1], ON[2*b])
                    thr = 0 if rule == 'zero' else mq
                    if not (t[w] - t[r] > thr): ok = False
                h += ok
            if h == N: stop = ep; break
    M = margins()
    # re-evaluate the stopped state many times with noise (strict correctness, as the board does)
    flips = 0; tot = 0
    for _ in range(reps):
        for i in range(N):
            t, _ = fwd(i, 0); ok = all(((t[ON[2*b+1]] - t[ON[2*b]]) if Y[i][b] else (t[ON[2*b]] - t[ON[2*b+1]])) > 0 for b in range(len(Y[0])))
            flips += (not ok); tot += 1
    return dict(task=name, seed_in=seed_in, sigma=sigma, rule=rule, mq=mq, stop=stop, solved=stop is not None,
                min_margin=float(M.min()), margins=M.tolist(), flip_rate=flips / tot)
if __name__ == '__main__':
    name, l1, sig, rule, mq, s0, s1 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
    for s in range(s0, s1):
        print(json.dumps(run(name, l1, l1, 0, s * 2654435761 & 0xffffffff, sig, rule, mq)), flush=True)
