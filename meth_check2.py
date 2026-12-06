"""Compare ways to end/validate learning on noisy physical timing. Same nets/tables as meth_check.py.
rules: zero   = stop at first noise-free eval with all patterns correct (current)
       mq600  = stop when every pattern beats the wrong rail by >= 600 ps (global threshold)
       quiet  = stop after a training epoch that produced no tokens (learning signal itself says done)
       evalk  = eval with the CURRENT exploration noise (mask k) instead of mask 0; stop when all correct
       rep3   = stop when 3 independent noisy evals in a row are all 100%
       consol = after first 'zero' stop, keep training 50 more epochs, then stop
Physical decision noise sigma_train (ps per edge per frame) during the run; stopped state re-evaluated
200x at sigma 30 and at sigma 90 (to mimic noise amplified by cables / bigger circuits)."""
import numpy as np, json, sys
from golden import k_table, GSEED, xorshift32 as xs32
from gen_phys import build, gen, V14, GC
A = np.load('dl_taps.npy') * 1000.0
def run(name, l1, l2, seed_in, rule, sigma=30.0, epochs=1500, late=20000, margin=1800, reps=200):
    net, X, Y = build(name, l1, l2, 0); _, m = gen(name, l1, l2, 0, epochs)
    nin, nsrc, nc = net.n_bits_in, net.n_src, net.n_cells; N = len(X); ks = k_table(epochs); nout = len(Y[0])
    fan = m['fan']; off = np.concatenate([[0], np.cumsum(fan)]).astype(int); E = off[-1]
    rl = np.random.default_rng(900); lut = np.array([A[rl.integers(8)] for _ in range(E)])
    d = np.array(m['d0']); xs = [(seed_in ^ x) & 0xffffffff for x in net.xs]; ON = net.out_nodes
    rn = np.random.default_rng(12345 + seed_in); gx = GSEED
    def fwd(i, mask, sig):
        for c in range(nc): xs[c] = xs32(xs[c])
        t = np.zeros(nsrc + nc)
        for b in range(nin): t[2*b], t[2*b+1] = (0, late) if X[i][b] else (late, 0)
        cause = np.zeros(nc, int)
        for c in range(nc):
            k = np.arange(off[c], off[c+1]); r = np.array([(xs[c] >> (0 if V14 else 5*e)) & mask for e in range(fan[c])])
            a = t[net.src[c]] + lut[k, np.minimum(d[k] + r, 63)] + (rn.normal(0, sig, len(k)) if sig > 0 else 0)
            o = np.argsort(a, kind='stable'); j = o[net.theta[c] - 1]; cause[c] = j; t[nsrc + c] = a[j]
        return t, cause
    def marg(t, i): return min((t[ON[2*b+1]] - t[ON[2*b]]) if Y[i][b] else (t[ON[2*b]] - t[ON[2*b+1]]) for b in range(nout))
    def evalall(mask, sig, thr=0.0): return sum(marg(fwd(i, mask, sig)[0], i) > thr for i in range(N))
    stop = None; first = None; ep = 0; qrun = 0
    for ep in range(epochs):
        gx = xs32(gx); st = gx & (N - 1); sd = 2 * ((gx >> 8) & (N // 2 - 1)) + 1; mask = (1 << ks[ep]) - 1; ntok = 0
        for jj in range(N):
            i = jj if V14 else (st + sd * jj) % N; t, cause = fwd(i, mask, sigma)
            g = np.zeros(nsrc + nc, int); any_ = False
            for b in range(nout):
                r, w = (ON[2*b], ON[2*b+1]) if Y[i][b] else (ON[2*b+1], ON[2*b])
                if t[w] - t[r] < margin: g[r] += 1; g[w] -= 1; any_ = True
            if any_:
                ntok += 1
                for c in range(nc - 1, -1, -1):
                    gc = int(np.clip(g[nsrc + c], -GC, GC))
                    if gc == 0: continue
                    k = off[c] + cause[c]; d[k] = int(np.clip(d[k] - gc, 0, 63)); g[net.src[c][cause[c]]] += gc
        if rule in ('quiet', 'quiet3'):
            qrun = qrun + 1 if ntok == 0 else 0
            if qrun >= (1 if rule == 'quiet' else 3): stop = ep; break
            continue
        if rule == 'consol':
            if first is None and (ep % 5 == 0) and evalall(0, sigma) == N: first = ep
            if first is not None and ep >= first + 50: stop = ep; break
            continue
        if ep % 5 == 0 or ep == epochs - 1:
            if rule == 'zero': ok = evalall(0, sigma) == N
            elif rule == 'mq600': ok = evalall(0, sigma, 600.0) == N
            elif rule == 'evalk': ok = evalall(mask, sigma) == N
            elif rule == 'rep3': ok = all(evalall(0, sigma) == N for _ in range(3))
            if ok: stop = ep; break
    # noise-free margins of the final state and re-evaluation at two noise levels
    M = np.array([marg(fwd(i, 0, 0)[0], i) for i in range(N)])
    fl = {}
    for s in (30.0, 90.0):
        bad = 0
        for _ in range(reps): bad += N - evalall(0, s)
        fl[str(int(s))] = bad / (reps * N)
    return dict(task=name, rule=rule, seed_in=seed_in, stop=stop, end_ep=ep, solved=stop is not None,
                acc_nf=float(np.mean(M > 0)), min_margin=float(M.min()), flip30=fl['30'], flip90=fl['90'])
if __name__ == '__main__':
    name, l1, rule, s0, s1 = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); EP = int(sys.argv[6]) if len(sys.argv) > 6 else 1500
    for s in range(s0, s1):
        print(json.dumps(run(name, l1, l1, s * 2654435761 & 0xffffffff, rule, epochs=EP)), flush=True)
