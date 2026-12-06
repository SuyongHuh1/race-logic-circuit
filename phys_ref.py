"""Python reference for gen_phys SIM mode (times in ps): lcell 300 ps, edge = (sel+1)*300 + OFS, margin chain 1800 ps, late rail +20000 ps."""
import numpy as np
from golden import k_table, GSEED, xorshift32 as xs32
from gen_phys import build, V14, GC, KM, KE, ACCW, KSUB, KCAP, SLP, PKS, PSLEND
def run(name, l1, l2, seed, epochs, meta, seed_in=0, lut=None, late=20000, margin=None, evm=None, d_init=None, dead=(), stuck=()):
    # B1-F: dead cells never fire and neither update nor pass tokens; stuck edges keep their tap (no update) but pass tokens. d_init overrides meta d0.
    margin = KM * 300 if margin is None else margin; evm = KE * 300 if evm is None else evm
    net, X, Y = build(name, l1, l2, seed)
    nin, nsrc, nc = net.n_bits_in, net.n_src, net.n_cells; N = len(X); ks = [1] * epochs if SLP else [min(max(k - KSUB, 0), KCAP) for k in k_table(epochs)]
    fan = meta['fan']; off = np.concatenate([[0], np.cumsum(fan)]).astype(int)
    d = np.array(meta['d0'] if d_init is None else d_init); dead = set(dead); stuck = set(stuck); ofs = np.array(meta['ofs']); xs = [(seed_in ^ x) & 0xffffffff for x in net.xs]
    ON = net.out_nodes; gx = GSEED; hist = []; petok = 0; sptr = 0; nslf = 0
    def fwd(i, mask):
        for c in range(nc): xs[c] = xs32(xs[c])
        t = np.zeros(nsrc + nc); 
        for b in range(nin):
            t[2*b], t[2*b+1] = (0, late) if X[i][b] else (late, 0)
        t[2*nin] = 0; cause = np.zeros(nc, int)
        for c in range(nc):
            a = []
            for e in range(fan[c]):
                k = off[c] + e; sel = min(d[k] + ((xs[c] >> (0 if V14 else 5*e)) & mask), 63)
                dl = (sel + 1) * 300 + ofs[k] if lut is None else lut[k][sel]
                a.append(t[net.src[c][e]] + dl)
            o = np.argsort(a, kind='stable'); j = o[net.theta[c] - 1]; cause[c] = j; t[nsrc + c] = np.inf if c in dead else a[j]
        return t, cause
    for ep in range(epochs):
        gx = xs32(gx); st = gx & (N - 1); sd = 2 * ((gx >> 8) & (N // 2 - 1)) + 1; mask = (1 << ks[ep]) - 1
        nsf = petok if (SLP and ep < epochs - PSLEND) else 0; etok = 0
        for jj in range(N + nsf):
            if jj >= N: i = sptr; sptr = (sptr + 1) % N; nslf += 1; t, cause = fwd(i, (1 << PKS) - 1)
            else: i = jj if V14 else (st + sd * jj) % N; t, cause = fwd(i, mask)
            g = np.zeros(nsrc + nc, int); any_ = False
            for b in range(len(Y[0])):
                r, w = (ON[2*b], ON[2*b+1]) if Y[i][b] else (ON[2*b+1], ON[2*b])
                if np.isfinite(t[r]) and t[w] - t[r] < margin: g[r] += 1; g[w] -= 1; any_ = True
            if any_ and jj < N: etok += 1
            if any_:
                for c in range(nc - 1, -1, -1):
                    gc = int(np.clip(g[nsrc + c], -GC, GC))
                    if gc == 0 or c in dead: continue
                    k = off[c] + cause[c]
                    if k not in stuck: d[k] = int(np.clip(d[k] - gc, 0, 63))
                    sn = net.src[c][cause[c]]; g[sn] += gc
                    if ACCW and sn >= nsrc: g[sn] = int(np.clip(g[sn], -(1 << (ACCW - 1)), (1 << (ACCW - 1)) - 1))
        petok = etok
        if ep % 5 == 0 or ep == epochs - 1:
            h = 0
            for i in range(N):
                t, _ = fwd(i, 0); ok = True
                for b in range(len(Y[0])):
                    r, w = (ON[2*b], ON[2*b+1]) if Y[i][b] else (ON[2*b+1], ON[2*b])
                    if not (t[w] - t[r] > evm if evm > 0 else t[r] < t[w]): ok = False
                h += ok
            hist.append((ep, h))
            if h == N: break
    return dict(ep=ep, hits=h, d=d.tolist(), hist=hist, sframes=nslf)
def eval_acc(name, l1, l2, seed, meta, d, dead=(), late=20000, evm=None):
    """Strict and margin accuracy of a frozen state (eval frames use zero jitter, so one pass is exact in this model)."""
    evm = KE * 300 if evm is None else evm
    r = run(name, l1, l2, seed, 1, meta, d_init=d, dead=dead, stuck=range(10 ** 6), late=late, evm=evm)
    return r['hits']
if __name__ == '__main__':
    import json, sys
    m = json.load(open(sys.argv[1])); r = run(m['task'], *m['layers'], m['seed'], m['epochs'], m, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    print(r['ep'], r['hits'], r['hist'][-5:]); json.dump(r, open(sys.argv[1].replace('meta', 'ref'), 'w'))
