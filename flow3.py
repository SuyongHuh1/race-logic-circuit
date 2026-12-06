"""Prop 3 flow analysis: trace causal trees frame by frame in skip vs layered nets."""
import numpy as np, json, copy, math, sys
from golden import GoldenNet, k_table, GSEED, xorshift32, MARGIN, G_MAX, N_MIN, N_MAX
from diag25 import tables

def node_depth(net):
    # longest hop count from sources (layer index) and shortest hop count
    nsrc = net.n_src; INF = 10**9
    lo = np.zeros(nsrc + net.n_cells, int); hi = np.zeros(nsrc + net.n_cells, int)
    for c in range(net.n_cells):
        s = net.src[c]; lo[nsrc + c] = 1 + lo[s].min(); hi[nsrc + c] = 1 + hi[s].max()
    return lo, hi

def run(it, skip, epochs=1500, sample_every=1):
    net = GoldenNet(it['nin'], it['nout'], [32 + 16 * (it['nout'] - 1)] * (2 * math.ceil(math.log2(it['nin']))),
                    seed=it['seed'], skip=skip)
    nsrc = net.n_src; X, Y = it['X'], it['Y']; N = len(X)
    lo, hi = node_depth(net)
    ks = k_table(epochs); gx = GSEED
    first_join = {}            # cell -> (frame, sign of last update on its winning competitor before join)
    chain_hops = []; gaps_on = []; frame = 0
    ever = np.zeros(net.n_cells, bool)
    neg_on_out_ancestors = 0
    hist = []
    for ep in range(epochs):
        gx = xorshift32(gx); st = gx & (N - 1); sd = 2 * ((gx >> 8) & (N // 2 - 1)) + 1
        for j in range(N):
            i = (st + sd * j) % N
            t, cause, arr = net.forward(X[i], ks[ep])
            ok, tokens = net.decide(t, Y[i], MARGIN)
            frame += 1
            if not tokens: continue
            g = np.zeros(nsrc + net.n_cells, int)
            for nd, v in tokens: g[nd] += v
            T = set()
            for c in range(net.n_cells - 1, -1, -1):
                gc = int(np.clip(g[nsrc + c], -G_MAX, G_MAX))
                if gc == 0: continue
                T.add(c); jj = cause[c]
                if not ever[c]:
                    ever[c] = True; first_join[c] = (frame, int(np.sign(gc)))
                # gap at this node: cause arrival vs next-best competitor
                a = np.sort(arr[c]); th = net.theta[c]
                gaps_on.append(int(a[th] - a[th - 1]) if th < len(a) else 0)
                net.dly[c][jj] = int(np.clip(net.dly[c][jj] - gc, N_MIN, N_MAX))
                g[net.src[c][jj]] += gc
            # hop count of the causal chain from each output to a source
            for o in net.out_nodes:
                h, v = 0, o
                while v >= nsrc:
                    c = v - nsrc; v = net.src[c][cause[c]]; h += 1
                chain_hops.append(h)
        if ep % 5 == 0:
            hits = 0
            for q in range(N):
                t, _, _ = net.forward(X[q], 0); hits += net.decide(t, Y[q], 0)[0]
            hist.append(hits)
            if hits == N: break
    L = len(net.layer_nodes) - 1
    layer_of = {}
    for li, nodes in enumerate(net.layer_nodes):
        for nd in nodes: layer_of[nd - nsrc] = li + 1
    joins = sorted((fr, layer_of[c], sgn) for c, (fr, sgn) in first_join.items())
    return dict(skip=skip, g=it['g'], f=it['f'], solved=hist[-1] == N, epochs=ep + 1, max_hops=L + 1,
                hops=np.bincount(chain_hops, minlength=L + 2).tolist(),
                gap_med=float(np.median(gaps_on)) if gaps_on else None,
                gap_frac_lt_J=None,
                ever_by_layer=[float(np.mean([ever[c] for c in range(net.n_cells) if layer_of[c] == l])) for l in range(1, L + 2)],
                join_frames=[(fr, l) for fr, l, s in joins])

if __name__ == '__main__':
    T = [t for t in tables() if t['g'] == '4x1'][:4]
    out = []
    for it in T:
        for skip in (True, False):
            r = run(it, skip); out.append(r)
            print(f"f{it['f']} skip={skip} solved={r['solved']} ep={r['epochs']} hops(dist over 1..{r['max_hops']})={r['hops'][1:]} "
                  f"ever-updated by layer={np.round(r['ever_by_layer'],2).tolist()}", flush=True)
    json.dump(out, open('flow3.json', 'w'))
