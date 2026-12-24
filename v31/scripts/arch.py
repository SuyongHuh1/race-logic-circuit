"""S6 (2026-12-24): rewire a GoldenNet without touching the learning rule or the cell.
arch 'dr'  : dual-rail threshold network. L = PAIRS per hidden layer. Pair (yes, no): yes = theta-of-k over literals,
             no = (k-theta+1)-of-k over the complementary rails of the same literals (De Morgan) -> NOT is free at every layer.
             Literals of layer l are rails of distinct pairs of layer l-1 (layer 1: input bit rails), sign random.
             Output: P pairs, yes = theta_o-of-k_o over literals of the last hidden layer, no = (k_o-theta_o+1)-of-k_o complement.
arch 'drts': 'drt' + skip (residual-like) literals: each hidden literal comes from layer l-2 (layer 1 for l = 2: inputs) with
             probability 1/3, chosen in the same local window; gives tokens short paths to early layers.
arch 'drt' : 'dr' with tree-local wiring: unit u of layer l sits at position (u+0.5)/n * 16 on the a0,b0,a1,b1,... axis and draws
             literals from units of layer l-1 within half-width 2^l positions (all layers before the output; output draws from all).
Every cell stays a theta-th-arrival cell of Paper 1 (Theorem 1 unchanged); only src, theta and out_nodes change."""
import numpy as np
from golden import GoldenNet

def build(arch, L, seed, nin=16, P=8, fan=6, ofan=12, oth=3, thetas=(1, 2, 3), n_init=(20, 60)):
    cells_per = [2 * l for l in L] + [2 * P]
    net = GoldenNet(nin, P, [c for c in cells_per[:-1]], fan_in=fan, seed=seed, skip=False, disjoint_out='all',
                    out_fan_in=ofan, out_theta=oth, n_init=n_init)
    assert net.n_cells == sum(cells_per), (net.n_cells, cells_per)
    rng = np.random.default_rng(seed + 4242); ns = net.n_src
    src, theta = [None] * net.n_cells, [0] * net.n_cells
    # units of the previous layer: list of (yes node, no node, position)
    _pos = [float((i % 8) * 2 + (i // 8)) for i in range(nin)]   # input bit i: a_i at 2i, b_i at 2i+1 on the axis
    import os as _o
    if _o.environ.get('AXPERM') == '1':   # S9 control: input bits placed on the axis in a random (per-seed) order
        _pos = [float(v) for v in np.random.default_rng(seed + 9090).permutation(16)]
    prev = [(2 * i, 2 * i + 1, _pos[i]) for i in range(nin)]
    prev2 = None
    c0 = 0; out_nodes = []
    for li, ncell in enumerate(cells_per):
        last = li == len(cells_per) - 1; npair = ncell // 2; k = ofan if last else fan; th_choices = (oth,) if last else thetas
        cur = []
        for u in range(npair):
            pos = (u + 0.5) / npair * 16.0
            pool = prev
            if arch == 'drts' and prev2 is not None and not last:
                pool = prev + prev2
            if arch in ('drt', 'drts') and not last:
                hw = 2.0 ** (li + 1); cand = [j for j, p in enumerate(prev) if abs(p[2] - pos) <= hw]
                while len(cand) < k: hw *= 1.5; cand = [j for j, p in enumerate(prev) if abs(p[2] - pos) <= hw]
                if pool is not prev:
                    hw2 = 2.0 ** li; cand2 = [len(prev) + j for j, p in enumerate(prev2) if abs(p[2] - pos) <= hw2]
                    while len(cand2) < 2: hw2 *= 1.5; cand2 = [len(prev) + j for j, p in enumerate(prev2) if abs(p[2] - pos) <= hw2]
                    nsk = int(rng.binomial(k, 1 / 3)); nsk = min(nsk, len(cand2))
                    pick = np.concatenate([rng.choice(cand, size=k - nsk, replace=len(cand) < k - nsk), rng.choice(cand2, size=nsk, replace=False)]).astype(int)
                else:
                    pick = rng.choice(cand, size=k, replace=len(cand) < k)
            else:
                cand = list(range(len(prev))); pick = rng.choice(cand, size=k, replace=len(cand) < k)
            sign = rng.integers(0, 2, size=k)
            lit = [pool[j][s] for j, s in zip(pick, sign)]; com = [pool[j][1 - s] for j, s in zip(pick, sign)]
            th = int(rng.choice(th_choices))
            cy, cn = c0 + 2 * u, c0 + 2 * u + 1
            src[cy] = np.array(lit, int); theta[cy] = th
            src[cn] = np.array(com, int); theta[cn] = k - th + 1
            cur.append((ns + cy, ns + cn, pos))
            if last: out_nodes += [ns + cy, ns + cn]
        prev2 = prev; prev = cur; c0 += ncell
    net.src = src; net.theta = theta; net.out_nodes = out_nodes
    r2 = np.random.default_rng(seed + 7)
    net.dly = [r2.integers(n_init[0], n_init[1] + 1, size=len(s)).astype(int) for s in src]
    return net
