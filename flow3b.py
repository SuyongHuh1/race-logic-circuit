import numpy as np, math
from golden import GoldenNet
from diag25 import tables
T = [t for t in tables() if t['g'] in ('4x1', '5x1')]
for skip in (True, False):
    drops = []; tl = {}; src_is_input = []; win_by_srclayer = []
    for it in T:
        net = GoldenNet(it['nin'], it['nout'], [32] * (2 * math.ceil(math.log2(it['nin']))), seed=it['seed'], skip=skip)
        nsrc = net.n_src
        lay = np.zeros(nsrc + net.n_cells, int)
        for li, nodes in enumerate(net.layer_nodes):
            for nd in nodes: lay[nd] = li + 1
        for x in it['X'][:8]:
            t, cause, arr = net.forward(x, 0)
            for c in range(net.n_cells):
                v = nsrc + c; u = net.src[c][cause[c]]
                drops.append(lay[v] - lay[u]); tl.setdefault(lay[v], []).append(t[v])
                src_is_input.append(u < nsrc)
    d = np.bincount(drops); print(f"skip={skip}: cause layer-drop distribution {np.round(d[1:]/d.sum(),3).tolist()}  cause is an input rail/bias: {np.mean(src_is_input):.0%}")
    print('   mean fire time by layer', {l: round(float(np.mean(v)), 1) for l, v in sorted(tl.items())})
