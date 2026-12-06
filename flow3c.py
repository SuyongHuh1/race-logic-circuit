import numpy as np, math
from golden import GoldenNet
from diag25 import tables
J = 31
T = [t for t in tables() if t['g'] in ('4x1', '5x1')]
for skip in (True, False):
    G = []
    for it in T:
        net = GoldenNet(it['nin'], it['nout'], [32] * (2 * math.ceil(math.log2(it['nin']))), seed=it['seed'], skip=skip)
        for x in it['X'][:8]:
            t, cause, arr = net.forward(x, 0)
            for c in range(net.n_cells):
                a = np.array(arr[c]); th = net.theta[c]; ref = np.sort(a)[th - 1]
                G += (a - ref).tolist()        # gap of every edge to the theta-th arrival (0 = cause/ties)
    G = np.array(G); nz = G[G > 0]
    print(f"skip={skip}: edges with gap 0 (cause/tie) {np.mean(G==0):.0%}; later edges: median gap {np.median(nz):.0f}, "
          f"<J {np.mean(nz<J):.0%}, <2J {np.mean(nz<2*J):.0%}, >=2J {np.mean(nz>=2*J):.0%}")
