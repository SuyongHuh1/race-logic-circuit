"""Theorem 1 numerical check: token path == exact (finite-difference) gradient."""
import numpy as np
from racesim import RaceNet

eps = 1e-6
rng = np.random.default_rng(0)
tot_edges = tot_match = n_cases = n_fd_nonbinary = 0
for trial in range(40):
    net = RaceNet(4, 2, layers=[12, 12, 12], fan_in=4, seed=trial)
    for _ in range(8):
        x = list(rng.integers(0, 2, 4))
        t0, cause = net.forward(x)
        for out in net.out_nodes:
            if not np.isfinite(t0[out]):
                continue
            edges = []
            net.token_edges(out, -1, cause, edges, starve_rule=False)
            # token says d t_out / d d_e = +1 on path (direction -1 means
            # decreasing those delays decreases t_out)
            path = {(c, j) for c, j, s in edges}
            n_cases += 1
            for c in range(net.n_cells):
                for j in range(len(net.src[c])):
                    old = net.dly[c][j]
                    net.dly[c][j] = old + eps
                    t1, _ = net.forward(x)
                    net.dly[c][j] = old
                    g = (t1[out] - t0[out]) / eps if np.isfinite(t1[out]) else np.nan
                    gb = 1 if abs(g - 1) < 1e-3 else (0 if abs(g) < 1e-3 else None)
                    if gb is None:
                        n_fd_nonbinary += 1
                        continue
                    tot_edges += 1
                    tot_match += (gb == 1) == ((c, j) in path)
print(f"cases (fired outputs): {n_cases}")
print(f"edges compared: {tot_edges}, agreement: {tot_match/tot_edges*100:.4f}%")
print(f"finite-difference values not in {{0,1}} (ties/flips): {n_fd_nonbinary}")
