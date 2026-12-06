"""Theorem 1' check: under timing jitter, the average token equals the
gradient of the *noise-smoothed* output time E[t_out] (estimated by finite
differences with independent noise draws)."""
import numpy as np
from racesim import RaceNet

rng = np.random.default_rng(3)
sigma, N, eps = 0.3, 1500, 0.1
corrs, maes = [], []
for trial in range(3):
    net = RaceNet(3, 1, [32, 32], fan_in=6, p_inh=0.0,
                  theta_choices=(1, 2, 3), seed=50 + trial)
    x = list(rng.integers(0, 2, 3))
    out = net.out_nodes[0]
    edges_all = [(c, j) for c in range(net.n_cells)
                 for j in range(len(net.src[c]))]
    # average token (indicator of being on the noisy causal path)
    tok = {e: 0.0 for e in edges_all}
    for _ in range(N):
        t, cause = net.forward(x, sigma, rng)
        E = []
        net.token_edges(out, -1, cause, E, starve_rule=False)
        for c, j, _ in E:
            tok[(c, j)] += 1.0 / N
    # finite-difference gradient of E[t_out] for edges with nonzero token
    # plus an equal number of random zero-token edges
    nz = [e for e in edges_all if tok[e] > 0]
    z = [e for e in edges_all if tok[e] == 0]
    pick = nz + [z[i] for i in rng.choice(len(z), size=min(len(z), len(nz)), replace=False)]
    fd, tk = [], []
    for (c, j) in pick:
        old = net.dly[c][j]
        s_plus = s_minus = 0.0
        for k in range(N):          # common random numbers for +/- eps
            net.dly[c][j] = old + eps
            s_plus += net.forward(x, sigma, np.random.default_rng(10**6 + k))[0][out]
            net.dly[c][j] = old - eps
            s_minus += net.forward(x, sigma, np.random.default_rng(10**6 + k))[0][out]
        net.dly[c][j] = old
        fd.append((s_plus - s_minus) / (2 * eps * N))
        tk.append(tok[(c, j)])
    fd, tk = np.array(fd), np.array(tk)
    corrs.append(np.corrcoef(fd, tk)[0, 1])
    maes.append(np.mean(np.abs(fd - tk)))
    print(f"trial {trial}: edges={len(pick)} corr={corrs[-1]:.3f} MAE={maes[-1]:.3f}",
          flush=True)
print(f"mean corr={np.mean(corrs):.3f}, mean MAE={np.mean(maes):.3f}")
