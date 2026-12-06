"""Gradient fidelity of the latch-token rule under timing jitter.

fidelity(sigma) = mean over (pattern, output rail, repeat) of
    |token edges from a jittered pass  ∩  token edges from the clean pass|
    / |token edges from the jittered pass|
i.e. the fraction of updates that land on the exact (clean) causal path.
Measured on the same networks before and during training (parity3).
"""
import numpy as np, json
from racesim import RaceNet, task, train


def path_set(net, x, out, jitter, rng):
    t, cause = net.forward(x, jitter, rng)
    if not np.isfinite(t[out]):
        return None
    edges = []
    net.token_edges(out, -1, cause, edges, starve_rule=False)
    return {(c, j) for c, j, _ in edges}


def fidelity(net, X, sigma, reps=5, rng=None):
    rng = rng or np.random.default_rng(0)
    vals = []
    for x in X:
        for out in net.out_nodes:
            clean = path_set(net, x, out, 0.0, rng)
            if not clean:
                continue
            for _ in range(reps):
                noisy = path_set(net, x, out, sigma, rng)
                if noisy:
                    vals.append(len(noisy & clean) / len(noisy))
    return float(np.mean(vals))


def mean_margin(net, X, Y):
    """Average |t_wrong - t_right| over patterns (how separated races are)."""
    ms = []
    for x, y in zip(X, Y):
        t, _ = net.forward(x)
        for b, yb in enumerate(y):
            n1, n0 = net.out_nodes[2 * b], net.out_nodes[2 * b + 1]
            r, w = (n1, n0) if yb else (n0, n1)
            ms.append(t[w] - t[r])
    return float(np.mean(ms))


if __name__ == '__main__':
    X, Y = task('parity3')
    sigmas = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    out = {'sigmas': sigmas, 'runs': []}
    for seed in range(6):
        net = RaceNet(3, 1, [32, 32], fan_in=6, p_inh=0.0,
                      theta_choices=(1, 2, 3), seed=seed)
        before = [fidelity(net, X, s) for s in sigmas]
        traj = []
        probe = lambda n: (fidelity(n, X, 0.1, reps=3), mean_margin(n, X, Y))
        h = train(net, X, Y, epochs=1500, eta=0.05, margin=0.3,
                  jitter_train=0.4, jitter_end=0.05, tau=0.0,
                  rng=np.random.default_rng(seed + 100), log_every=25,
                  fidelity_probe=probe)
        after = [fidelity(net, X, s) for s in sigmas]
        out['runs'].append({'seed': seed, 'acc': h[-1]['acc'],
                            'epochs': h[-1]['epoch'], 'before': before,
                            'after': after,
                            'traj': [(r['epoch'], r['acc'], r['fid'][0],
                                      r['fid'][1]) for r in h]})
        print(seed, h[-1]['acc'], h[-1]['epoch'],
              [round(v, 3) for v in before], [round(v, 3) for v in after],
              flush=True)
    json.dump(out, open('logs/fidelity.json', 'w'))
