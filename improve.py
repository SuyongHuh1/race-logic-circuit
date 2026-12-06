"""Multi-layer improvements, each a physically local mechanism:

rho      : strength of 'earlier' tokens relative to 'later' (LTD) tokens.
           rho=1 is the original rule; Theorem 2 says LTD alone is the
           provable part in one layer.
reheat   : if clean accuracy has not improved for `patience` epochs, the
           exploration jitter is raised back to `jit_hi` and re-annealed
           (annealing with restarts; a branch in RRT terms).
rewire   : every `rewire_every` epochs, hidden cells that carried no decisive
           arrival for any pattern get fresh random inputs and initial delays
           (structural plasticity / synaptic turnover).
"""
import numpy as np, json, argparse
from racesim import RaceNet, task


def live_cells(net, X, Y):
    live = set()
    for x, y in zip(X, Y):
        t, cause = net.forward(x)
        for b in range(len(y)):
            for out in (net.out_nodes[2 * b], net.out_nodes[2 * b + 1]):
                E = []
                net.token_edges(out, -1, cause, E, False)
                for c, j, _ in E:
                    live.add(c)
    return live


def rewire_dead(net, live, rng):
    outs = {n - net.n_src for n in net.out_nodes}
    n = 0
    for c in range(net.n_cells):
        if c in live or c in outs:
            continue
        k = len(net.src[c])
        net.src[c] = np.array(rng.choice(net.pool[c], size=k, replace=False), dtype=int)
        net.dly[c] = rng.uniform(*net.d_init, size=k)
        n += 1
    return n


def train2(net, X, Y, epochs=2000, eta=0.05, margin=0.3, jit_hi=0.4, jit_lo=0.05,
           anneal_len=None, rho=1.0, patience=None, rewire_every=None, rng=None,
           log=False):
    rng = rng or np.random.default_rng(1)
    anneal_len = anneal_len or epochs
    idx = np.arange(len(X))
    best, since_best, phase_start = -1.0, 0, 0
    n_reheat = n_rewired = 0
    hist = []
    for ep in range(epochs):
        k = ep - phase_start
        jit = jit_hi * (jit_lo / jit_hi) ** min(1.0, k / max(1, anneal_len - 1))
        rng.shuffle(idx)
        for i in idx:
            t, cause = net.forward(X[i], jit, rng)
            ok, tokens = net.decide(t, Y[i], margin)
            if not tokens:
                continue
            edges = []
            for node, d in tokens:
                net.token_edges(node, d, cause, edges, True)
            for c, j, s in edges:
                step = eta if s > 0 else eta * rho
                net.dly[c][j] = np.clip(net.dly[c][j] + s * step, *net.d_lim)
        acc = net.accuracy(X, Y)
        hist.append(acc)
        if acc == 1.0:
            break
        if acc > best:
            best, since_best = acc, 0
        else:
            since_best += 1
        if rewire_every and ep > 0 and ep % rewire_every == 0:
            n_rewired += rewire_dead(net, live_cells(net, X, Y), rng)
        if patience and since_best >= patience:
            phase_start, since_best, best = ep + 1, 0, acc
            n_reheat += 1
    return dict(acc=hist[-1], epochs=len(hist), reheats=n_reheat, rewired=n_rewired)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--task'); p.add_argument('--seeds', default='0,1,2,3,4,5,6,7')
    p.add_argument('--rho', type=float, default=1.0)
    p.add_argument('--patience', type=int, default=0)
    p.add_argument('--anneal', type=int, default=0)
    p.add_argument('--rewire', type=int, default=0)
    p.add_argument('--epochs', type=int, default=2000)
    p.add_argument('--layers', default='64,64')
    p.add_argument('--tag', default='')
    p.add_argument('--ofi', type=int, default=0)
    p.add_argument('--split', type=int, default=0)
    p.add_argument('--th', default='1,2,3,4')
    p.add_argument('--oth', type=int, default=0)
    a = p.parse_args()
    X, Y = task(a.task)
    out = []
    th = tuple(int(v) for v in a.th.split(','))
    L = [int(v) for v in a.layers.split(',')]
    for seed in [int(s) for s in a.seeds.split(',')]:
        if not a.split:
            net = RaceNet(len(X[0]), len(Y[0]), L, fan_in=6, p_inh=0.0,
                          theta_choices=th, seed=seed,
                          out_fan_in=a.ofi or None, out_theta=a.oth or None)
            r = train2(net, X, Y, epochs=a.epochs, rho=a.rho,
                       patience=a.patience or None, anneal_len=a.anneal or None,
                       rewire_every=a.rewire or None, rng=np.random.default_rng(seed + 100))
            # per-bit accuracy of the final net
            bit_acc = []
            for b in range(len(Y[0])):
                hits = 0
                for x, y in zip(X, Y):
                    t, _ = net.forward(x)
                    n1, n0 = net.out_nodes[2 * b], net.out_nodes[2 * b + 1]
                    hits += (t[n1] < t[n0]) == bool(y[b])
                bit_acc.append(hits / len(X))
            r['bit_acc'] = bit_acc
        else:
            # one independent sub-network per output bit (no shared hidden cells)
            rs, nets = [], []
            for b in range(len(Y[0])):
                Yb = [[y[b]] for y in Y]
                net = RaceNet(len(X[0]), 1, L, fan_in=6, p_inh=0.0, theta_choices=th,
                              seed=seed * 10 + b)
                rb = train2(net, X, Yb, epochs=a.epochs, rho=a.rho,
                            patience=a.patience or None, anneal_len=a.anneal or None,
                            rewire_every=a.rewire or None,
                            rng=np.random.default_rng(seed * 10 + b + 100))
                rs.append(rb)
            r = dict(acc=float(all(rb['acc'] == 1.0 for rb in rs)) if all(rb['acc'] == 1.0 for rb in rs) else min(rb['acc'] for rb in rs),
                     epochs=max(rb['epochs'] for rb in rs), reheats=sum(rb['reheats'] for rb in rs),
                     rewired=sum(rb['rewired'] for rb in rs), bit_acc=[rb['acc'] for rb in rs])
        r['seed'] = seed
        out.append(r)
    succ = float(np.mean([r['acc'] == 1.0 for r in out]))
    print(json.dumps(dict(vars(a), success=succ,
                          mean_acc=float(np.mean([r['acc'] for r in out])),
                          mean_epochs=float(np.mean([r['epochs'] for r in out])),
                          runs=out)), flush=True)
