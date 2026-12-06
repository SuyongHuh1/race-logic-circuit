"""Diagnose why multi-layer runs stall (parity4, adder2).
Re-trains the exact configs used before (same seeds) with per-epoch probes."""
import numpy as np, json, sys
from racesim import RaceNet, task, train


def probes(net, X, Y):
    # cells on any clean causal path of either output rail, any pattern
    live = set()
    wrong = []
    shared = []   # fraction of right-rail path edges shared with wrong rail path
    for p, (x, y) in enumerate(zip(X, Y)):
        t, cause = net.forward(x)
        ok_all = True
        for b, yb in enumerate(y):
            n1, n0 = net.out_nodes[2 * b], net.out_nodes[2 * b + 1]
            r, w = (n1, n0) if yb else (n0, n1)
            Er, Ew = [], []
            net.token_edges(r, -1, cause, Er, False)
            net.token_edges(w, -1, cause, Ew, False)
            sr = {(c, j) for c, j, _ in Er}; sw = {(c, j) for c, j, _ in Ew}
            for c, j in sr | sw:
                live.add(c)
            if sr:
                shared.append(len(sr & sw) / len(sr))
            if not t[r] < t[w]:
                ok_all = False
        if not ok_all:
            wrong.append(p)
    hidden = [c for c in range(net.n_cells) if net.n_src + c not in net.out_nodes]
    live_hidden = [c for c in hidden if c in live]
    all_d = np.concatenate(net.dly)
    sat_hi = float(np.mean(all_d >= net.d_lim[1] - 1e-9))
    sat_lo = float(np.mean(all_d <= net.d_lim[0] + 1e-9))
    return dict(live_hidden_frac=len(live_hidden) / len(hidden), wrong=wrong,
                shared=float(np.mean(shared)) if shared else 0.0,
                sat_hi=sat_hi, sat_lo=sat_lo,
                d_mean=float(all_d.mean()), d_std=float(all_d.std()))


if __name__ == '__main__':
    name = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2].split(',')]
    X, Y = task(name)
    res = []
    for seed in seeds:
        net = RaceNet(len(X[0]), len(Y[0]), [64, 64], fan_in=6, p_inh=0.0,
                      theta_choices=(1, 2, 3, 4), seed=seed)
        accs, snaps = [], []
        rng = np.random.default_rng(seed + 100)
        # same schedule as the logged runs (2000 epochs, jitter 0.4->0.05),
        # but run epoch-by-epoch so we can probe
        E = 2000
        for ep in range(E):
            jit = 0.4 * (0.05 / 0.4) ** (ep / (E - 1))
            h = train(net, X, Y, epochs=1, eta=0.05, margin=0.3, jitter_train=jit,
                      rng=rng, log_every=1, tau=0.0)
            accs.append(h[-1]['acc'])
            if ep in (0, 100, 500, 1000, 1500, 1999):
                snaps.append(dict(epoch=ep, acc=accs[-1], **probes(net, X, Y)))
            if accs[-1] == 1.0:
                snaps.append(dict(epoch=ep, acc=1.0, **probes(net, X, Y)))
                break
        last = accs[-500:]
        flips = int(np.sum(np.abs(np.diff(last)) > 0))
        res.append(dict(seed=seed, final=accs[-1], epochs=len(accs), max_acc=max(accs),
                        flips_last500=flips, acc_std_last500=float(np.std(last)),
                        snaps=snaps))
        print(json.dumps(res[-1]), flush=True)
    json.dump(res, open(f'logs/diag_{name}.json', 'w'))
