"""Theorem 2 check: single-layer temporal perceptron.

Layer: sources = 2n dual-rail literals (latency coded: satisfied literal
arrives at 0, unsatisfied at T) + bias (always 0). Two output rails (label 1,
label 0), each a MIN cell (theta=1) over all sources with its own delays
d[r, i]. Prediction = label of the earlier rail.

Rule ("later-only" token, i.e. pure LTD on mistakes): if the wrong rail fires
first, its latched causal edge gets d += eta. Nothing else.

Claim: if the stream is consistent with a decision list of length K
(plus default), equal initial delays and T > (K+1)*eta, then
    #mistakes <= 2(2n+1)(K+1)
for ANY tie-breaking, including jitter bounded by |xi| < eta/2.
"""
import numpy as np, json, sys


def make_dl(n, K, rng):
    lits = rng.choice(2 * n, size=K, replace=False)   # literal index: 2*i = x_i, 2*i+1 = not x_i
    labels = rng.integers(0, 2, size=K)
    default = int(rng.integers(0, 2))
    return lits, labels, default


def dl_eval(x, dl):
    lits, labels, default = dl
    for l, y in zip(lits, labels):
        i, neg = divmod(l, 2)
        if (x[i] == 1) != bool(neg):
            return int(y)
    return default


def arrivals(x, n, T):
    s = np.empty(2 * n + 1)
    for i in range(n):
        s[2 * i] = 0.0 if x[i] else T        # literal x_i satisfied -> early
        s[2 * i + 1] = T if x[i] else 0.0    # literal not x_i
    s[2 * n] = 0.0                           # bias
    return s


def run(n, K, rule, eta=0.1, d0=1.0, steps=20000, jitter=0.0, jitter_kind='uniform',
        seed=0, D=50.0):
    rng = np.random.default_rng(seed)
    dl = make_dl(n, K, rng)
    T = (K + 2) * eta + 0.05
    d = np.full((2, 2 * n + 1), d0)
    mistakes, last_mistake = 0, -1
    for step in range(steps):
        x = rng.integers(0, 2, size=n)
        y = dl_eval(x, dl)
        s = arrivals(x, n, T)
        a = s[None, :] + d
        if jitter > 0:
            if jitter_kind == 'uniform':
                a = a + rng.uniform(-jitter, jitter, size=a.shape)
            else:
                a = a + rng.normal(0, jitter, size=a.shape)
        # random tie-breaking among exactly equal arrivals
        a = a + rng.uniform(0, 1e-9, size=a.shape)
        j = np.argmin(a, axis=1)          # latched causal edge per rail
        t = a[np.arange(2), j]
        pred = 1 if t[1] < t[0] else 0    # rail index 1 = label 1
        if pred != y:
            mistakes += 1
            last_mistake = step
            w, r = pred, y
            d[w, j[w]] = min(d[w, j[w]] + eta, D)           # later token (LTD)
            if rule == 'full':
                d[r, j[r]] = max(d[r, j[r]] - eta, 0.0)     # earlier token too
    bound = 2 * (2 * n + 1) * (K + 1)
    return mistakes, bound, last_mistake


if __name__ == '__main__':
    out = []
    for n in [4, 8, 12]:
        for K in [2, 4, 8]:
            for rule in ['ltd', 'full']:
                for jit, kind in [(0.0, 'uniform'), (0.049, 'uniform'), (0.05, 'gauss'), (0.15, 'gauss')]:
                    ms = []
                    for seed in range(10):
                        m, b, last = run(n, K, rule, steps=6000, jitter=jit, jitter_kind=kind, seed=seed)
                        ms.append((m, last))
                    mx = max(m for m, _ in ms)
                    late = sum(1 for m, l in ms if l > 4500)   # still erring at the end
                    rec = dict(n=n, K=K, rule=rule, jitter=jit, kind=kind, bound=b,
                               max_mistakes=mx, mean_mistakes=float(np.mean([m for m, _ in ms])),
                               runs_still_erring=late)
                    out.append(rec)
                    print(rec, flush=True)
    json.dump(out, open('logs/theorem2.json', 'w'))
