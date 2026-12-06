"""P0: integer golden model of the race substrate with B3 stochastic ticks.

Hardware picture (one global clock):
  * every delay is an integer number of TICKS n in [N_MIN, N_MAX]
  * a tick happens on a clock cycle with probability p (B3). Clock source:
      mode='cell' : one tick stream per receiving cell (per-neuron clock)
      mode='edge' : independent tick stream per edge (per-synapse clock)
    p = 1 -> deterministic counters (used for evaluation)
  * inputs: dual-rail latency code. early rail fires at cycle 0; the late rail
    is the same event passed through a fixed T_TICKS delay (same tick rule)
  * a cell fires on the cycle its theta-th input arrives; if several inputs
    arrive on that cycle the lowest edge index wins (priority encoder)
  * the cell latches the index of the causal edge
  * output: rail that fires first is the answer; margin is in ticks
    (cycle difference * p >= M_TICKS)
  * backward (problem 4): one sweep in reverse topological order. Each cell
    holds a signed token sum g (saturated to +-G_MAX); if g != 0 the latched
    edge delay moves by -g ticks (clipped) and g is added to the parent cell.
This is a statistical model of the tick generators (exact LFSR bit patterns
come in the RTL golden model); all other arithmetic is exactly integer.
"""
import numpy as np
from racesim import RaceNet

N_MIN, N_MAX = 2, 200       # 8-bit delay register
T_TICKS = 40                # late-rail gap (float model: T=2 with eta=0.05)
M_TICKS = 6                 # margin (float model: 0.3)
G_MAX = 7                   # 4-bit signed token accumulator


class IntRaceNet:
    def __init__(self, n_in, n_out, layers, fan_in=6, theta_choices=(1, 2, 3),
                 seed=0, n_init=(20, 60)):
        base = RaceNet(n_in, n_out, layers, fan_in=fan_in, p_inh=0.0,
                       theta_choices=theta_choices, seed=seed)
        rng = np.random.default_rng(seed + 7)
        self.n_bits_in, self.n_bits_out = n_in, n_out
        self.n_src, self.n_cells = base.n_src, base.n_cells
        self.src, self.theta = base.src, base.theta
        self.out_nodes = base.out_nodes
        self.dly = [rng.integers(n_init[0], n_init[1] + 1, size=len(s)).astype(np.int64)
                    for s in self.src]

    # ---- tick-based delay: cycles needed to see n ticks after cycle s ----
    @staticmethod
    def _edge_arrivals(s, n, p, rng):
        if p >= 1.0:
            return s + n
        # n successes of Bernoulli(p): n + NegBin(n, p) cycles
        return s + n + rng.negative_binomial(n, p)

    @staticmethod
    def _cell_arrivals(s, n, p, rng):
        """Shared tick stream for all inputs of one cell."""
        if p >= 1.0:
            return s + n
        smax = float(np.max(s))
        M = int(p * smax + n.max() + 20 + 5 * np.sqrt(p * smax + n.max() + 1))
        while True:
            pos = np.cumsum(rng.geometric(p, size=M))        # tick cycles (1-based)
            k0 = np.searchsorted(pos, s, side='right')       # ticks at or before s
            need = k0 + n - 1
            if need.max() < M:
                return pos[need].astype(float)
            M *= 2

    def encode(self, x, p, rng):
        t = np.full(self.n_src + self.n_cells, np.inf)
        late = lambda: float(self._edge_arrivals(np.array([0.0]), np.array([T_TICKS]), p, rng)[0])
        for i, b in enumerate(x):
            t[2 * i] = 0.0 if b else late()
            t[2 * i + 1] = late() if b else 0.0
        t[2 * self.n_bits_in] = 0.0
        return t

    def forward(self, x, p=1.0, rng=None, mode='edge'):
        rng = rng or np.random.default_rng(0)
        t = self.encode(x, p, rng)
        cause = np.zeros(self.n_cells, dtype=np.int64)
        for c in range(self.n_cells):
            s = t[self.src[c]]
            n = self.dly[c]
            a = (self._cell_arrivals(s, n, p, rng) if mode == 'cell'
                 else self._edge_arrivals(s, n, p, rng)).astype(float)
            order = np.lexsort((np.arange(len(a)), a))      # by time, then index
            j = order[self.theta[c] - 1]
            t[self.n_src + c] = a[j]
            cause[c] = j
        return t, cause

    def decide(self, t, y, p, margin=M_TICKS):
        tokens, ok = [], True
        for b, yb in enumerate(y):
            n1, n0 = self.out_nodes[2 * b], self.out_nodes[2 * b + 1]
            r, w = (n1, n0) if yb else (n0, n1)
            if not t[r] < t[w]:
                ok = False
            if (t[w] - t[r]) * p < margin:
                tokens.append((r, +1))   # g = +1 : make earlier
                tokens.append((w, -1))   # g = -1 : make later
        return ok, tokens

    def backward(self, cause, tokens):
        g = np.zeros(self.n_src + self.n_cells, dtype=np.int64)
        for node, v in tokens:
            g[node] += v
        for c in range(self.n_cells - 1, -1, -1):
            node = self.n_src + c
            gc = int(np.clip(g[node], -G_MAX, G_MAX))
            if gc == 0:
                continue
            j = cause[c]
            self.dly[c][j] = int(np.clip(self.dly[c][j] - gc, N_MIN, N_MAX))
            g[self.src[c][j]] += gc

    def accuracy(self, X, Y):
        hit = 0
        for x, y in zip(X, Y):
            t, _ = self.forward(x, 1.0)
            hit += self.decide(t, y, 1.0, margin=0)[0]
        return hit / len(X)


def p_schedule(ep, epochs, one_minus_p_hi=0.9, one_minus_p_lo=0.025):
    """Annealing: (1-p) decays geometrically -> jitter shrinks, p -> 1."""
    f = ep / max(1, epochs - 1)
    return 1.0 - one_minus_p_hi * (one_minus_p_lo / one_minus_p_hi) ** f


def train_int(net, X, Y, epochs=1500, mode='edge', rng=None, eval_every=5, schedule=None):
    rng = rng or np.random.default_rng(1)
    schedule = schedule or p_schedule
    idx = np.arange(len(X))
    acc = net.accuracy(X, Y)
    ep = -1
    for ep in range(epochs):
        p = schedule(ep, epochs)
        rng.shuffle(idx)
        for i in idx:
            t, cause = net.forward(X[i], p, rng, mode)
            ok, tokens = net.decide(t, Y[i], p)
            if tokens:
                net.backward(cause, tokens)
        if ep % eval_every == 0 or ep == epochs - 1:
            acc = net.accuracy(X, Y)
            if acc == 1.0:
                break
    return dict(acc=acc, epochs=ep + 1)
