"""RTL golden model (bit-exact target for the Verilog).

Cycle convention (identical in RTL):
  * frame: cycle 0 = early inputs and bias fire; late rail fires at cycle T=40
  * edge (src -> cell c, slot e): sees its source fire at cycle s, loads
    D = n + (r_e & MASK), and its arrival flag A rises at cycle s + D (n >= 2)
  * cell fires (combinationally) in the cycle its theta-th arrival happens;
    cause = theta-th arrival ordered by (cycle, slot index)  (priority encoder)
  * randomness: each cell owns a xorshift32 register, stepped ONCE at the
    start of every frame (train and eval). slot e uses bits [5e+4:5e].
  * MASK = 2^k - 1, k from a fixed per-epoch schedule; eval frames use k=0
  * decision: per output bit, tokens if t_wrong - t_right < M (6 cycles)
  * backward: reverse topological sweep, g saturates to +-7,
    n <- clip(n - g, 2, 200) on the latched slot, g added to its source cell
Pattern order: sequential through the ROM (no shuffling) unless order='shuffle'.
"""
import numpy as np
import os as _os
EVM = int(_os.environ.get('EVM', '0'))   # v2 eval margin in cycles; 0 = legacy
from racesim import RaceNet

N_MIN, N_MAX, T_LATE, MARGIN, G_MAX = int(_os.environ.get('NMIN', 2)), int(_os.environ.get('NMAX', 200)), int(_os.environ.get('TLATE', 40)), int(_os.environ.get('MARGIN', 6)), int(_os.environ.get('GMAX', 7))   # v3 tuning overrides via env (v1.5: NMIN, MARGIN)
_KSUB, _KCAP = int(_os.environ.get('KSUB', 0)), int(_os.environ.get('KCAP', 99))   # v1.5 jitter-bit shift/cap, applied in train_hw only   # v3 tuning overrides via env
M32 = 0xFFFFFFFF


def xorshift32(x):
    x ^= (x << 13) & M32
    x ^= (x >> 17)
    x ^= (x << 5) & M32
    return x & M32


def k_schedule(ep, epochs):
    s0, s1 = float(_os.environ.get('SIG0', 8.0)), float(_os.environ.get('SIG1', 1.0))   # v3 tuning overrides
    f = ep / max(1, epochs - 1)
    sig = s0 + (s1 - s0) * f if _os.environ.get('SIGSHAPE') == 'lin' else s0 * (s1 / s0) ** f   # v3/3-3: cooling shape option
    K = sig * np.sqrt(12.0)
    return int(round(np.log2(K + 1)))


class GoldenNet:
    def __init__(self, n_in, n_out, layers, fan_in=6, theta_choices=None, seed=0,
                 n_init=(20, 60), rand='xorshift', out_fan_in=None, out_theta=None, skip=True, disjoint_out=False):
        if theta_choices is None:   # v3/S5: env THETA overrides the default hidden theta set
            theta_choices = tuple(int(v) for v in _os.environ.get('THETA', '1,2,3').split(','))
        base = RaceNet(n_in, n_out, layers, fan_in=fan_in, p_inh=0.0,
                       theta_choices=theta_choices, seed=seed, out_fan_in=out_fan_in,
                       out_theta=out_theta, skip=skip)
        rng = np.random.default_rng(seed + 7)
        self.n_bits_in, self.n_bits_out = n_in, n_out
        self.n_src, self.n_cells = base.n_src, base.n_cells
        self.src = [s.astype(int) for s in base.src]
        self.theta = list(base.theta)
        self.out_nodes = base.out_nodes
        self.layer_nodes = base.layer_nodes
        if disjoint_out == 'all':   # every output cell gets its own parents (reuse only when the layer runs out)
            drng = np.random.default_rng(seed + 55)
            prev = list(self.layer_nodes[-2]); pool = []
            for o in self.out_nodes:
                c = o - self.n_src; k = len(self.src[c]); pick = []
                while len(pick) < k:
                    if not pool: pool = [p for p in drng.permutation(prev).tolist()]
                    p = pool.pop()
                    if p not in pick: pick.append(p)
                self.src[c] = np.array(pick).astype(int)
        elif disjoint_out:   # v1.3: the two rails of an output bit share no parent
            drng = np.random.default_rng(seed + 55)
            prev = list(self.layer_nodes[-2])
            for b in range(n_out):
                c1, c0 = self.out_nodes[2 * b] - self.n_src, self.out_nodes[2 * b + 1] - self.n_src
                pool = [p for p in prev if p not in set(self.src[c1].tolist())]
                self.src[c0] = np.array(drng.choice(pool, size=len(self.src[c0]), replace=False)).astype(int)
        self.dly = [rng.integers(n_init[0], n_init[1] + 1, size=len(s)).astype(int) for s in self.src]
        self.rand = rand
        # per-cell xorshift seeds (non-zero)
        self.xs = [int((0x9E3779B9 * (c + 1) + 0x7F4A7C15 * (seed + 1)) & M32) or 1
                   for c in range(self.n_cells)]
        # second xorshift per cell: supplies slots 6..11 for cells with fan-in > 6
        self.xs2 = [int((0x85EBCA6B * (c + 1) + 0xC2B2AE35 * (seed + 1)) & M32) or 1
                    for c in range(self.n_cells)]
        self.np_rng = np.random.default_rng(seed + 999)
        self.frames = 0

    # ---------------- forward ----------------
    def step_rng(self):
        self.xs = [xorshift32(x) for x in self.xs]
        self.xs2 = [xorshift32(x) for x in self.xs2]
        self.frames += 1

    def slot_rand(self, c, e):
        if self.rand == 'xorshift':
            if _os.environ.get('RSHARED') == '1':   # v3: one slice per cell shared by all slots
                return self.xs[c] & 31
            if e < 6:
                return (self.xs[c] >> (5 * e)) & 31
            return (self.xs2[c] >> (5 * (e - 6))) & 31
        return int(self.np_rng.integers(0, 32))

    def encode(self, x):
        t = np.full(self.n_src + self.n_cells, np.inf)
        for i, b in enumerate(x):
            b = int(b)
            if b >= 100000:            # graded input: code = 100000 + g*100 + L (L in 0..15), as fasthw
                g, L = (b - 100000) // 100, (b - 100000) % 100
                t[2 * i] = g * (15 - L); t[2 * i + 1] = g * L
            else:
                t[2 * i] = 0 if b else T_LATE
                t[2 * i + 1] = T_LATE if b else 0
        t[2 * self.n_bits_in] = 0
        return t

    def forward(self, x, k):
        """One frame. Returns cell fire cycles (array over all nodes), causes,
        and per-edge arrival cycles (for RTL comparison)."""
        self.step_rng()
        mask = (1 << k) - 1
        t = self.encode(x)
        cause = np.zeros(self.n_cells, dtype=int)
        arr_all = []
        for c in range(self.n_cells):
            s = t[self.src[c]]
            r = np.array([self.slot_rand(c, e) & mask for e in range(len(s))])
            a = s + self.dly[c] + r
            order = np.lexsort((np.arange(len(a)), a))
            j = order[self.theta[c] - 1]
            t[self.n_src + c] = a[j]
            cause[c] = j
            arr_all.append(a.astype(int))
        return t.astype(int), cause, arr_all

    def decide(self, t, y, margin):
        tokens, ok = [], True
        for b, yb in enumerate(y):
            n1, n0 = self.out_nodes[2 * b], self.out_nodes[2 * b + 1]
            r, w = (n1, n0) if yb else (n0, n1)
            if (EVM == 0 and not t[r] < t[w]) or (EVM > 0 and t[w] - t[r] < EVM):
                ok = False
            if t[w] - t[r] < margin:
                tokens += [(r, +1), (w, -1)]
        return ok, tokens

    def backward(self, cause, tokens):
        g = np.zeros(self.n_src + self.n_cells, dtype=int)
        for node, v in tokens:
            g[node] += v
        for c in range(self.n_cells - 1, -1, -1):
            gc = int(np.clip(g[self.n_src + c], -G_MAX, G_MAX))
            if gc == 0:
                continue
            j = cause[c]
            self.dly[c][j] = int(np.clip(self.dly[c][j] - gc, N_MIN, N_MAX))
            g[self.src[c][j]] += gc

    def accuracy(self, X, Y):
        hit = 0
        for x, y in zip(X, Y):
            t, _, _ = self.forward(x, 0)
            hit += self.decide(t, y, 0)[0]
        return hit / len(X)


def train_golden(net, X, Y, epochs=1500, eval_every=5, order='seq', seed=0, log=None):
    idx = np.arange(len(X))
    prng = np.random.default_rng(seed + 100)
    acc, ep = 0.0, -1
    for ep in range(epochs):
        k = k_schedule(ep, epochs)
        if order == 'shuffle':
            prng.shuffle(idx)
        elif order == 'stride':   # hardware-cheap: random start + random odd stride (N = 2^m)
            N = len(X); st = int(prng.integers(0, N)); sd = 2 * int(prng.integers(0, N // 2)) + 1
            idx = np.array([(st + sd * j) % N for j in range(N)])
        for i in idx:
            t, cause, _ = net.forward(X[i], k)
            ok, tokens = net.decide(t, Y[i], MARGIN)
            if tokens:
                net.backward(cause, tokens)
            if log is not None:
                log.append((ep, int(i), k, [d.copy() for d in net.dly]))
        if ep % eval_every == 0 or ep == epochs - 1:
            acc = net.accuracy(X, Y)
            if acc == 1.0:
                break
    return dict(acc=acc, epochs=ep + 1)


# ---------------------------------------------------------------------------
# Hardware-exact training loop (P2 target)
#   * global xorshift32 (seed GSEED) stepped once per epoch:
#       st = x & (N-1), sd = 2*((x >> 8) & (N/2 - 1)) + 1, pattern j = (st + sd*j) mod N
#   * k per epoch from k_schedule (stored as a table in hardware)
#   * eval every EVAL_EVERY epochs (and last epoch): patterns 0..N-1, mask 0,
#     stop when all correct
#   * backward accumulators are 10-bit signed; an overflow raises (never expected)
# ---------------------------------------------------------------------------
GSEED = 0x2545F491
ACC_MAX = 511


def backward_checked(net, cause, tokens):
    g = np.zeros(net.n_src + net.n_cells, dtype=int)
    for node, v in tokens:
        g[node] += v
    for c in range(net.n_cells - 1, -1, -1):
        gv = int(g[net.n_src + c])
        assert -ACC_MAX - 1 <= gv <= ACC_MAX, 'accumulator overflow'
        gc = int(np.clip(gv, -G_MAX, G_MAX))
        if gc == 0:
            continue
        j = cause[c]
        net.dly[c][j] = int(np.clip(net.dly[c][j] - gc, N_MIN, N_MAX))
        g[net.src[c][j]] += gc


def k_table(epochs):
    return [k_schedule(ep, epochs) for ep in range(epochs)]


def train_hw(net, X, Y, epochs=1500, eval_every=5, log_delays=False):
    N = len(X)
    assert N & (N - 1) == 0, 'pattern count must be a power of two'
    gx = GSEED
    V3S = _os.environ.get('V3SLEEP') == '1'; WK = int(_os.environ.get('WAKEK', 1)); SK = int(_os.environ.get('SLEEPK', 5)); SLE = int(_os.environ.get('SLEND', 50))
    ks = [WK] * epochs if V3S else [min(max(k - _KSUB, 0), _KCAP) for k in k_table(epochs)]
    dlog, alog = [], []; petok = 0; sptr = 0
    for ep in range(epochs):
        gx = xorshift32(gx)
        st = gx & (N - 1)
        sd = 2 * ((gx >> 8) & (N // 2 - 1)) + 1 if N > 1 else 1
        nsf = petok if (V3S and ep < epochs - SLE) else 0; etok = 0
        for j in range(N + nsf):
            if j >= N:
                i = sptr; sptr = (sptr + 1) % N; kk = SK
            else:
                i = j if _os.environ.get('ORDER') == '1' else (st + sd * j) % N   # v3: sequential order option
                kk = ks[ep]
            t, cause, _ = net.forward(X[i], kk)
            ok, tokens = net.decide(t, Y[i], MARGIN)
            if tokens:
                if j < N: etok += 1
                backward_checked(net, cause, tokens)
            if log_delays:
                dlog.append(np.concatenate(net.dly).copy())
        petok = etok
        if ep % eval_every == 0 or ep == epochs - 1:
            acc_hits = 0
            for x, y in zip(X, Y):
                t, _, _ = net.forward(x, 0)
                acc_hits += net.decide(t, y, 0)[0]
            alog.append((ep, acc_hits))
            if acc_hits == N:
                break
    return dict(acc=alog[-1][1] / N, epochs=ep + 1, dlog=dlog, alog=alog)
