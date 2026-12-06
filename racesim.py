"""
Race-cell substrate simulator (Stage 1).

Values are arrival times. Each cell fires at the theta-th excitatory arrival
unless an inhibitory arrival comes strictly earlier (veto -> never fires).
Each cell latches which input caused its firing (the theta-th arrival) or
which inhibitor vetoed it. Learning = send "earlier"/"later" tokens backward
along latched causes; each token shifts exactly the latched edge's delay.

In min-plus algebra d t_out / d d_e = 1 for edges on the causal chain and 0
elsewhere (a.e.), so the token rule is the exact subgradient for fired cells.
"""
import numpy as np

INF = np.inf


class RaceNet:
    def __init__(self, n_bits_in, n_bits_out, layers, fan_in=4, p_inh=0.3,
                 theta_choices=(1, 2), d_init=(1.0, 3.0), d_lim=(0.1, 10.0),
                 skip=True, seed=0, encoding='latency', T_late=2.0,
                 out_fan_in=None, out_theta=None):
        rng = np.random.default_rng(seed)
        self.encoding, self.T_late = encoding, T_late
        self.rng = rng
        self.n_bits_in, self.n_bits_out = n_bits_in, n_bits_out
        self.n_src = 2 * n_bits_in + 1          # dual-rail inputs + bias
        self.d_lim = d_lim
        # cell layout
        self.layer_of = []
        sizes = list(layers) + [2 * n_bits_out]  # last layer = output rails
        self.n_cells = sum(sizes)
        self.src, self.dly, self.inh, self.theta = [], [], [], []
        self.pool = []
        self.d_init = d_init
        avail = list(range(self.n_src))          # nodes usable as inputs
        prev = list(range(self.n_src))
        node = self.n_src
        self.layer_nodes = []
        for L, sz in enumerate(sizes):
            this = []
            pool = avail if skip else prev
            is_out = (L == len(sizes) - 1)
            for _ in range(sz):
                fi = out_fan_in if (is_out and out_fan_in) else fan_in
                k = min(fi, len(pool))
                s = rng.choice(pool, size=k, replace=False)
                th = (out_theta if (is_out and out_theta)
                      else int(rng.choice(theta_choices)))
                inh = rng.random(k) < p_inh
                # guarantee enough excitatory inputs
                if (~inh).sum() < th:
                    inh[:] = False
                    inh[rng.choice(k, size=max(0, k - th), replace=False)] = (
                        rng.random(max(0, k - th)) < p_inh)
                self.pool.append(list(pool))
                self.src.append(np.array(s, dtype=int))
                self.dly.append(rng.uniform(*d_init, size=k))
                self.inh.append(inh)
                self.theta.append(th)
                this.append(node)
                node += 1
            self.layer_nodes.append(this)
            avail = avail + this
            prev = this
        self.out_nodes = self.layer_nodes[-1]   # [Y1_b0, Y0_b0, Y1_b1, ...]

    # ---------------- forward ----------------
    def encode(self, x_bits):
        t = np.full(self.n_src + self.n_cells, INF)
        late = INF if self.encoding == 'event' else self.T_late
        for i, b in enumerate(x_bits):
            t[2 * i] = 0.0 if b else late       # rail "1"
            t[2 * i + 1] = late if b else 0.0   # rail "0"
        t[2 * self.n_bits_in] = 0.0            # bias
        return t

    def forward(self, x_bits, jitter=0.0, rng=None):
        rng = rng or self.rng
        t = self.encode(x_bits)
        cause = [None] * self.n_cells   # ('fire', j) | ('veto', k) | ('starve', None)
        self._arr = [None] * self.n_cells
        for c in range(self.n_cells):
            node = self.n_src + c
            a = t[self.src[c]] + self.dly[c]
            if jitter > 0:
                a = a + rng.normal(0.0, jitter, size=a.shape)
            self._arr[c] = a
            exc = np.where(~self.inh[c] & np.isfinite(a))[0]
            th = self.theta[c]
            if len(exc) < th:
                cause[c] = ('starve', None)
                continue
            order = exc[np.argsort(a[exc], kind='stable')]
            j = order[th - 1]
            tf = a[j]
            inh_idx = np.where(self.inh[c] & np.isfinite(a))[0]
            if len(inh_idx):
                k = inh_idx[np.argmin(a[inh_idx])]
                if a[k] < tf:
                    cause[c] = ('veto', k)
                    continue
            t[node] = tf
            cause[c] = ('fire', j)
        return t, cause

    # ---------------- backward (token) ----------------
    def token_edges(self, node, direction, cause, edges, starve_rule=False,
                    depth=0):
        """Collect (cell, edge, sign) updates for a token entering `node`.
        direction -1 = make earlier, +1 = make later."""
        if node < self.n_src or depth > 1000:
            return
        c = node - self.n_src
        kind, j = cause[c]
        if kind == 'fire':
            edges.append((c, j, direction))
            self.token_edges(self.src[c][j], direction, cause, edges,
                             starve_rule, depth + 1)
        elif kind == 'veto' and direction < 0:
            edges.append((c, j, +1))   # delay the vetoing inhibitor
            self.token_edges(self.src[c][j], +1, cause, edges,
                             starve_rule, depth + 1)
        elif kind == 'starve' and direction < 0 and starve_rule:
            # surrogate: try to wake one silent excitatory source
            cand = [e for e in range(len(self.src[c]))
                    if not self.inh[c][e]]
            if cand:
                e = cand[self.rng.integers(len(cand))]
                edges.append((c, e, -1))
                self.token_edges(self.src[c][e], -1, cause, edges,
                                 starve_rule, depth + 1)

    def backward_stdp(self, t, cause, tokens, tau_plus, tau_minus, lam, eta):
        """Asymmetric (STDP-shaped) token rule.
        pre-before-post inputs (a_e <= t_fire): delay -= eta*g*w+  (and the
            token is propagated upstream through them, as in backprop)
        post-before-pre inputs (a_e > t_fire):  delay += eta*g*lam*w-
            (local only; not propagated)
        g = dL/dt_fire (+1 'should be earlier', -1 'should be later').
        lam=0, tau_plus->0 recovers the exact min-plus subgradient."""
        g = np.zeros(self.n_src + self.n_cells)
        for node, d in tokens:
            g[node] += -d
        for c in range(self.n_cells - 1, -1, -1):
            node = self.n_src + c
            gc = g[node]
            if gc == 0.0:
                continue
            kind, j = cause[c]
            if kind != 'fire':
                if kind == 'veto' and gc > 0:
                    self.dly[c][j] = np.clip(self.dly[c][j] + eta * gc, *self.d_lim)
                    g[self.src[c][j]] -= gc
                continue
            a = self._arr[c]
            tf = a[j]
            fin = ~self.inh[c] & np.isfinite(a)
            pre = np.where(fin & (a <= tf))[0]
            post = np.where(fin & (a > tf))[0]
            if tau_plus <= 0:
                wp = {j: 1.0}
            else:
                w = np.exp(-(tf - a[pre]) / tau_plus)
                w /= w.sum()
                wp = dict(zip(pre, w))
            dd = np.zeros(len(a))
            for e, w in wp.items():
                dd[e] -= gc * w
                g[self.src[c][e]] += gc * w
            if lam > 0 and len(post):
                dd[post] += gc * lam * np.exp(-(a[post] - tf) / tau_minus)
            self.dly[c] = np.clip(self.dly[c] + eta * dd, *self.d_lim)

    def backward_window(self, t, cause, tokens, tau, eta, jitter_a=None):
        """STDP-window credit: a fired cell passes its token to every
        excitatory input in proportion to exp(-|a_e - t_fire| / tau).
        tau -> 0 recovers the exact min-plus subgradient (single latch).
        Reverse topological sweep (cells are stored in topological order)."""
        g = np.zeros(self.n_src + self.n_cells)
        for node, d in tokens:          # d = dL/dt sign: -1 earlier, +1 later
            g[node] += -d               # g = dL/dt ; 'earlier' token -> +1
        upd = []
        for c in range(self.n_cells - 1, -1, -1):
            node = self.n_src + c
            gc = g[node]
            if gc == 0.0:
                continue
            kind, j = cause[c]
            if kind != 'fire':
                if kind == 'veto' and gc > 0:   # want earlier: delay inhibitor
                    upd.append((c, j, gc))      # d += eta*gc
                    g[self.src[c][j]] -= gc
                continue
            a = self._arr[c]
            exc = np.where(~self.inh[c] & np.isfinite(a))[0]
            if tau <= 0:
                w = np.zeros(len(a)); w[j] = 1.0
            else:
                w = np.zeros(len(a))
                w[exc] = np.exp(-np.abs(a[exc] - t[node]) / tau)
                w /= w.sum()
            for e in np.nonzero(w)[0]:
                upd.append((c, e, -gc * w[e]))  # d -= eta*gc*w
                g[self.src[c][e]] += gc * w[e]
        for c, e, s in upd:
            self.dly[c][e] = np.clip(self.dly[c][e] + eta * s, *self.d_lim)
        return upd

    def apply(self, edges, eta):
        for c, j, s in edges:
            self.dly[c][j] = np.clip(self.dly[c][j] + s * eta, *self.d_lim)

    # ---------------- task-level helpers ----------------
    def decide(self, t, y_bits, margin):
        """Return (correct_all, list of (node, direction) tokens)."""
        tokens, ok = [], True
        for b, y in enumerate(y_bits):
            n1, n0 = self.out_nodes[2 * b], self.out_nodes[2 * b + 1]
            right, wrong = (n1, n0) if y else (n0, n1)
            tr, tw = t[right], t[wrong]
            if not (tr < tw):
                ok = False
            if np.isinf(tr):
                tokens.append((right, -1))
                if np.isfinite(tw):
                    tokens.append((wrong, +1))
            elif np.isfinite(tw) and tw - tr < margin:
                tokens.append((right, -1))
                tokens.append((wrong, +1))
        return ok, tokens

    def accuracy(self, X, Y, jitter=0.0, rng=None):
        hits = 0
        for x, y in zip(X, Y):
            t, _ = self.forward(x, jitter, rng)
            ok, _ = self.decide(t, y, 0.0)
            hits += ok
        return hits / len(X)

    def n_edges(self):
        return sum(len(s) for s in self.src)


# ---------------- tasks ----------------
def bits(v, n):
    return [(v >> i) & 1 for i in range(n)]


def task(name):
    if name == 'xor':
        X = [bits(v, 2) for v in range(4)]
        Y = [[x[0] ^ x[1]] for x in X]
    elif name.startswith('parity'):
        n = int(name[6:])
        X = [bits(v, n) for v in range(2 ** n)]
        Y = [[sum(x) % 2] for x in X]
    elif name.startswith('adder'):
        n = int(name[5:])
        X, Y = [], []
        for a in range(2 ** n):
            for b in range(2 ** n):
                X.append(bits(a, n) + bits(b, n))
                Y.append(bits(a + b, n + 1))
    else:
        raise ValueError(name)
    return X, Y


def train(net, X, Y, epochs=300, eta=0.05, margin=0.3, jitter_train=0.0,
          starve_rule=True, rng=None, log_every=1, fidelity_probe=None,
          tau=0.0, stdp=None, jitter_end=None):
    rng = rng or np.random.default_rng(1)
    hist = []
    idx = np.arange(len(X))
    for ep in range(epochs):
        rng.shuffle(idx)
        if jitter_end is None:
            jit = jitter_train
        else:  # geometric annealing of the exploration noise
            jit = jitter_train * (jitter_end / jitter_train) ** (ep / max(1, epochs - 1))
        for i in idx:
            t, cause = net.forward(X[i], jit, rng)
            ok, tokens = net.decide(t, Y[i], margin)
            if not tokens:
                continue
            if stdp is not None:
                net.backward_stdp(t, cause, tokens, eta=eta, **stdp)
            elif tau > 0:
                net.backward_window(t, cause, tokens, tau, eta)
            else:
                edges = []
                for node, d in tokens:
                    net.token_edges(node, d, cause, edges, starve_rule)
                net.apply(edges, eta)
        if ep % log_every == 0 or ep == epochs - 1:
            acc = net.accuracy(X, Y)
            rec = {'epoch': ep, 'acc': acc}
            if fidelity_probe is not None:
                rec['fid'] = fidelity_probe(net)
            hist.append(rec)
            if acc == 1.0:
                # check margin-robust: stop when clean accuracy is perfect
                break
    return hist
