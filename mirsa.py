"""Re-implementation of Mirsadeghi et al. 2026 (arXiv 2604.23218): single-spike IF network,
spike-time backprop (S4NN-style), 64-20-20-10 on 8x8 digits.
Modes: T (time steps), weight quantization (Q5.7 -> step 1/128, range +-16), tie-break rule."""
import numpy as np, sys, json
from numba import njit
from sklearn.datasets import load_digits

def data(seed=20261129, binar=False):
    d = load_digits(); I = np.minimum(d.data, 15).astype(np.float64); y = d.target
    if binar: I = np.where(d.data > 7, 15.0, 0.0)
    rng = np.random.default_rng(seed); idx = rng.permutation(len(y))
    return I, y, idx[:500], idx[500:1524], idx[1524:]      # same split as ours: test, train, val

def encode(I, T):
    t = np.round((15.0 - I) / 15.0 * T).astype(np.int64)
    t[I == 0] = T + 1                                      # zero pixel: no spike inside window
    return t

@njit(cache=True)
def fwd(tin, W, th, T):
    n_out, n_in = W.shape; tout = np.empty(n_out, np.int64); vend = np.empty(n_out)
    silent = np.zeros(n_out, np.bool_)
    for j in range(n_out):
        V = 0.0; f = -1
        for t in range(T + 1):
            for i in range(n_in):
                if tin[i] == t: V += W[j, i]
            if V >= th[j]: f = t; break
        vend[j] = V
        if f < 0: tout[j] = T; silent[j] = True
        else: tout[j] = f
    return tout, silent, vend

@njit(cache=True)
def quant(W, q):
    if q <= 0: return W
    s = 1 << q
    for a in range(W.shape[0]):
        for b in range(W.shape[1]):
            v = np.round(W[a, b] * s) / s
            W[a, b] = min(max(v, -16.0), 16.0 - 1.0 / s)
    return W

@njit(cache=True)
def train_epoch(tX, y, order, Ws, ths, T, lr, gamma, q, lam, hlr):
    L = len(Ws)
    for n in order:
        ts = [tX[n]]; sil = []
        for l in range(L):
            tin = ts[-1].copy()
            if l > 0:
                for i in range(tin.shape[0]):
                    if sil[l - 1][i]: tin[i] = T + 1      # silent hidden neurons do not spike forward
            to, s, _ = fwd(tin, Ws[l], ths[l], T); ts[-1] = tin; ts.append(to); sil.append(s)
        to = ts[-1]; C = to.shape[0]
        tmin = to.min()
        tgt = np.empty(C)
        allsil = True
        for j in range(C):
            if not sil[-1][j]: allsil = False
        for j in range(C):
            if allsil: tgt[j] = T - gamma if j == y[n] else T
            elif j == y[n]: tgt[j] = tmin - gamma
            elif to[j] < tmin + gamma: tgt[j] = tmin + gamma
            else: tgt[j] = to[j]
        d = np.empty(C)
        for j in range(C): d[j] = -(tgt[j] - to[j]) / T
        nrm = np.sqrt((d * d).sum())
        if nrm > 0: d /= nrm
        for l in range(L - 1, -1, -1):
            W = Ws[l]; tin = ts[l]; tout = ts[l + 1]
            # backprop to previous layer (before update)
            if l > 0:
                dp = np.zeros(W.shape[1])
                for i in range(W.shape[1]):
                    for j in range(W.shape[0]):
                        if tin[i] <= tout[j]: dp[i] += d[j] * W[j, i]
                nr = np.sqrt((dp * dp).sum())
                if nr > 0: dp /= nr
            for j in range(W.shape[0]):
                for i in range(W.shape[1]):
                    if tin[i] <= tout[j]: W[j, i] += (lr if l == L - 1 else lr * hlr) * d[j]
                    W[j, i] -= lam * W[j, i]
            quant(W, q)
            if l > 0: d = dp
    return Ws

@njit(cache=True)
def predict(tX, Ws, ths, T, tie):
    N = tX.shape[0]; P = np.empty(N, np.int64); L = len(Ws)
    for n in range(N):
        tin = tX[n].copy()
        for l in range(L):
            to, s, v = fwd(tin, Ws[l], ths[l], T)
            if l < L - 1:
                tin = to.copy()
                for i in range(to.shape[0]):
                    if s[i]: tin[i] = T + 1
        best = -1
        for j in range(to.shape[0]):
            if s[j]: continue
            if best < 0 or to[j] < to[best] or (tie == 1 and to[j] == to[best] and v[j] > v[best]): best = j
        if best < 0: best = np.argmax(v)
        P[n] = best
    return P

def run(seed=0, T=15, sizes=(64, 20, 20, 10), th=(10., 10., 10.), lr=0.05, gamma=3, q=7, lam=0.0,
        epochs=100, init=(0., 1.), binar=False, evalset='val', train_on=None, eval_idx=None, tie=1, lr_decay=1.0, hlr=1.0):
    I, y, te, tr, va = data(binar=binar)
    if train_on is not None: tr = train_on
    ev = {'val': va, 'test': te}[evalset] if eval_idx is None else eval_idx
    tX = encode(I, T); rng = np.random.default_rng(seed)
    from numba.typed import List
    Ws = List(); ths = List()
    for l in range(len(sizes) - 1):
        W = rng.uniform(init[0], init[1], (sizes[l + 1], sizes[l])); Ws.append(quant(W, q))
        ths.append(np.full(sizes[l + 1], th[l]))
    best = (0, 0); hist = []
    for e in range(epochs):
        train_epoch(tX, y, rng.permutation(tr), Ws, ths, T, lr * lr_decay ** e, gamma, q, lam, hlr)
        if (e + 1) % 10 == 0 or e == epochs - 1:
            a_tr = (predict(tX[tr], Ws, ths, T, tie) == y[tr]).mean()
            a_ev = (predict(tX[ev], Ws, ths, T, tie) == y[ev]).mean()
            hist.append((e + 1, float(a_tr), float(a_ev)))
    a_ev_strict = (predict(tX[ev], Ws, ths, T, 0) == y[ev]).mean()
    return dict(final_train=hist[-1][1], final_eval=hist[-1][2], strict_tie=float(a_ev_strict),
                best_eval=max(h[2] for h in hist), hist=hist)

if __name__ == '__main__':
    kw = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(run(**kw)))
