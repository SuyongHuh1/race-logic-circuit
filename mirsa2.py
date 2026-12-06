"""Faithful port of the authors' S4NN reference code (github.com/SRKH/S4NN, same group) generalised to
multi-layer + the Mirsadeghi 2026 hardware constraints (T=15, Q5.7 weights).
tgt='code': correct target = tmin (reference code); 'paper': tmin - gamma (eq. 6).
Evaluation: 'tie_ok' (reference code: correct if label's time == min, ties count as correct),
'tie_v' (ties broken by membrane potential), 'first' (lowest index wins ties)."""
import numpy as np, sys, json
from numba import njit
from numba.typed import List
from sklearn.datasets import load_digits

def data(seed=20261129, binar=False):
    d = load_digits(); I = np.minimum(d.data, 15).astype(np.float64); y = d.target
    if binar: I = np.where(d.data > 7, 15.0, 0.0)
    rng = np.random.default_rng(seed); idx = rng.permutation(len(y))
    return I, y, idx[:500], idx[500:1524], idx[1524:]

def encode(I, T): return np.floor((15.0 - I) * T / 15.0).astype(np.int64)

@njit(cache=True)
def fwd(tin, W, th, T, dl=1):
    """first step t (< T) at which cumulative weight of inputs with time <= t exceeds th; fire at t+dl, cap T."""
    n_out, n_in = W.shape; tout = np.empty(n_out, np.int64); vat = np.empty(n_out)
    order = np.argsort(tin, kind='mergesort'); ts = tin[order]
    for j in range(n_out):
        V = 0.0; f = T; k = 0
        while k < n_in and ts[k] < T:
            t = ts[k]
            while k < n_in and ts[k] == t:
                V += W[j, order[k]]; k += 1
            if V > th: f = t + dl; break
        tout[j] = min(f, T); vat[j] = V
    return tout, vat

@njit(cache=True)
def quant(W, q, wmax):
    if q <= 0: return
    s = 1 << q
    for a in range(W.shape[0]):
        for b in range(W.shape[1]):
            W[a, b] = min(max(np.floor(W[a, b] * s + 0.5) / s, -wmax), wmax - 1.0 / s)

@njit(cache=True)
def train_epoch(tX, y, order, Ws, ths, T, lrs, gamma, lam, tgt_paper, q, wmax, dl, le, l1):
    L = len(Ws)
    for n in order:
        ts = List(); ts.append(tX[n])
        for l in range(L):
            to, _ = fwd(ts[l], Ws[l], ths[l], T, dl); ts.append(to)
        to = ts[L]; C = to.shape[0]; tmin = to.min(); tg = to.astype(np.float64).copy()
        if tmin == T:
            tg[:] = T; tg[y[n]] = T - gamma
        else:
            for j in range(C):
                if to[j] - tmin < gamma: tg[j] = min(tmin + gamma, T)
            tg[y[n]] = tmin - gamma if tgt_paper else tmin
        d = (tg - to) / T
        nr = np.abs(d).sum() if l1 else np.sqrt((d * d).sum())
        if nr > 0: d = d / nr
        for l in range(L - 1, -1, -1):
            W = Ws[l]; tin = ts[l]; tout = ts[l + 1]
            for j in range(W.shape[0]):
                for i in range(W.shape[1]):
                    if tin[i] < tout[j] or (le and tin[i] == tout[j]): W[j, i] -= lrs[l] * d[j]
                    W[j, i] -= lrs[l] * lam * W[j, i]
            quant(W, q, wmax)
            if l > 0:
                dh = np.zeros(W.shape[1])
                for j in range(W.shape[0]):
                    for i in range(W.shape[1]):
                        if tin[i] < tout[j] or (le and tin[i] == tout[j]): dh[i] += d[j] * W[j, i]
                nr = np.abs(dh).sum() if l1 else np.sqrt((dh * dh).sum())
                if nr > 0: dh = dh / nr
                d = dh

@njit(cache=True)
def evaluate(tX, y, Ws, ths, T, dl=1):
    """returns counts correct under (tie_ok, tie_v, first) and fraction of samples with a tie at the minimum."""
    L = len(Ws); c = np.zeros(3); ties = 0
    for n in range(tX.shape[0]):
        tin = tX[n]
        for l in range(L):
            to, v = fwd(tin, Ws[l], ths[l], T, dl); tin = to
        tmin = to.min()
        if tmin == T:
            p = np.argmax(v); ok = 1.0 if p == y[n] else 0.0
            c[0] += ok; c[1] += ok; c[2] += ok; continue
        nmin = 0
        for j in range(to.shape[0]):
            if to[j] == tmin: nmin += 1
        if nmin > 1: ties += 1
        if to[y[n]] == tmin: c[0] += 1
        best = -1
        for j in range(to.shape[0]):
            if to[j] == tmin and (best < 0 or v[j] > v[best]): best = j
        if best == y[n]: c[1] += 1
        if np.argmin(to) == y[n]: c[2] += 1
    return c / tX.shape[0], ties / tX.shape[0]

def run(seed=0, T=15, sizes=(64, 20, 20, 10), th=(10., 10., 10.), lr=(0.2, 0.2, 0.2), gamma=3, lam=1e-6,
        init=((0, 5), (0, 5), (0, 48)), epochs=100, tgt_paper=False, q=0, wmax=16.0, evalset='val', every=10, binar=False, dl=1, le=False, l1=False, split=None):
    I, y, te, tr, va = data(binar=binar); ev = {'val': va, 'test': te}[evalset]
    if split is not None:      # (split_seed): stratified 80/20 on the full set, used only for this baseline
        from sklearn.model_selection import train_test_split
        tr, ev = train_test_split(np.arange(len(y)), test_size=0.2, random_state=split, stratify=y)
    tX = encode(I, T); rng = np.random.default_rng(seed)
    Ws = List(); ths = List()
    for l in range(len(sizes) - 1):
        W = rng.uniform(init[l][0], init[l][1], (sizes[l + 1], sizes[l])); quant(W, q, wmax); Ws.append(W)
        ths.append(float(th[l]))
    lrs = np.array(lr, np.float64); hist = []
    for e in range(epochs):
        train_epoch(tX, y, rng.permutation(tr), Ws, ths, T, lrs, gamma, lam, tgt_paper, q, wmax, dl, le, l1)
        if (e + 1) % every == 0 or e == epochs - 1:
            a_tr, _ = evaluate(tX[tr], y[tr], Ws, ths, T, dl); a_ev, tie = evaluate(tX[ev], y[ev], Ws, ths, T, dl)
            hist.append(dict(ep=e + 1, tr=a_tr.round(4).tolist(), ev=a_ev.round(4).tolist(), ties=round(tie, 4)))
    return hist

if __name__ == '__main__':
    kw = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    for h in run(**kw): print(json.dumps(h))
