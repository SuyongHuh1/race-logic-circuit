"""S2 baselines on the 8+8-bit logic tasks (same split as s1/logic88.py: rng 20261218, train 3,277 / dev 3,277 / test rest).
Parameter counts matched to race edge counts. Inputs: 16 bits as +-1. One output unit (target 0/1).

Methods (layer of the comparison):
  A  mlp      : 2 hidden tanh layers (equal width), real weights, backprop, Adam, BCE.
  A  logreg   : logistic regression (linearity index).
  B  tree     : decision tree (max leaves matched to parameter budget).
  (all C nets: a constant +1 unit at the input and at each hidden layer = bias; fixed 12-18 after the no-bias version could not represent even functions)
  C  fa7      : feedback alignment, 7-bit integer weights (-63..63), +-1 sign update where |dW| > thr.
  C  drtp     : direct random target projection (Frenkel 2021), real weights, SGD.
  C  drtp7    : DRTP with 7-bit integer weights and +-1 sign update where |dW| > thr.
  C  stellar  : STELLAR-style, fully on chip: fixed random 7-bit first layer, sign activations,
                second layer trained by sign/threshold +-1 pulses: dw_j = -sign(e)*sign(h_j) when |e| > thr.
  C  stellarM : STELLAR-style mixed: first layer trained off-chip by backprop (real MLP, same train split), then quantized
                to 7 bits and fixed; second layer as in 'stellar'.
Hyperparameters come from a small grid chosen on the dev split (see grid()). Test rows are never used here.
Usage: python3 s2/baselines.py <method> <edges> <tasks,comma> <seeds,comma> <hp_json> <out.jsonl> [split=dev]"""
import sys, json, hashlib, numpy as np
SPLIT_SEED = 20261218; NTR = NDEV = 3277
A = np.arange(65536) & 255; B = np.arange(65536) >> 8
X01 = np.concatenate([(A[:, None] >> np.arange(8)) & 1, (B[:, None] >> np.arange(8)) & 1], 1).astype(np.int64)
XS = (2.0 * X01 - 1.0)
S = A + B
TASKS = {'CMP': A > B, 'C8': S >= 256, 'MAJ': X01.sum(1) >= 8, 'S4': (S >> 4) & 1, 'S7': (S >> 7) & 1,
         'PAR4': (X01[:, 0] ^ X01[:, 1] ^ X01[:, 8] ^ X01[:, 9]), 'XOR2': X01[:, 0] ^ X01[:, 8]}
for _k in range(8): TASKS[f'S{_k}'] = (S >> _k) & 1
_ord = [i // 2 + 8 * (i % 2) for i in range(16)]
for _n in (2, 3, 4, 6, 8, 12, 16): TASKS[f'P{_n}'] = np.bitwise_xor.reduce(X01[:, _ord[:_n]], axis=1)
perm = np.random.default_rng(SPLIT_SEED).permutation(65536); TR = np.sort(perm[:NTR]); DEV = np.sort(perm[NTR:NTR + NDEV])
SPLIT_HASH = hashlib.sha256(np.concatenate([TR, DEV]).tobytes()).hexdigest()[:12]
NIN = 16

def width2(E):   # two equal hidden layers: 16h + h + h*h + h + h + 1 ~ E
    return max(2, int(round((-19 + np.sqrt(19 ** 2 + 4 * (E - 1))) / 2)))
def width1(E):   # one hidden layer: 17h + h + 1 ~ E
    return max(2, int(round((E - 1) / 18)))
def nparams2(h): return 17 * h + h * h + h + h + 1
def nparams1(h): return 17 * h + h + 1
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))

def mlp(E, Xtr, ytr, Xev, rng, hp):
    h = width2(E); lr, ep, bs = hp.get('lr', 3e-3), hp.get('epochs', 200), hp.get('bs', 64)
    Ws = [rng.normal(0, 1 / np.sqrt(NIN), (NIN, h)), rng.normal(0, 1 / np.sqrt(h), (h, h)), rng.normal(0, 1 / np.sqrt(h), (h, 1))]
    bs_ = [np.zeros(h), np.zeros(h), np.zeros(1)]; P = Ws + bs_
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0
    for e in range(ep):
        idx = rng.permutation(len(Xtr))
        for k in range(0, len(idx), bs):
            b = idx[k:k + bs]; x = Xtr[b]; y = ytr[b][:, None]
            a1 = np.tanh(x @ Ws[0] + bs_[0]); a2 = np.tanh(a1 @ Ws[1] + bs_[1]); o = sig(a2 @ Ws[2] + bs_[2])
            d3 = (o - y) / len(b); g2 = a2.T @ d3; d2 = (d3 @ Ws[2].T) * (1 - a2 ** 2); g1 = a1.T @ d2; d1 = (d2 @ Ws[1].T) * (1 - a1 ** 2); g0 = x.T @ d1
            G = [g0, g1, g2, d1.sum(0), d2.sum(0), d3.sum(0)]; t += 1
            for i in range(6):
                m[i] = .9 * m[i] + .1 * G[i]; v[i] = .999 * v[i] + .001 * G[i] ** 2
                P[i] -= lr * (m[i] / (1 - .9 ** t)) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-8)
    f = lambda Z: (sig(np.tanh(np.tanh(Z @ Ws[0] + bs_[0]) @ Ws[1] + bs_[1]) @ Ws[2] + bs_[2])[:, 0] > .5).astype(int)
    return f, nparams2(h), (Ws, bs_)

def logreg(E, Xtr, ytr, Xev, rng, hp):
    from sklearn.linear_model import LogisticRegression
    c = LogisticRegression(C=hp.get('C', 1.0), max_iter=2000).fit(Xtr, ytr)
    return (lambda Z: c.predict(Z)), NIN + 1, None

def tree(E, Xtr, ytr, Xev, rng, hp):
    from sklearn.tree import DecisionTreeClassifier
    # a node stores feature + threshold (+ leaf value): ~3 parameters per leaf
    c = DecisionTreeClassifier(max_leaf_nodes=max(2, E // 3), random_state=int(rng.integers(1 << 30))).fit(Xtr, ytr)
    return (lambda Z: c.predict(Z)), 3 * c.get_n_leaves(), None

Q = 63  # 7-bit signed weights
def q7(W, scale): return np.clip(np.round(W / scale), -Q, Q).astype(np.int64)

def local2(E, Xtr, ytr, Xev, rng, hp, mode):
    """Two hidden layers; mode in fa7, drtp, drtp7. Hidden activation: hard tanh. Output: sigmoid."""
    h = width2(E); ep, bs = hp.get('epochs', 200), hp.get('bs', 32); lr = hp.get('lr', 0.01); thr = hp.get('thr', 0.0)
    integer = mode in ('fa7', 'drtp7')
    # bias: a constant +1 is appended to the input and to each hidden layer's output (the race net has a bias source firing at t=0)
    Wr = [rng.normal(0, 1 / np.sqrt(NIN + 1), (NIN + 1, h)), rng.normal(0, 1 / np.sqrt(h + 1), (h + 1, h)), rng.normal(0, 1 / np.sqrt(h + 1), (h + 1, 1))]
    sc = [np.abs(w).max() / Q for w in Wr]
    W = [q7(w, s) for w, s in zip(Wr, sc)] if integer else Wr
    one = lambda a: np.concatenate([a, np.ones((len(a), 1))], 1)
    Bfb = [rng.normal(0, 1, (1, h)), rng.normal(0, 1, (1, h))]  # DRTP: fixed random projections of the target to each hidden layer
    Bfa = [rng.normal(0, 1 / np.sqrt(h), (h, h)), rng.normal(0, 1 / np.sqrt(h), (1, h))]  # FA: fixed random feedback in place of W2^T, W3^T
    ht = lambda z: np.clip(z, -1, 1); dht = lambda z: (np.abs(z) < 1).astype(float)
    def fw(x):
        Wf = [w * s for w, s in zip(W, sc)] if integer else W
        z1 = one(x) @ Wf[0]; a1 = ht(z1); z2 = one(a1) @ Wf[1]; a2 = ht(z2); o = sig(one(a2) @ Wf[2]); return z1, a1, z2, a2, o
    for e in range(ep):
        idx = rng.permutation(len(Xtr))
        for k in range(0, len(idx), bs):
            b = idx[k:k + bs]; x = Xtr[b]; y = ytr[b][:, None].astype(float)
            z1, a1, z2, a2, o = fw(x); err = o - y
            d3 = err
            if mode == 'fa7':
                d2 = (d3 @ Bfa[1]) * dht(z2); d1 = (d2 @ Bfa[0]) * dht(z1)   # layer-by-layer error through fixed random matrices
            else:  # DRTP: hidden targets are a fixed random projection of the TARGET (not the error), sign chosen so descent follows -B^T y*
                tgt = 2 * y - 1
                d2 = -(tgt @ Bfb[1]) * dht(z2); d1 = -(tgt @ Bfb[0]) * dht(z1)
            G = [one(x).T @ d1 / len(b), one(a1).T @ d2 / len(b), one(a2).T @ d3 / len(b)]
            for i in range(3):
                if integer:
                    step = np.where(np.abs(G[i]) > thr * np.abs(G[i]).max(), -np.sign(G[i]), 0).astype(np.int64)
                    W[i] = np.clip(W[i] + step, -Q, Q)
                else:
                    W[i] -= lr * G[i]
    f = lambda Z: (fw(Z)[4][:, 0] > .5).astype(int)
    return f, int(sum(w.size for w in W)), None

def stellar(E, Xtr, ytr, Xev, rng, hp, mixed=False):
    h = width1(E); ep, thr = hp.get('epochs', 100), hp.get('thr', 0.2)
    if mixed:   # off-chip first layer: train a 1-hidden-layer tanh MLP by backprop on the train split, keep layer 1
        W1 = rng.normal(0, 1 / np.sqrt(NIN), (NIN, h)); b1 = np.zeros(h); w2 = rng.normal(0, 1 / np.sqrt(h), h); b2 = 0.0
        for e in range(hp.get('pre_epochs', 100)):
            for k in range(0, len(Xtr), 64):
                x = Xtr[k:k + 64]; y = ytr[k:k + 64]; a = np.tanh(x @ W1 + b1); o = sig(a @ w2 + b2); d = (o - y) / len(x)
                da = np.outer(d, w2) * (1 - a ** 2); w2 -= .05 * a.T @ d; b2 -= .05 * d.sum(); W1 -= .05 * x.T @ da; b1 -= .05 * da.sum(0)
        s1 = np.abs(W1).max() / Q; W1q = q7(W1, s1) * s1; bq = b1
    else:
        W1q = q7(rng.normal(0, 1, (NIN, h)), 1 / 21.0) / 21.0; bq = q7(rng.normal(0, 1, h), 1 / 21.0) / 21.0   # constant-input row = bias
    act = lambda x: np.concatenate([np.sign(x @ W1q + bq + 1e-12), np.ones((len(x), 1))], 1)   # sign activations + constant unit (output bias)
    w2 = np.zeros(h + 1, np.int64); Htr = act(Xtr)
    for e in range(ep):
        for i in rng.permutation(len(Xtr)):
            hv = Htr[i]; out = sig((hv @ w2) / np.sqrt(h) / 4.0); err = out - ytr[i]
            if abs(err) > thr: w2 = np.clip(w2 - (np.sign(err) * hv).astype(np.int64), -Q, Q)
    f = lambda Z: ((act(Z) @ w2) > 0).astype(int)
    return f, (NIN + 1) * h + h + 1, None

def run(method, E, task, seed, hp, split='dev'):
    rng = np.random.default_rng(seed); y = np.asarray(TASKS[task]).astype(np.int64)
    ev = DEV if split == 'dev' else np.setdiff1d(np.arange(65536), np.concatenate([TR, DEV]))
    Xtr, ytr = XS[TR], y[TR]
    if method == 'mlp': f, npar, _ = mlp(E, Xtr, ytr, None, rng, hp)
    elif method == 'logreg': f, npar, _ = logreg(E, Xtr, ytr, None, rng, hp)
    elif method == 'tree': f, npar, _ = tree(E, Xtr, ytr, None, rng, hp)
    elif method in ('fa7', 'drtp', 'drtp7'): f, npar, _ = local2(E, Xtr, ytr, None, rng, hp, method)
    elif method == 'stellar': f, npar, _ = stellar(E, Xtr, ytr, None, rng, hp)
    elif method == 'stellarM': f, npar, _ = stellar(E, Xtr, ytr, None, rng, hp, mixed=True)
    return dict(method=method, edges=E, params=int(npar), task=task, seed=seed, hp=hp, split_hash=SPLIT_HASH, eval=split,
                train=float((f(Xtr) == ytr).mean()), **{split: float((f(XS[ev]) == y[ev]).mean())})

if __name__ == '__main__':
    method, E = sys.argv[1], int(sys.argv[2]); tasks = sys.argv[3].split(','); seeds = [int(s) for s in sys.argv[4].split(',')]
    hp = json.loads(sys.argv[5]); out = sys.argv[6]; split = sys.argv[7] if len(sys.argv) > 7 else 'dev'
    with open(out, 'a') as fo:
        for t in tasks:
            for s in seeds:
                r = run(method, E, t, s, hp, split); fo.write(json.dumps(r) + '\n'); fo.flush()
                print(method, E, t, s, json.dumps(hp), round(r.get(split), 4), round(r['train'], 4), flush=True)
