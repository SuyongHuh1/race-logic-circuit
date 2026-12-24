"""S9 (env LOSS=mse|hinge): fully integer feedback alignment (FA) baseline on the 8+8-bit logic tasks, v3.1 presentation order.

Everything is integer, per-sample (online), no float anywhere in training or inference:
  weights      7-bit signed  [-63, 63]          (same as fa7 in S2)
  activations  8-bit signed  [-127, 127]        hard tanh = clip of an arithmetic right shift
  input        bits as +-127, plus a constant +127 unit (bias) at the input and each hidden layer
  forward      z = W . a (int32 MAC); a' = clip(z >> SH, -127, 127)
  output       o = (W3 . a2) >> SH  (linear); prediction o > 0
  error        e = clip(o - t, -127, 127), t = +-T  (squared loss, integer)
  feedback     fixed random 7-bit matrices B2 (1 x h), B1 (h x h), as in FA (Lillicrap 2016)
  backward     d2 = ((e * B2) >> SB) * [|z2>>SH| < 127];  d1 = ((d2 . B1) >> SB) * [|z1>>SH| < 127]
  update       G = outer(a_prev, d) (int); W -= sign(G) where |G| >= THR  (fixed integer threshold), clipped to +-63
Order: RTL stride order, ROM padded cyclically to 2^m (as race v3.1, ORDPAD=1).
Counts: multiply-accumulates per frame (forward / backward / update products) and weight writes (entries that changed).
Usage: python3 fa_int.py <tasks,comma> <seeds,comma> <thr,comma> <epochs> <out.jsonl> [edges=1536] [split=dev]"""
import sys, json, hashlib, numpy as np
from numba import njit

SPLIT_SEED = 20261218; NTR = NDEV = 3277
A = np.arange(65536) & 255; B_ = np.arange(65536) >> 8
X01 = np.concatenate([(A[:, None] >> np.arange(8)) & 1, (B_[:, None] >> np.arange(8)) & 1], 1).astype(np.int64)
S = A + B_
TASKS = {'CMP': A > B_, 'C8': S >= 256, 'MAJ': X01.sum(1) >= 8, 'S4': (S >> 4) & 1, 'S7': (S >> 7) & 1,
         'PAR4': (X01[:, 0] ^ X01[:, 1] ^ X01[:, 8] ^ X01[:, 9]), 'XOR2': X01[:, 0] ^ X01[:, 8]}
for _k in range(8): TASKS[f'S{_k}'] = (S >> _k) & 1
_ord = [i // 2 + 8 * (i % 2) for i in range(16)]
for _n in (2, 3, 4, 6, 8, 12, 16): TASKS[f'P{_n}'] = np.bitwise_xor.reduce(X01[:, _ord[:_n]], axis=1)
perm = np.random.default_rng(SPLIT_SEED).permutation(65536); TR = np.sort(perm[:NTR]); DEV = np.sort(perm[NTR:NTR + NDEV])
NIN = 16; Q = 63; AM = 127; T = 64


def width2(E):   # two equal hidden layers, parameters ~ E (as S2 baselines.py, with bias units)
    h = 1
    while (NIN + 1) * (h + 1) + (h + 1) * (h + 1) + (h + 2) <= E: h += 1
    return h


def shift_for(fan):   # fixed per-layer shift so that a typical |z| (~ sqrt(fan) * 63 * 127 / 2) lands near 127
    return int(round(np.log2(np.sqrt(fan) * Q / 2)))


@njit(cache=True)
def fwd(x, W1, W2, W3, s1, s2, s3, z1, a1, z2, a2):
    h = W1.shape[1]
    for j in range(h):
        acc = W1[NIN, j] * AM
        for i in range(NIN): acc += W1[i, j] * x[i]
        z1[j] = acc; v = acc >> s1; a1[j] = min(max(v, -AM), AM)
    for j in range(h):
        acc = W2[h, j] * AM
        for i in range(h): acc += W2[i, j] * a1[i]
        z2[j] = acc; v = acc >> s2; a2[j] = min(max(v, -AM), AM)
    acc = W3[h, 0] * AM
    for i in range(h): acc += W3[i, 0] * a2[i]
    return acc >> s3


@njit(cache=True)
def train(X, Y, W1, W2, W3, B1, B2, s1, s2, s3, sb, thr, epochs, gseed, cnt, hinge):
    """cnt: 0 frames, 1 forward MACs, 2 backward MACs, 3 update products, 4 weight writes, 5 frames with error."""
    N = X.shape[0]; h = W1.shape[1]
    z1 = np.zeros(h, np.int64); a1 = np.zeros(h, np.int64); z2 = np.zeros(h, np.int64); a2 = np.zeros(h, np.int64)
    d1 = np.zeros(h, np.int64); d2 = np.zeros(h, np.int64)
    gx = np.uint64(gseed); M32 = np.uint64(0xFFFFFFFF)
    for ep in range(epochs):
        gx = gx ^ ((gx << np.uint64(13)) & M32); gx = gx ^ (gx >> np.uint64(17)); gx = gx ^ ((gx << np.uint64(5)) & M32); gx = gx & M32
        st = np.int64(gx & np.uint64(N - 1)); sd = 2 * np.int64((gx >> np.uint64(8)) & np.uint64(N // 2 - 1)) + 1 if N > 1 else 1
        for j in range(N):
            i = (st + sd * j) & (N - 1)
            x = X[i]; t = T if Y[i] else -T
            o = fwd(x, W1, W2, W3, s1, s2, s3, z1, a1, z2, a2)
            cnt[0] += 1; cnt[1] += (NIN + 1) * h + (h + 1) * h + (h + 1)
            e = min(max(o - t, -AM), AM)
            if hinge and ((t > 0 and o >= t) or (t < 0 and o <= t)): e = 0   # hinge: no error once beyond the target margin
            if e == 0: continue
            cnt[5] += 1
            for k in range(h):
                v = (e * B2[0, k]) >> sb
                d2[k] = v if abs(z2[k] >> s2) < AM else 0
            for k in range(h):
                acc = 0
                for m in range(h): acc += d2[m] * B1[m, k]
                v = acc >> sb
                d1[k] = v if abs(z1[k] >> s1) < AM else 0
            cnt[2] += h + h * h
            # updates: G = a_prev (x) d; step -sign(G) where |G| >= thr
            for k in range(h + 1):
                a = a2[k] if k < h else AM
                g = a * e; cnt[3] += 1
                if abs(g) >= thr:
                    nw = W3[k, 0] - (1 if g > 0 else -1); nw = min(max(nw, -Q), Q)
                    if nw != W3[k, 0]: W3[k, 0] = nw; cnt[4] += 1
            for k in range(h + 1):
                a = a1[k] if k < h else AM
                for m in range(h):
                    g = a * d2[m]; cnt[3] += 1
                    if abs(g) >= thr:
                        nw = W2[k, m] - (1 if g > 0 else -1); nw = min(max(nw, -Q), Q)
                        if nw != W2[k, m]: W2[k, m] = nw; cnt[4] += 1
            for k in range(NIN + 1):
                a = x[k] if k < NIN else AM
                for m in range(h):
                    g = a * d1[m]; cnt[3] += 1
                    if abs(g) >= thr:
                        nw = W1[k, m] - (1 if g > 0 else -1); nw = min(max(nw, -Q), Q)
                        if nw != W1[k, m]: W1[k, m] = nw; cnt[4] += 1


@njit(cache=True)
def predict(X, W1, W2, W3, s1, s2, s3):
    h = W1.shape[1]; out = np.zeros(X.shape[0], np.int64)
    z1 = np.zeros(h, np.int64); a1 = np.zeros(h, np.int64); z2 = np.zeros(h, np.int64); a2 = np.zeros(h, np.int64)
    for i in range(X.shape[0]): out[i] = 1 if fwd(X[i], W1, W2, W3, s1, s2, s3, z1, a1, z2, a2) > 0 else 0
    return out


LOSS = 'mse'
def run(task, seed, thr, epochs, E, split):
    y = np.asarray(TASKS[task]).astype(np.int64); h = width2(E); rng = np.random.default_rng(seed)
    XS = (2 * X01 - 1) * AM
    import os as _o
    full_train = _o.environ.get('FULL') == '1'
    Xtr, ytr = (XS, y) if full_train else (XS[TR], y[TR])
    n2 = 1 << int(len(Xtr) - 1).bit_length(); rep = np.arange(n2) % len(Xtr); Xp, yp = Xtr[rep], ytr[rep]
    W1 = rng.integers(-Q, Q + 1, (NIN + 1, h)).astype(np.int64); W2 = rng.integers(-Q, Q + 1, (h + 1, h)).astype(np.int64)
    W3 = rng.integers(-Q, Q + 1, (h + 1, 1)).astype(np.int64)
    B1 = rng.integers(-Q, Q + 1, (h, h)).astype(np.int64); B2 = rng.integers(-Q, Q + 1, (1, h)).astype(np.int64)
    s1, s2, s3 = shift_for(NIN + 1), shift_for(h + 1), shift_for(h + 1); sb = shift_for(h)
    cnt = np.zeros(6, np.int64)
    train(Xp, yp, W1, W2, W3, B1, B2, s1, s2, s3, sb, thr, epochs, (0x9E3779B9 * (seed + 1)) & 0xFFFFFFFF or 1, cnt, LOSS == 'hinge')
    TE = np.setdiff1d(np.arange(65536), np.concatenate([TR, DEV]))
    npar = W1.size + W2.size + W3.size; pa = predict(XS, W1, W2, W3, s1, s2, s3)
    return dict(method='fa_int', loss=LOSS, task=task, seed=seed, thr=thr, epochs=epochs, edges=E, h=h, params=int(npar), shifts=[s1, s2, s3, sb],
                full_train=full_train, train=float((predict(Xtr, W1, W2, W3, s1, s2, s3) == ytr).mean()),
                dev=float((pa[DEV] == y[DEV]).mean()), test=float((pa[TE] == y[TE]).mean()),
                full=float((pa == y).mean()), full_errors=int((pa != y).sum()),
                frames=int(cnt[0]), fwd_mac=int(cnt[1]), bwd_mac=int(cnt[2]), upd_prod=int(cnt[3]), writes=int(cnt[4]), err_frames=int(cnt[5]),
                ordpad=1, rom=int(n2))


if __name__ == '__main__':
    tasks = sys.argv[1].split(','); seeds = [int(s) for s in sys.argv[2].split(',')]; thrs = [int(t) for t in sys.argv[3].split(',')]
    ep = int(sys.argv[4]); out = sys.argv[5]; E = int(sys.argv[6]) if len(sys.argv) > 6 else 1536; split = sys.argv[7] if len(sys.argv) > 7 else 'dev'
    import os; LOSS = os.environ.get('LOSS', 'mse')
    with open(out, 'a') as fo:
        for thr in thrs:
            for t in tasks:
                for s in seeds:
                    r = run(t, s, thr, ep, E, split); fo.write(json.dumps(r) + '\n'); fo.flush()
                    print(t, s, thr, round(r['dev'], 4), round(r['test'], 4), r['full_errors'], flush=True)
