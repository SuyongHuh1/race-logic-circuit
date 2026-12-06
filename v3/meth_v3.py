"""V2 (pre-registered 2026-12-06 02:05): stop/validation rules for the v3.0 PHYSICAL rule on measured taps.
v3.0 physical spec as phys_ref (PHYS_V3/V15/SLEEP, KS 4, SLEND 50, margin chain 6 LCELL, eval tap 1), cap 3000 epochs.
Measured tap tables (dl_taps.npy, ps). Decision noise sigma (ps, per edge per frame) during training and evaluation.
All rules are monitored on ONE training trajectory per seed; stop-test evaluations use a copy of the RNG state
(they do not consume the training RNG; on the board eval frames do) and their own noise stream.
Rules: zero (first noise-free 100%), mq_eval (every pattern beats the wrong rail by >= eval tap), mq600 (>= 600 ps),
quiet (one epoch without tokens), quiet3 (three in a row), evalk (eval with current exploration jitter, all correct),
rep3 (3 noisy evals in a row all 100%), consol (zero, then 50 more epochs).
Each stopped state is re-evaluated 200x at sigma 30 and 90 ps. Usage: python3 v3/meth_v3.py <xor|parity3> <seed_in> -> stdout jsonl"""
import os, sys, json, copy
for k, v in dict(PHYS_V3='1', PHYS_V15='1', PHYS_SLEEP='1', PHYS_KS='4', PHYS_SLEND='50', PHYS_KM='6', PHYS_KE='1').items():
    os.environ[k] = v
TASK = sys.argv[1]; SEED_IN = int(sys.argv[2])
os.environ['PHYS_L'] = '12,12' if TASK == 'xor' else '12,12,12'
sys.path.insert(0, '.')
import numpy as np
from golden import GSEED, xorshift32 as xs32
from gen_phys import build, GC, KM, KE, ACCW, PKS, PSLEND

TAP = 308.0; MARGIN = KM * TAP; EVAL_M = KE * TAP; LATE = 20000.0; SIG = 30.0; EPOCHS = 3000; CONSOL = 50
A = np.load('dl_taps.npy') * 1000.0
net, X, Y = build(TASK, 12, 12, 0)
nin, nsrc, nc = net.n_bits_in, net.n_src, net.n_cells; N = len(X); nout = len(Y[0]); ON = net.out_nodes
fan = [len(s) for s in net.src]; off = np.concatenate([[0], np.cumsum(fan)]).astype(int); E = int(off[-1])
rl = np.random.default_rng(900); lut = np.array([A[rl.integers(8)] for _ in range(E)])
d = np.array([int(v) for q in net.dly for v in (np.asarray(q) - 20) // 2])
xs = [(SEED_IN ^ x) & 0xffffffff for x in net.xs]
rn = np.random.default_rng(12345 + SEED_IN)


def fwd(dv, xsv, i, mask, sig, rng):
    xsv[:] = [xs32(x) for x in xsv]
    t = np.zeros(nsrc + nc)
    for b in range(nin):
        t[2 * b], t[2 * b + 1] = (0, LATE) if X[i][b] else (LATE, 0)
    t[2 * nin] = 0; cause = np.zeros(nc, int)
    for c in range(nc):
        k = np.arange(off[c], off[c + 1])
        sel = np.minimum(dv[k] + (xsv[c] & mask), 63)
        a = t[net.src[c]] + lut[k, sel] + (rng.normal(0, sig, len(k)) if sig > 0 else 0)
        o = np.argsort(a, kind='stable'); j = o[net.theta[c] - 1]; cause[c] = j; t[nsrc + c] = a[j]
    return t, cause


def marg(t, i):
    return min((t[ON[2 * b + 1]] - t[ON[2 * b]]) if Y[i][b] else (t[ON[2 * b]] - t[ON[2 * b + 1]]) for b in range(nout))


def evaluate(dv, mask, sig, thr, rng):
    xc = list(xs)   # copy: stop tests do not consume the training RNG
    return sum(marg(fwd(dv, xc, i, mask, sig, rng)[0], i) > thr for i in range(N))


def recheck(dv, sig, reps, rng):
    flips = 0; xc = list(xs)
    for _ in range(reps):
        for i in range(N):
            flips += marg(fwd(dv, xc, i, 0, sig, rng)[0], i) <= 0
    return flips / (reps * N)


erng = np.random.default_rng(777 + SEED_IN)
RULES = ['zero', 'mq_eval', 'mq600', 'quiet', 'quiet3', 'evalk', 'rep3', 'consol']
stop = {}; zero_ep = None; quiet_run = 0; rep_run = 0
gx = GSEED; petok = 0; sptr = 0
for ep in range(EPOCHS):
    gx = xs32(gx); nsf = petok if ep < EPOCHS - PSLEND else 0; etok = 0; mask_w = 1
    for jj in range(N + nsf):
        if jj >= N:
            i = sptr; sptr = (sptr + 1) % N; t, cause = fwd(d, xs, i, (1 << PKS) - 1, SIG, rn)
        else:
            i = jj; t, cause = fwd(d, xs, i, mask_w, SIG, rn)
        g = np.zeros(nsrc + nc, int); any_ = False
        for b in range(nout):
            r, w = (ON[2 * b], ON[2 * b + 1]) if Y[i][b] else (ON[2 * b + 1], ON[2 * b])
            if t[w] - t[r] < MARGIN:
                g[r] += 1; g[w] -= 1; any_ = True
        if any_ and jj < N: etok += 1
        if any_:
            for c in range(nc - 1, -1, -1):
                gc = int(np.clip(g[nsrc + c], -GC, GC))
                if gc == 0: continue
                k = off[c] + cause[c]; d[k] = int(np.clip(d[k] - gc, 0, 63))
                sn = net.src[c][cause[c]]; g[sn] += gc
                if ACCW and sn >= nsrc: g[sn] = int(np.clip(g[sn], -(1 << (ACCW - 1)), (1 << (ACCW - 1)) - 1))
    petok = etok
    quiet_run = quiet_run + 1 if etok == 0 else 0
    if 'quiet' not in stop and etok == 0: stop['quiet'] = (ep, d.copy())
    if 'quiet3' not in stop and quiet_run >= 3: stop['quiet3'] = (ep, d.copy())
    if ep % 5 == 0 or ep == EPOCHS - 1:
        if 'zero' not in stop and evaluate(d, 0, SIG, 0.0, erng) == N: stop['zero'] = (ep, d.copy()); zero_ep = ep
        if 'mq_eval' not in stop and evaluate(d, 0, SIG, EVAL_M, erng) == N: stop['mq_eval'] = (ep, d.copy())
        if 'mq600' not in stop and evaluate(d, 0, SIG, 600.0, erng) == N: stop['mq600'] = (ep, d.copy())
        if 'evalk' not in stop and evaluate(d, mask_w, SIG, 0.0, erng) == N: stop['evalk'] = (ep, d.copy())
        if 'rep3' not in stop:
            ok = evaluate(d, 0, SIG, 0.0, erng) == N; rep_run = rep_run + 1 if ok else 0
            if rep_run >= 3: stop['rep3'] = (ep, d.copy())
    if zero_ep is not None and 'consol' not in stop and ep >= zero_ep + CONSOL: stop['consol'] = (ep, d.copy())
    if all(r in stop for r in RULES): break
for r in RULES:
    ep_s, dv = stop.get(r, (EPOCHS - 1, d.copy()))
    nf = evaluate(dv, 0, 0.0, 0.0, erng); worst = min(marg(fwd(dv, list(xs), i, 0, 0.0, erng)[0], i) for i in range(N))
    f30 = recheck(dv, 30.0, 200, erng); f90 = recheck(dv, 90.0, 200, erng)
    print(json.dumps(dict(task=TASK, seed=SEED_IN, rule=r, passed=r in stop, ep=int(ep_s), noisefree_hits=int(nf), N=N,
                          real=bool(nf == N), worst_margin_ps=float(worst), flip30=f30, flip90=f90,
                          robust=bool(nf == N and f30 == 0.0))), flush=True)
