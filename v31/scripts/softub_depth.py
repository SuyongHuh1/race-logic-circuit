"""S2 soft upper bound: the SAME race wiring (GoldenNet from s1/logic88.py) trained by backprop on a smooth relaxation.
Cell (as soft/model.py): fires at t with sum_i sigmoid((t - a_i)/T) = theta - 0.5, a_i = t_src(i) + d_i; dt/da_i = w_i = s'_i / sum s'_j.
Loss per output pair: softplus((m + t_yes - t_no)/tau) for target 1, softplus((m + t_no - t_yes)/tau) for target 0.
Delays: real, Adam, clipped to [NMIN, NMAX]; init = the race net's initial delays. Evaluation: delays rounded to integers and run
through the ORIGINAL race network (race_judge.out_times, pair vote), i.e. what the hard circuit achieves with these delays.
Usage (repo root): TLATE=60 NUMBA_CACHE_DIR=/tmp/nbc_TL60 python3 s2/softub.py <tasks,comma> <seeds,comma> <L> <out.jsonl> [epochs=100] [T=2] [lr=1.0]"""
import sys, os, json, numpy as np
tasks, seeds, Ls, out = sys.argv[1].split(','), [int(s) for s in sys.argv[2].split(',')], sys.argv[3], sys.argv[4]
EP = int(sys.argv[5]) if len(sys.argv) > 5 else 100; TT = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0; LR = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
sys.argv = [sys.argv[0], '/dev/null', 'CMP', '101', Ls]
exec(open('v31/scripts/logic_arch.py').read().split("def job(a):")[0])
from golden import N_MIN, N_MAX
INF = 1e4; MARG, TAU, BS = 6.0, 2.0, 256

def src_times(Xb):   # (B, n_src): dual rails at 0 / T_LATE, bias source at 0
    B = len(Xb); t = np.zeros((B, 2 * 16 + 1))
    t[:, 0:32:2] = np.where(Xb == 1, 0, T_LATE); t[:, 1:32:2] = np.where(Xb == 1, T_LATE, 0); return t

def build(net):
    layers = []
    for nodes in net.layer_nodes:
        cells = np.array([n - net.n_src for n in nodes]); F = max(len(net.src[c]) for c in cells)
        S = np.zeros((len(cells), F), int); M = np.zeros((len(cells), F), bool)
        for i, c in enumerate(cells): S[i, :len(net.src[c])] = net.src[c]; M[i, :len(net.src[c])] = True
        th = np.array([net.theta[c] for c in cells], float); layers.append((cells, S, M, th))
    off = np.concatenate([[0], np.cumsum([len(s) for s in net.src])]); return layers, off

def forward(Xb, d, net, layers, off, T):
    B = len(Xb); tn = np.zeros((B, net.n_src + net.n_cells)); tn[:, :net.n_src] = src_times(Xb); cache = []
    for cells, S, M, th in layers:
        D = np.zeros(S.shape)
        for i, c in enumerate(cells): D[i, :M[i].sum()] = d[off[c]:off[c + 1]]
        A = np.where(M[None], tn[:, S] + D[None], INF)
        lo = A.min(2) - 8 * T - 1; hi = np.where(M[None], A, -INF).max(2) + 8 * T + 1; tgt = th[None] - 0.5
        for _ in range(40):
            mid = .5 * (lo + hi); c = (1 / (1 + np.exp(-np.clip((mid[:, :, None] - A) / T, -50, 50)))).sum(2); up = c < tgt
            lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
        t = .5 * (lo + hi); s = 1 / (1 + np.exp(-np.clip((t[:, :, None] - A) / T, -50, 50))); sp = s * (1 - s) * M[None]
        w = sp / np.maximum(sp.sum(2, keepdims=True), 1e-30); tn[:, net.n_src + cells] = t; cache.append(w)
    return tn, cache

def grads(Xb, yb, d, net, layers, off, T):
    tn, cache = forward(Xb, d, net, layers, off, T); B = len(Xb); g = np.zeros_like(tn); on = np.array(net.out_nodes)
    ty, tno = tn[:, on[0::2]], tn[:, on[1::2]]; sgn = np.where(yb[:, None] == 1, 1.0, -1.0)
    z = (MARG + sgn * (ty - tno)) / TAU; dl = 1 / (1 + np.exp(-np.clip(z, -50, 50))) / TAU / B   # d softplus / dz / tau, mean over batch
    g[:, on[0::2]] += sgn * dl; g[:, on[1::2]] -= sgn * dl; loss = np.logaddexp(0, z).sum() / B
    gd = np.zeros_like(d)
    for (cells, S, M, th), w in zip(reversed(layers), reversed(cache)):
        gA = g[:, net.n_src + cells][:, :, None] * w            # (B, N, F)
        gD = gA.sum(0)
        for i, c in enumerate(cells): gd[off[c]:off[c + 1]] += gD[i, :M[i].sum()]
        bi = np.broadcast_to(np.arange(B)[:, None, None], gA.shape)
        np.add.at(g, (bi[:, M], S[None].repeat(B, 0)[:, M]), gA[:, M])
    return loss, gd

def train(task, seed):
    y = np.asarray(TASKS[task]).astype(np.int64)
    net = GoldenNet(16, P, L, fan_in=BASE['fan'], seed=seed, skip=False, disjoint_out='all', out_fan_in=BASE['ofan'], out_theta=BASE['oth'])
    layers, off = build(net); d = np.concatenate(net.dly).astype(float); m = np.zeros_like(d); v = np.zeros_like(d); k = 0
    rng = np.random.default_rng(seed); Xtr, ytr = X[TR], y[TR]
    for e in range(EP):
        for b in np.array_split(rng.permutation(len(TR)), max(1, len(TR) // BS)):
            loss, gd = grads(Xtr[b], ytr[b], d, net, layers, off, TT); k += 1
            m = .9 * m + .1 * gd; v = .999 * v + .001 * gd ** 2
            d = np.clip(d - LR * (m / (1 - .9 ** k)) / (np.sqrt(v / (1 - .999 ** k)) + 1e-8), N_MIN, N_MAX)
    di = np.round(d).astype(np.int64)
    r = dict(task=task, seed=seed, L=L, TLATE=T_LATE, edges=int(len(d)), epochs=EP, T=TT, lr=LR, split=SPLIT_HASH, last_loss=float(loss))
    for nm, idx in (('train', TR), ('dev', DEV)):
        pv, ms = decide(out_times(net, di, X[idx])); r[nm + '_pv'] = float((pv == y[idx]).mean()); r[nm + '_ms'] = float((ms == y[idx]).mean())
    os.makedirs('s2/soft_delays', exist_ok=True); np.save(f"s2/soft_delays/{task}_L{'-'.join(map(str, L))}_TL{T_LATE}_s{seed}.npy", di.astype(np.int16))
    return r

if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(int(os.environ.get('NPROC', 2))) as p, open(out, 'a') as fo:
        for r in p.starmap(train, [(t, s) for t in tasks for s in seeds]):
            fo.write(json.dumps(r) + '\n'); fo.flush(); print(r['task'], r['seed'], round(r['train_pv'], 4), round(r['dev_pv'], 4), flush=True)
