"""Theorem 1 re-check on the v3.0 networks (pre-registered 2026-12-06 01:50).

(a) continuous: per frame every edge gets jitter U(0,1) (ties have probability 0); for every edge e,
    finite difference eps=1e-6 of every output time vs. the latched causal path indicator.
(b) integer (Theorem A3-b): integer jitter in {0..J}; Delta_e = T(n+1_e) - T(n) vs. the indicator.
    A mismatch is allowed only if some cell changed its cause under the +1 perturbation (near tie).
Networks: truth tables XOR [24,24], parity-3 [24,24,24] (H_base: fan 5, theta 3, disjoint rails);
digits [80,60] (dH_base: fan 6, out fan-in 12, out theta 3, grey g=4) with initial and board dv3s1 delays;
MNIST one class net (mV3p_nR: [80,60], rf 5, 8 output pairs) with initial delays.
Usage (from repo root): python3 theory/t1_v3_check.py [frames] > theory/t1_v3_check.out
"""
import os, sys, json
os.environ['THETA'] = '3'
sys.path.insert(0, '.')
import numpy as np
from multiprocessing import Pool
from golden import GoldenNet

EPS = 1e-6


def forward(net, t0, dly, jit):
    t = t0.copy(); cause = np.zeros(net.n_cells, dtype=int)
    for c in range(net.n_cells):
        a = t[net.src[c]] + dly[c] + jit[c]
        order = np.lexsort((np.arange(len(a)), a))
        j = order[net.theta[c] - 1]
        t[net.n_src + c] = a[j]; cause[c] = j
    return t, cause


def path_of(net, cause, node):
    P = set()
    while node >= net.n_src:
        c = node - net.n_src; j = cause[c]; P.add((c, j)); node = net.src[c][j]
    return P


def check(args):
    name, net, dly, X, frames, mode, J, seed = args
    rng = np.random.default_rng(seed)
    dly = [np.asarray(d, float) for d in dly]
    outs = list(net.out_nodes)
    R = dict(name=name, mode=mode if mode == 'cont' else f'int{J}', frames=0, pairs=0, agree=0, fd_nonbinary=0, mismatch_with_cause_change=0, mismatch_without=0)
    for f in range(frames):
        x = X[rng.integers(len(X))]
        t0 = net.encode(x).astype(float)
        if mode == 'cont':
            jit = [rng.uniform(0, 1, size=len(s)) for s in net.src]; step = EPS
        else:
            jit = [rng.integers(0, J + 1, size=len(s)).astype(float) for s in net.src]; step = 1.0
        T, cause = forward(net, t0, dly, jit)
        paths = {o: path_of(net, cause, o) for o in outs}
        R['frames'] += 1
        for c in range(net.n_cells):
            for j in range(len(net.src[c])):
                dly[c][j] += step
                T1, cause1 = forward(net, t0, dly, jit)
                dly[c][j] -= step
                changed = bool((cause1 != cause).any())
                for o in outs:
                    g = (T1[o] - T[o]) / step
                    on = (c, j) in paths[o]
                    if mode == 'cont':
                        gb = 1 if abs(g - 1) < 1e-3 else (0 if abs(g) < 1e-3 else None)
                        if gb is None:
                            R['fd_nonbinary'] += 1; continue
                        R['pairs'] += 1; R['agree'] += int((gb == 1) == on)
                    else:
                        R['pairs'] += 1
                        if abs(g - (1.0 if on else 0.0)) < 1e-9:
                            R['agree'] += 1
                        elif changed:
                            R['mismatch_with_cause_change'] += 1
                        else:
                            R['mismatch_without'] += 1
    R['edges'] = int(sum(len(s) for s in net.src)); R['outputs'] = len(outs)
    return R


def nets():
    import dgray as d
    L = []
    # truth tables (H_base)
    for nm, nin, Ls in (('xor', 2, [24, 24]), ('parity3', 3, [24, 24, 24])):
        net = GoldenNet(nin, 1, Ls, fan_in=5, theta_choices=(3,), seed=0, n_init=(20, 60), skip=False, disjoint_out=True)
        X = [list(map(int, np.binary_repr(i, nin))) for i in range(2 ** nin)]
        L.append((f'tt_{nm}', net, net.dly, X))
    # digits (dH_base), initial and board dv3s1 delays
    net = GoldenNet(64, 10, [80, 60], fan_in=6, seed=1, n_init=(20, 60), skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
    Xd = d.Xg(4)[d.va]
    L.append(('digits_init', net, net.dly, Xd))
    flat = json.load(open('fpga_runs/dv3s1/expected.json'))['final']; k = 0; trained = []
    for s in net.src:
        trained.append(np.array(flat[k:k + len(s)])); k += len(s)
    assert k == len(flat)
    L.append(('digits_dv3s1', net, trained, Xd))
    # MNIST one class net (mV3p_nR geometry)
    if os.path.exists(os.environ.get('MNIST_DIR', './data/mnist/') + 'train-images-idx3-ubyte') or os.path.exists('/tmp/mnist_x/train-images-idx3-ubyte'):
        if not os.environ.get('MNIST_DIR') and os.path.exists('/tmp/mnist_x/'): os.environ['MNIST_DIR'] = '/tmp/mnist_x/'
        import importlib; M = importlib.import_module('mnist_size')
        if os.environ.get('MNIST_DIR'): M.D = os.environ['MNIST_DIR']
        Xm, _ = M.load()
        seed = 101
        net = GoldenNet(196, 8, [80, 60], fan_in=6, seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
        rr = np.random.default_rng(seed + 5); rf = 5
        for nd in net.layer_nodes[0]:
            c = nd - net.n_src; cy, cx = rr.integers(0, 14 - rf + 1, size=2)
            rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(rf) for j in range(rf) for b in (0, 1)]
            net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
        L.append(('mnist_class_init', net, net.dly, Xm[50000:60000]))
    return L


if __name__ == '__main__':
    F = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    jobs = []
    for i, (nm, net, dly, X) in enumerate(nets()):
        fr = F if not nm.startswith('tt_') else 4 * F
        jobs.append((nm, net, dly, X, fr, 'cont', 0, 1000 + i))
        jobs.append((nm, net, dly, X, fr, 'int', 1, 2000 + i))
        jobs.append((nm, net, dly, X, fr, 'int', 31, 3000 + i))
    with Pool(min(8, os.cpu_count() or 2)) as p:
        out = p.map(check, jobs)
    for r in out:
        tag = f"{r['name']:18s} {r['mode']:4s}"
        print(tag, json.dumps({k: v for k, v in r.items() if k not in ('name', 'mode')}))
    cont = [r for r in out if r['mode'] == 'cont']
    print('CONT total pairs', sum(r['pairs'] for r in cont), 'agree', sum(r['agree'] for r in cont),
          'fd_nonbinary', sum(r['fd_nonbinary'] for r in cont))
    ints = [r for r in out if r['mode'].startswith('int')]
    print('INT total pairs', sum(r['pairs'] for r in ints), 'agree', sum(r['agree'] for r in ints),
          'mismatch_with_cause_change', sum(r['mismatch_with_cause_change'] for r in ints),
          'mismatch_without', sum(r['mismatch_without'] for r in ints))
    json.dump(out, open('theory/t1_v3_check.json', 'w'), indent=1)
