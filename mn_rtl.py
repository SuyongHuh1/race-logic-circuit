"""MNIST one-vs-rest board net (seed 1, rf7, [96,60], P8): RTL (block-RAM ROM, ksel) vs golden for the first frames."""
import sys, copy, subprocess, numpy as np, gen_p2, mnist_size as M, mnist_ovr2 as O
from golden import GoldenNet, k_table, xorshift32, GSEED, MARGIN, backward_checked
EP = 500; SEED = 1; P = 8
def make_net():
    net = O.make([96, 60], P, 12, 4, SEED, 7); net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2); return net
def data():
    X, y = M.load(); r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); return X[tr], y[tr]
def Yk(y, k): return np.tile((y == k).astype(np.int64)[:, None], (1, P))
def golden_frames(net, X, Y, F, epochs=EP):
    N = len(X); gx = GSEED; ks = k_table(epochs); dl = []
    for ep in range(epochs):
        gx = xorshift32(gx); st = gx & (N - 1); sd = 2 * ((gx >> 8) & (N // 2 - 1)) + 1
        for j in range(N):
            i = (st + sd * j) % N
            t, cause, _ = net.forward(X[i], ks[ep]); ok, tok = net.decide(t, Y[i], MARGIN)
            if tok: backward_checked(net, cause, tok)
            dl.append(np.concatenate(net.dly).copy())
            if len(dl) == F: return dl
    return dl
if __name__ == '__main__':
    maxcyc = int(sys.argv[1]); K = int(sys.argv[2]); tag = 'mn1'
    X, y = data(); net = make_net()
    top, TOT = gen_p2.build_top(copy.deepcopy(net), X, y, EP, tag, ovr=P)
    for fn, txt in gen_p2.build_top.hex.items(): open(fn, 'w').write(txt)
    open(f'rtl/race_top_{tag}.v', 'w').write(top)
    tb = gen_p2.tb(tag, TOT, maxcyc, HB=13).replace(f"race_top_{tag} dut(", f"race_top_{tag} dut(.ksel(4'd{K}), ")
    open(f'rtl/tbp2_{tag}.v', 'w').write(tb)
    r = subprocess.run(['iverilog', '-g2012', '-o', f'rtl/simp2_{tag}', 'rtl/race_cell2.v', f'rtl/race_top_{tag}.v', f'rtl/tbp2_{tag}.v'], capture_output=True, text=True)
    if r.returncode: print(r.stderr[:3000]); sys.exit(1)
    subprocess.run(['vvp', f'rtl/simp2_{tag}'], check=True, capture_output=True)
    D = [np.array(list(map(int, l.split()[1:]))) for l in open(f'rtl/p2_{tag}.txt') if l.startswith('D')]
    g = golden_frames(copy.deepcopy(net), X, Yk(y, K), len(D))
    bad = sum(int(not np.array_equal(a, b)) for a, b in zip(D, g)); ch = sum(int(not np.array_equal(g[i], g[i - 1])) for i in range(1, len(g)))
    print(f'TOT {TOT} class {K} frames {len(D)} mismatching {bad} | frames with delay change {ch}')
