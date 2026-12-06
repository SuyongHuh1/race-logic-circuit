"""Single-board digits net [96,60] (graded g=4, seed 1): RTL (block-RAM ROM mode) vs golden, first frames."""
import sys, copy, subprocess, numpy as np, gen_p2, dgray as d
from golden import GoldenNet, k_table, xorshift32, GSEED, MARGIN, backward_checked
from digits import onehot
EP = 1000; SEED = 1; LAY = [96, 60]
def make_net():
    net = GoldenNet(64, 10, LAY, seed=SEED, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2); return net
def data():
    return d.Xg(4)[d.tr], onehot(d.y[d.tr])
def golden_frames(net, X, Y, F, epochs=EP, eval_every=5):
    """train_hw, stopped after F training frames; returns per-frame delays and eval hits."""
    N = len(X); gx = GSEED; ks = k_table(epochs); dl, ev = [], []
    for ep in range(epochs):
        gx = xorshift32(gx); st = gx & (N - 1); sd = 2 * ((gx >> 8) & (N // 2 - 1)) + 1
        for j in range(N):
            i = (st + sd * j) % N
            t, cause, _ = net.forward(X[i], ks[ep]); ok, tok = net.decide(t, Y[i], MARGIN)
            if tok: backward_checked(net, cause, tok)
            dl.append(np.concatenate(net.dly).copy())
            if len(dl) == F: return dl, ev
        if ep % eval_every == 0:
            h = sum(net.decide(net.forward(x, 0)[0], y, 0)[0] for x, y in zip(X, Y)); ev.append((ep, h))
    return dl, ev
if __name__ == '__main__':
    maxcyc = int(sys.argv[1]); tag = 'd1s1'
    X, Y = data(); net = make_net()
    top, TOT = gen_p2.build_top(copy.deepcopy(net), X, Y, EP, tag)
    for fn, txt in gen_p2.build_top.hex.items(): open(fn, 'w').write(txt)
    open(f'rtl/race_top_{tag}.v', 'w').write(top); open(f'rtl/tbp2_{tag}.v', 'w').write(gen_p2.tb(tag, TOT, maxcyc, HB=11))
    r = subprocess.run(['iverilog', '-g2012', '-o', f'rtl/simp2_{tag}', 'rtl/race_cell2.v', f'rtl/race_top_{tag}.v', f'rtl/tbp2_{tag}.v'], capture_output=True, text=True)
    if r.returncode: print(r.stderr[:3000]); sys.exit(1)
    subprocess.run(['vvp', f'rtl/simp2_{tag}'], check=True, capture_output=True)
    L = open(f'rtl/p2_{tag}.txt').read().strip().splitlines()
    D = [np.array(list(map(int, l.split()[1:]))) for l in L if l.startswith('D')]
    E = [tuple(map(int, l.split()[1:])) for l in L if l.startswith('E ')]
    g, gev = golden_frames(copy.deepcopy(net), X, Y, len(D))
    bad = sum(int(not np.array_equal(a, b)) for a, b in zip(D, g))
    changed = sum(int(not np.array_equal(g[i], g[i - 1])) for i in range(1, len(g)))
    print(f'TOT {TOT} rtl frames {len(D)} golden frames {len(g)} mismatching frames {bad} | frames with any delay change {changed} | rtl evals {E} golden evals {gev[:len(E)]}')
