"""Stronger equivalence check + systematic negative control.

check A (old): every cell's fire cycle + cause
check B (new): check A + every edge's arrival cycle

Negative control: build the RTL from the true net, then make the golden model
wrong in ONE place at a time and count how often each check notices:
  - 'delay': one random edge delay +1 tick
  - 'theta': one random cell's theta changed
  - 'seed' : one random cell's xorshift state flipped in one bit
"""
import numpy as np, subprocess, json, copy
import gen_rtl
from golden import GoldenNet


def run_rtl(net, frames, tag):
    net.xs_seed = list(net.xs)
    open(f'rtl/race_net_{tag}.v', 'w').write(gen_rtl.netlist(net, tag))
    open(f'rtl/tb_{tag}.v', 'w').write(gen_rtl.testbench(net, tag, frames))
    subprocess.run(['iverilog', '-g2012', '-DVERIF', '-o', f'rtl/sim_{tag}', 'rtl/race_cell.v',
                    f'rtl/race_net_{tag}.v', f'rtl/tb_{tag}.v'], check=True)
    subprocess.run(['vvp', f'rtl/sim_{tag}'], check=True, capture_output=True)
    out = []
    for row in open(f'rtl/out_{tag}.txt').read().strip().splitlines():
        a, b = row.split('|')
        out.append((list(map(int, a.split())), [int(v) if v.isdigit() else -1 for v in b.split()]))
    return out


def compare(g, frames, rtl):
    """returns (#mismatches check A, #mismatches check B, #comparisons A, #comparisons B)"""
    mA = mB = nA = nB = 0
    for (xb, k), (cells, edges) in zip(frames, rtl):
        t, cause, arr = g.forward(xb, k)
        for c in range(g.n_cells):
            fd, tf, cs = cells[3 * c: 3 * c + 3]
            bad = (tf != t[g.n_src + c]) or (cs != cause[c]) or (not fd)
            mA += bad; nA += 1
            eb = sum(int(edges[6 * c + e] != arr[c][e]) for e in range(len(arr[c])))
            mB += bad or eb > 0; nB += 1
    return mA, mB, nA, nB


if __name__ == '__main__':
    res = {}
    for name, (nin, nout, layers, th, seed) in {
            'xor': (2, 1, [32, 32], (1, 2, 3), 1),
            'parity3': (3, 1, [32, 32], (1, 2, 3), 2)}.items():
        base = GoldenNet(nin, nout, layers, fan_in=6, theta_choices=th, seed=seed)
        rng = np.random.default_rng(seed)
        frames = [(list(rng.integers(0, 2, nin)), int(rng.integers(0, 6))) for _ in range(40)]
        rtl = run_rtl(copy.deepcopy(base), frames, f'v2_{name}')
        mA, mB, nA, nB = compare(copy.deepcopy(base), frames, rtl)
        r = dict(true_mismatch_A=mA, true_mismatch_B=mB, compared=nA)
        prng = np.random.default_rng(100 + seed)
        for kind in ['delay', 'theta', 'seed']:
            detA = detB = 0
            trials = 30
            for _ in range(trials):
                g = copy.deepcopy(base)
                c = int(prng.integers(0, g.n_cells))
                if kind == 'delay':
                    e = int(prng.integers(0, len(g.dly[c]))); g.dly[c][e] += 1
                elif kind == 'theta':
                    g.theta[c] = 1 + (g.theta[c] % 3)
                else:
                    g.xs[c] ^= (1 << int(prng.integers(0, 30)))
                a, b, _, _ = compare(g, frames, rtl)
                detA += a > 0; detB += b > 0
            r[f'{kind}_detect_A'] = f'{detA}/{trials}'
            r[f'{kind}_detect_B'] = f'{detB}/{trials}'
        res[name] = r
        print(name, r, flush=True)
    json.dump(res, open('logs/verify2.json', 'w'))
