"""P4: graded-input, fan-in-12-output RTL vs golden (bit-exact), plus golden vs fasthw."""
import json, sys, copy, numpy as np, gen_p2
from golden import GoldenNet, train_hw
def task(seed=0, n=16, g=4):
    r = np.random.default_rng(seed); L = r.integers(0, 16, (n, 4))
    Y = np.stack([(L[:, 0] > L[:, 1]), (L[:, 2] + L[:, 3] >= 15)], 1).astype(int)
    return (100000 + g * 100 + L).astype(np.int64), Y
NETKW = dict(out_fan_in=12, out_theta=4, skip=False, disjoint_out='all')
if __name__ == '__main__':
    for s in map(int, sys.argv[1:]):
        X, Y = task(s)
        r = gen_p2.run('graded', [24, 24], (1, 2, 3), s, 400, f'gr{s}', XY=(X, Y), netkw=NETKW, maxcyc=6_000_000)
        print(json.dumps({k: v for k, v in r.items() if k not in ('rtl_evals', 'golden_evals')}), flush=True)
