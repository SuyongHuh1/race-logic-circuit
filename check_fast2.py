import numpy as np, copy, itertools
from racesim import task
from golden import GoldenNet, train_hw
from fasthw import train_fast
def bits(v, n): return [(v >> q) & 1 for q in range(n)]
rng = np.random.default_rng(12345)  # verification only, separate from test seeds
cases = [('xor', None, [32,32], 3), ('parity3', None, [32]*4, 1)]
for q in range(4):
    nin = [3, 4][q % 2]; X = [bits(v, nin) for v in range(2**nin)]
    Y = [[int(b)] for b in rng.integers(0, 2, 2**nin)]
    cases.append((f'rand{nin}', (X, Y), [32]*4, 500 + q))
bad = 0
for name, XY, L, s in cases:
    X, Y = task(name) if XY is None else XY
    net = GoldenNet(len(X[0]), len(Y[0]), L, seed=s)
    gn = copy.deepcopy(net); g = train_hw(gn, X, Y, 300)
    f = train_fast(copy.deepcopy(net), X, Y, 300)
    same = np.array_equal(np.concatenate(gn.dly), f['final']) and g['epochs'] == f['epochs']
    bad += not same
    print(name, s, 'golden ep', g['epochs'], 'acc', g['acc'], '| fast ep', f['epochs'], f['hits'], '| delays equal', same, flush=True)
print('mismatching cases:', bad)
