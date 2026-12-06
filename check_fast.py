import numpy as np, copy, time
from racesim import task
from golden import GoldenNet, train_hw
from fasthw import train_fast
cases = [('xor', [32,32], s) for s in range(3)] + [('parity3', [32]*4, 0), ('adder2', [48]*4, 0)]
rng = np.random.default_rng(5)
for tk, L, s in cases:
    X, Y = task(tk)
    net = GoldenNet(len(X[0]), len(Y[0]), L, seed=s)
    t0 = time.time(); g = train_hw(copy.deepcopy(net), X, Y, 1500); tg = time.time() - t0
    t0 = time.time(); f = train_fast(copy.deepcopy(net), X, Y, 1500); tf = time.time() - t0
    gf = np.concatenate(train_hw(copy.deepcopy(net), X, Y, 1500, log_delays=True)['dlog'][-1:]) if False else None
    print(tk, s, 'golden', g['epochs'], g['acc'], 'fast', f['epochs'], f['hits'], '/', f['N'], f'time {tg:.1f}s vs {tf:.2f}s', flush=True)
