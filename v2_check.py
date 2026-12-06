import os, copy, numpy as np
from racesim import task
from golden import GoldenNet, train_hw
from fasthw import train_fast
bad = 0
for name, L in [('xor', [8, 8]), ('parity3', [16, 16]), ('adder2', [24, 24])]:
    X, Y = task(name)
    for s in range(3):
        net = GoldenNet(len(X[0]), len(Y[0]), L, fan_in=6, theta_choices=(1, 2, 3), seed=s, n_init=(20, 60))
        a = copy.deepcopy(net); b = copy.deepcopy(net)
        rg = train_hw(a, X, Y, epochs=600); rf = train_fast(b, X, Y, 600)
        same = np.array_equal(np.concatenate(a.dly), rf['final']) and rg['epochs'] == rf['epochs'] and int(round(rg['acc'] * len(X))) == rf['hits']
        bad += not same
        print(os.environ.get('EVM', '0'), name, s, 'golden ep', rg['epochs'], 'acc', rg['acc'], '| fast ep', rf['epochs'], 'hits', rf['hits'], 'same' if same else 'DIFF')
print('mismatches', bad)
