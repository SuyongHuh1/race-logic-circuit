import copy, numpy as np, os
from racesim import task
from golden import GoldenNet
from fasthw import train_fast
import p4_graded as p
from v12test import tables
print('EVM', os.environ.get('EVM'))
for tk, L, s in [('xor', [32, 32], s) for s in range(5)] + [('parity3', [32, 32, 32, 32], s) for s in (0, 1)]:
    X, Y = task(tk); net = GoldenNet(len(X[0]), len(Y[0]), L, fan_in=6, theta_choices=(1, 2, 3), seed=s)
    for E in (1500, 3000):
        r = train_fast(copy.deepcopy(net), X, Y, E); print(tk, s, 'E', E, 'ok', r['ok'], 'hits', r['hits'], 'epochs', r['epochs'])
for s in (0, 1):
    X, Y = p.task(s); net = GoldenNet(4, 2, [24, 24], fan_in=6, theta_choices=(1, 2, 3), seed=s, **p.NETKW)
    for E in (400, 800):
        r = train_fast(copy.deepcopy(net), X, Y, E); print('gr', s, 'E', E, 'ok', r['ok'], 'hits', r['hits'], '/', r['N'], 'epochs', r['epochs'])
it = [t for t in tables() if t['g'] == '5x1' and t['f'] == 0][0]
net = GoldenNet(5, 1, [32] * 6, seed=it['seed'], skip=False)
for E in (6000, 12000):
    r = train_fast(copy.deepcopy(net), it['X'], it['Y'], E); print('v12 5x1 f0 E', E, 'ok', r['ok'], 'hits', r['hits'], '/', r['N'], 'epochs', r['epochs'])
