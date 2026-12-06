"""MNIST one-vs-rest board result: per-class bit-exact check, then the race decision on 10k validation images from the board's delays."""
import json, numpy as np, mn_rtl, mnist_size as M
from digits import predict
B = './fpga_runs/mn1b'
e = json.load(open('fpga_runs/mn1b/expected.json')); L = open(f'{B}/dump.txt').read().split('\n')
net = mn_rtl.make_net(); X, y = M.load(); va = np.arange(50000, 60000)
scores = []; ok = 0
for k in range(10):
    S = [l for l in L if l.startswith(f'S {k} ')]
    if not S: print('class', k, 'missing'); continue
    v = int(S[0].split()[2], 16)
    hits, ep, done, ncyc, ms = (v >> 8) & 0x1fff, (v >> 21) & 0x7ff, (v >> 32) & 1, (v >> 33) & 0xffffffff, int(S[0].split()[3])
    D = np.array([int(l.split()[3], 16) & 0xff for l in L if l.startswith(f'D {k} ')])[::-1]   # back to golden order
    ex = e['classes'][str(k)]; match = int((D == np.array(ex['final'])).sum())
    ok += match == len(D)
    print(f'class {k}: board ep {ep} hits {hits} (expected {ex["stop_ep"]} {ex["hits"]}) cycles {ncyc} ({ms} ms) delays {match}/{len(D)}')
    _, Mg = predict(net, D, X[va]); scores.append(Mg.sum(1))
if len(scores) == 10:
    S = np.array(scores).T; acc = float((S.argmax(1) == y[va]).mean())
    print(f'classes bit-exact: {ok}/10 | race decision on 10k validation images: {acc:.4f}')
