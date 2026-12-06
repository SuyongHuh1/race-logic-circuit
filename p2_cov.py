import numpy as np, copy, golden, sys, re
from racesim import task
from golden import GoldenNet, train_hw
cov = dict(abs_ge7=0, max_abs=0, low_hits=0, at_or_below_3=0, high_hits=0, at_or_above_199=0, updates=0)
route = {}
def bc(net, cause, tokens):
    g = np.zeros(net.n_src + net.n_cells, dtype=int)
    for node, v in tokens: g[node] += v
    for c in range(net.n_cells - 1, -1, -1):
        gv = int(g[net.n_src + c]); cov['max_abs'] = max(cov['max_abs'], abs(gv))
        if abs(gv) >= 7: cov['abs_ge7'] += 1
        gc = int(np.clip(gv, -7, 7))
        if gc == 0: continue
        j = cause[c]; nn = net.dly[c][j] - gc; cov['updates'] += 1
        if nn <= 2: cov['low_hits'] += 1
        if nn <= 3: cov['at_or_below_3'] += 1
        if nn >= 200: cov['high_hits'] += 1
        if nn >= 199: cov['at_or_above_199'] += 1
        route[(c, j)] = route.get((c, j), 0) + 1
        net.dly[c][j] = int(np.clip(nn, 2, 200)); g[net.src[c][j]] += gc
golden.backward_checked = bc
if __name__ == '__main__':
  task_name, layers, th = sys.argv[1], eval(sys.argv[2]), eval(sys.argv[3])
  X, Y = task(task_name)
  for s in map(int, sys.argv[4].split(',')):
      for k in cov: cov[k] = 0
      route.clear()
      net = GoldenNet(len(X[0]), len(Y[0]), layers, fan_in=6, theta_choices=th, seed=s)
      r = train_hw(net, X, Y, epochs=1500)
      print(task_name, s, 'epochs', r['epochs'], 'acc', r['acc'], cov, 'distinct(cell,slot) updated', len(route), flush=True)
