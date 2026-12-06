"""Race-native judges that keep each board's yes-vs-no comparison:
 (a) pair vote: each output pair is a 2-wire race (yes before no = 1); score = #won pairs; ties -> earliest time the score was reached
 (b) lead counter: up on each yes arrival, down on each no arrival; board wire rises when lead >= c; first board wins."""
import json, numpy as np, mnist_size as M, mn_rtl
from race_judge import out_times
e = json.load(open('fpga_runs/mn1b/expected.json')); net = mn_rtl.make_net(); X, y = M.load(); va = np.arange(50000, 60000); yv = y[va]; P = 8
TY, TN = [], []
for k in range(10):
    T = out_times(net, np.array(e['classes'][str(k)]['final']), X[va]); TY.append(T[:, 0::2]); TN.append(T[:, 1::2])
TY = np.stack(TY, 1); TN = np.stack(TN, 1)            # (n, 10, P)
INF = 1 << 30
# (a) pair vote
won = TY < TN; score = won.sum(2)                       # (n,10)
reach = np.where(won, np.maximum(TY, 0), INF)           # time a pair is decided as won = time yes fires (no comes later)
t_reach = np.sort(reach, 2)                              # time score reached its final value = last won pair's time
best = score.max(1, keepdims=True); cand = score == best
tfin = np.where(cand, np.take_along_axis(t_reach, np.clip(score - 1, 0, P - 1)[:, :, None], 2)[:, :, 0], INF)
print('(a) pair vote, tie -> earliest:', round(float((tfin.argmin(1) == yv).mean()), 4),
      '| ties at max score', round(float((cand.sum(1) > 1).mean()), 3))
# (b) lead counter
n = len(yv); res = {}
ev_t = np.concatenate([TY, TN], 2); ev_s = np.concatenate([np.ones_like(TY), -np.ones_like(TN)], 2)
o = np.argsort(ev_t, 2, kind='stable'); et = np.take_along_axis(ev_t, o, 2); es = np.take_along_axis(ev_s, o, 2)
lead = np.cumsum(es, 2)
for c in range(1, P + 1):
    hit = lead >= c; first = np.where(hit.any(2), np.take_along_axis(et, hit.argmax(2)[:, :, None], 2)[:, :, 0], INF)
    res[c] = round(float((first.argmin(1) == yv).mean()), 4)
print('(b) lead counter, wire when lead >= c:', res)
low = np.where(cand, np.arange(10)[None, :], 99).argmin(1)
msum = np.where(cand, (TN - TY).sum(2), -INF).argmax(1)
print('(a) pair vote, tie -> lowest index:', round(float((low == yv).mean()), 4), '| tie -> margin sum:', round(float((msum == yv).mean()), 4))
