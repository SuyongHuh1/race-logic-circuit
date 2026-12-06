import os, json, copy, sys, numpy as np
import dgray as d
from golden import GoldenNet
from digits import onehot
import x3_sim
from fasthw_lut import train_fast, predict_f, TS
s = int(sys.argv[1])
net = GoldenNet(64, 10, [96, 60], seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
d0 = np.concatenate([(np.asarray(q) - 20) // 2 for q in net.dly]).astype(np.int64)
Lm = x3_sim.luts(net, 'measured', s)
r = train_fast(copy.deepcopy(net), x3_sim.X[d.tr], x3_sim.Ytr, 1000, margin=6 * TS, dly0=d0, lut=Lm)
p, _ = predict_f(net, r['final'], x3_sim.X[d.va], lut=Lm)
print(json.dumps(dict(win=int(os.environ.get('WIN', '0')), seed=s, val=float((p == x3_sim.yv).mean()))), flush=True)
