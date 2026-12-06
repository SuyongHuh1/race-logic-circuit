"""Integer-ization at FULL time resolution: narrower delay range only (N_MAX), same jitter/margin/inputs."""
import os, sys, json, copy, numpy as np
nmax = int(sys.argv[1]); seeds = json.loads(sys.argv[2]); os.environ['Q_NMAX'] = str(nmax)
import dgray as d
from golden import GoldenNet
from fasthw_q import train_fast
from digits import predict, onehot
v = []
for sd in seeds:
    net = GoldenNet(64, 10, [96, 60], seed=sd, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4, n_init=(20, min(60, nmax)))
    X = d.Xg(4); f = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), 1000)
    pv, _ = predict(net, f['final'], X[d.va]); v.append(float((pv == d.y[d.va]).mean()))
print(json.dumps(dict(nmax=nmax, val_mean=float(np.mean(v)), val_std=float(np.std(v)))))
