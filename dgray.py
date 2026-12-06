"""D with graded (time-coded) inputs: dark rail at g*(15-I)... bright pixel -> rail0 early."""
import json, sys, time, numpy as np, copy
from multiprocessing import Pool
from sklearn.datasets import load_digits
from digits import split, onehot, predict
from golden import GoldenNet
from fasthw import train_fast
_, y, tr, va, te = split()
I = np.minimum(load_digits().data, 15).astype(np.int64)
def Xg(g): return 100000 + g * 100 + I
def job(a):
    g, s, L = a; t0 = time.time()
    net = GoldenNet(64, 10, L, seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    X = Xg(g) if g > 0 else (load_digits().data > 7).astype(np.int64)
    r = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), 1000)
    pt, _ = predict(net, r['final'], X[tr]); pv, Mv = predict(net, r['final'], X[va])
    return g, s, float((pv == y[va]).mean()), float((pt == y[tr]).mean()), time.time() - t0
if __name__ == '__main__':
    gs = json.loads(sys.argv[1]); seeds = json.loads(sys.argv[2]); L = json.loads(sys.argv[3]) if len(sys.argv) > 3 else [128, 64, 120]
    with Pool(2) as p:
        for r in p.imap_unordered(job, [(g, s, L) for g in gs for s in seeds]): print(json.dumps(r), flush=True)
