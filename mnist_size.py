"""MNIST (14x14, graded g=4) size estimation for multi-board layouts.
val = training images 50000..59999 (MNIST test set untouched)."""
import sys, json, copy, time, numpy as np
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from digits import predict
import os
D = os.environ.get('MNIST_DIR', './data/mnist/')   # official MNIST idx files (unzipped)
ROT = 5000   # all experiments used the official training file rotated by 5,000 images: row i = official image (i + 5000) mod 60000.
             # Hence "validation 50,000-59,999" = official training images 55,000-59,999 and 0-4,999; training draws come from official 5,000-54,999.
def idx(p, off): return np.frombuffer(open(p, 'rb').read(), np.uint8)[off:]
def load():
    X = np.roll(idx(D + 'train-images-idx3-ubyte', 16).reshape(-1, 28, 28), -ROT, axis=0).astype(np.int64)
    y = np.roll(idx(D + 'train-labels-idx1-ubyte', 8), -ROT).astype(np.int64)
    X = X.reshape(-1, 14, 2, 14, 2).mean((2, 4))           # 2x2 average -> 14x14
    L = np.minimum(np.floor(X / 16), 15).astype(np.int64).reshape(-1, 196)
    return 100000 + 4 * 100 + L, y
def onehot(y): return np.eye(10, dtype=np.int64)[y]
def build(stages, seed, mix=3):
    """stages: list of layer-width lists; first layer of every stage after the first takes `mix` of its 6
    sources from the input rails (input re-injection), the rest from the previous stage's last layer."""
    layers = [w for st in stages for w in st]
    net = GoldenNet(196, 10, layers, seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    r = np.random.default_rng(seed + 31); li = 0
    for k, st in enumerate(stages):
        if k > 0 and mix > 0:
            for nd in net.layer_nodes[li]:
                c = nd - net.n_src; s = list(net.src[c][:6 - mix])
                s += [int(v) for v in r.choice(2 * 196, size=mix, replace=False)]
                net.src[c] = np.array(sorted(s), dtype=int)
        li += len(st)
    return net
def edges(net): return sum(len(s) for s in net.src)
CFG = {
 'B1_96_60':      [[96, 60]],
 'B1_128_60':     [[128, 60]],
 'P2_136_64|120': [[136, 64], [120]],                 # 2 boards, 64-wire cut (both headers)
 'C2_168_29|96_60': [[168, 29], [96, 60]],            # 2-board chain, 29-wire cut
 'C3':            [[168, 29], [168, 29], [96, 60]],
 'C4':            [[168, 29], [168, 29], [168, 29], [96, 60]],
 'U_400_200_120': [[400, 200, 120]],                  # unconstrained reference (~4.6k edges)
 'W_200_60': [[200, 60]], 'W_300_60': [[300, 60]], 'W_400_60': [[400, 60]], 'W_400_120': [[400, 120]],
 'W_800_120': [[800, 120]], 'U_800_200_120': [[800, 200, 120]], 'U_1200_300_120': [[1200, 300, 120]],
}
def job(a):
    name, seed, N, ep = a
    X, y = load(); r = np.random.default_rng(7); perm = r.permutation(50000)
    tr = np.sort(perm[:N]); va = np.arange(50000, 60000)
    net = build(CFG[name], seed); t0 = time.time()
    f = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), ep)
    pv, _ = predict(net, f['final'], X[va]); pt, _ = predict(net, f['final'], X[tr[:5000]])
    return name, seed, N, edges(net), float((pv == y[va]).mean()), float((pt == y[tr[:5000]]).mean()), time.time() - t0
if __name__ == '__main__':
    names = sys.argv[1].split(','); seeds = json.loads(sys.argv[2]); N = int(sys.argv[3]); ep = int(sys.argv[4])
    with Pool(2) as p:
        for r in p.imap_unordered(job, [(n, s, N, ep) for n in names for s in seeds]): print(json.dumps(r), flush=True)
